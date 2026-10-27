//! `conversation_snapshot_test.cpp` and `conversation_validation_test.cpp`
//! ported check for check. The CUDA test runs the real device; here the same
//! control flow runs against [`HostMemory`], including the validation test's
//! fault injection (failed first/later copy, failed pre/post synchronize).

use super::cache::{
    ConversationCheckpoint, ConversationImageKey, ConversationKv, ConversationKvReuse,
    SavedConversation,
};
use super::kv::{kv_bytes, kv_restore, kv_save, kv_verify};
use super::model::{
    IDX_BLOCK, IdxKind, KV_F16, KV_INT8, KV_Q4, KV_VALUE_INT8, KvLayer, KvPool, ModelGeometry,
    QsaDesc, SessionShape, SessionSpec, StateRegion, StreamMap,
};
use super::snapshot::{
    ConversationView, RestoreOutcome, snapshot_bytes, snapshot_capture_bytes, snapshot_restore,
    snapshot_save, snapshot_validate,
};
use super::state::{
    checkpoint_restore, checkpoint_save, checkpoint_validate, session_sizes, state_sizes,
};
use super::testing::HostMemory;

pub(super) const HYBRID: i32 = 3;

pub(super) fn kv_region(layer: KvLayer, pool: KvPool, resident: bool) -> StateRegion {
    StateRegion::Kv {
        layer,
        pool,
        resident,
    }
}

fn mk_view<'a>(
    ids: &'a [i32],
    images: &'a [ConversationImageKey],
    checkpoints: &'a [ConversationCheckpoint],
) -> ConversationView<'a> {
    ConversationView {
        ids,
        images,
        checkpoints,
        cvec: true,
    }
}

fn equal(a: &ConversationKv, b: &ConversationKv) -> bool {
    a.k == b.k
        && a.v == b.v
        && a.k_scale == b.k_scale
        && a.v_scale == b.v_scale
        && a.pooled == b.pooled
}

fn q4_per_head(g: &ModelGeometry) -> usize {
    (g.head_dim as usize / 32) * 18
}

/// The C++ `Fixture`: one layer's pools (device slots plus host pools for a
/// streamed layer) registered in a [`HostMemory`].
pub(super) struct Fixture {
    pub(super) g: ModelGeometry,
    pub(super) st: QsaDesc,
    pub(super) layer: KvLayer,
    pub(super) sizes: [usize; 5],
}

impl Fixture {
    pub(super) fn new(mem: &mut HostMemory, layer: KvLayer, fmt: i32, mode: i32) -> Self {
        Self::with_geometry(mem, layer, fmt, mode, ModelGeometry::default(), 24)
    }

    /// `n_pages` four-cell pages of the layer's K/V (`max_cells = 4 * n_pages`).
    pub(super) fn with_geometry(
        mem: &mut HostMemory,
        layer: KvLayer,
        fmt: i32,
        mode: i32,
        g: ModelGeometry,
        n_pages: i64,
    ) -> Self {
        let mut st = QsaDesc {
            kv_mode: mode,
            without_key: fmt == KV_VALUE_INT8,
            kv_q4: fmt == KV_Q4,
            kv_hybrid: fmt == HYBRID,
            ..Default::default()
        };
        st.kv_int8 = fmt == KV_INT8 || st.without_key;
        st.n_pages = n_pages;
        st.n_slots = if mode != 0 { 4 } else { st.n_pages };
        st.max_cells = st.n_pages * 4;
        st.idx_pooled_rows = if mode == 2 { 2 } else { st.max_cells / 4 + 2 };
        let per = if fmt == KV_Q4 {
            q4_per_head(&g)
        } else {
            g.head_dim as usize * if st.kv_int8 || st.kv_hybrid { 1 } else { 2 }
        };
        let rows = st.max_cells as usize * g.n_head_kv as usize;
        let slot_rows = st.n_slots as usize * 4 * g.n_head_kv as usize;
        let scale = rows * (g.head_dim as usize / 64) * 2;
        let pooled = st.idx_pooled_rows as usize * g.idx_key_dim as usize * 4;
        let scales = if fmt == KV_INT8 || fmt == KV_VALUE_INT8 {
            scale
        } else {
            0
        };
        let mut sizes = [rows * per, rows * per, scales, scales, pooled];
        if st.without_key {
            sizes[0] = 0;
            sizes[2] = 0;
        }
        let alloc = |mem: &mut HostMemory, pool: KvPool, resident: bool, n: usize| -> bool {
            if n != 0 {
                mem.put(kv_region(layer, pool, resident), vec![0; n]);
            }
            n != 0
        };
        let host = mode != 0;
        if fmt == HYBRID {
            sizes = [
                rows * per,
                rows * q4_per_head(&g),
                rows * (g.head_dim as usize / 64) * 2,
                0,
                pooled,
            ];
            st.k_q = alloc(mem, KvPool::K, false, sizes[0]);
            st.v_q4 = alloc(mem, KvPool::V, false, sizes[1]);
            st.k_scale = alloc(mem, KvPool::KScale, false, sizes[2]);
        } else if fmt == KV_Q4 {
            st.k_q4 = true;
            st.v_q4 = true;
            // Device slots (resident) and, when streamed, the authoritative host pools.
            alloc(mem, KvPool::K, host, slot_rows * per);
            alloc(mem, KvPool::V, host, slot_rows * per);
            if host {
                st.host.k_q4 = alloc(mem, KvPool::K, false, sizes[0]);
                st.host.v_q4 = alloc(mem, KvPool::V, false, sizes[1]);
            }
        } else if st.kv_int8 {
            let slot_scale = slot_rows * (g.head_dim as usize / 64) * 2;
            if !st.without_key {
                st.k_q = alloc(mem, KvPool::K, host, slot_rows * per);
                st.k_scale = alloc(mem, KvPool::KScale, host, slot_scale);
            }
            st.v_q = alloc(mem, KvPool::V, host, slot_rows * per);
            st.v_scale = alloc(mem, KvPool::VScale, host, slot_scale);
            if host {
                st.host.k_q = alloc(mem, KvPool::K, false, sizes[0]);
                st.host.v_q = alloc(mem, KvPool::V, false, sizes[1]);
                st.host.k_scale = alloc(mem, KvPool::KScale, false, sizes[2]);
                st.host.v_scale = alloc(mem, KvPool::VScale, false, sizes[3]);
            }
        } else {
            st.k_pool = true;
            st.v_pool = true;
            alloc(mem, KvPool::K, host, slot_rows * per);
            alloc(mem, KvPool::V, host, slot_rows * per);
            if host {
                st.host.k_pool = alloc(mem, KvPool::K, false, sizes[0]);
                st.host.v_pool = alloc(mem, KvPool::V, false, sizes[1]);
            }
        }
        st.idx_pooled = alloc(mem, KvPool::Pooled, false, sizes[4]);
        st.page_table = true;
        if mode == 1 {
            st.map = StreamMap {
                n_blocks: st.n_pages,
                n_slots: st.n_slots,
                complete: true,
            };
            mem.page_tables.insert(layer, vec![5; st.n_pages as usize]);
        } else if mode == 2 {
            mem.ring_pages.insert(layer, st.n_pages as usize);
        }
        Self {
            g,
            st,
            layer,
            sizes,
        }
    }

    pub(super) fn source(&self, i: usize) -> StateRegion {
        kv_region(self.layer, KvPool::ALL[i], false)
    }

    pub(super) fn fill(&self, mem: &mut HostMemory, salt: u8) {
        for i in 0..5 {
            if self.sizes[i] == 0 {
                continue;
            }
            let data = mem.get_mut(self.source(i));
            for (j, byte) in data.iter_mut().enumerate() {
                *byte = salt
                    .wrapping_add((i * 31) as u8)
                    .wrapping_add((j * 7) as u8)
                    .wrapping_add((j / 257) as u8);
            }
        }
    }

    pub(super) fn fill_after(&self, mem: &mut HostMemory, salt: u8, first_dirty: i64) {
        for i in 0..5 {
            let offset = if i == 4 {
                (first_dirty / 4) as usize * self.g.idx_key_dim as usize * 4
            } else {
                (self.sizes[i] / self.st.max_cells as usize) * ((first_dirty / 4) * 4) as usize
            };
            if self.sizes[i] > offset {
                mem.get_mut(self.source(i))[offset..].fill(salt);
            }
        }
    }
}

fn kv_level(fmt: i32, mode: i32) {
    let mut mem = HostMemory::new();
    let mut f = Fixture::new(&mut mem, KvLayer::Main(0), fmt, mode);
    let layer = f.layer;
    if fmt == HYBRID {
        for unsupported in [1, 2] {
            f.st.kv_mode = unsupported;
            assert_eq!(
                kv_bytes(&f.st, &f.g, 9, true),
                0,
                "hybrid streaming/ring rejected without block-mover abort"
            );
            let mut invalid = ConversationKv::default();
            assert!(
                kv_save(&mut invalid, layer, &f.st, &f.g, 9, true, 0, &mut mem, None).is_err(),
                "hybrid streaming/ring capture fails closed"
            );
        }
        f.st.kv_mode = 0;
    }
    let index_for = |mode: i32| mode != 2;
    for bad in [-1i64, 97, i64::MAX] {
        let mut invalid = ConversationKv::default();
        let index = index_for(mode);
        assert!(
            kv_save(
                &mut invalid,
                layer,
                &f.st,
                &f.g,
                bad,
                index,
                0,
                &mut mem,
                None
            )
            .is_err(),
            "reject invalid save extent before allocation"
        );
        assert!(
            kv_restore(&invalid, layer, &f.st, &f.g, bad, index, &mut mem).is_err(),
            "reject invalid restore extent before copying"
        );
        assert_eq!(
            kv_bytes(&f.st, &f.g, bad, index),
            0,
            "invalid extent cannot overflow byte estimate"
        );
    }
    for upto in [0i64, 1, 3, 4, 5, 63, 64, 65, 96] {
        let index = index_for(mode);
        f.fill(&mut mem, 13);
        let mut a = ConversationKv::default();
        kv_save(&mut a, layer, &f.st, &f.g, upto, index, 0, &mut mem, None).expect("save A");
        if fmt == KV_VALUE_INT8 {
            assert!(
                a.k.is_empty() && a.k_scale.is_empty() && !f.st.k_q && !f.st.host.k_q,
                "V-only snapshot and resident/host pools have no K"
            );
            let mut wrong = a.clone();
            wrong.format = KV_INT8;
            assert!(
                kv_restore(&wrong, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
                "reject K+V snapshot in V-only state"
            );
        }
        assert_eq!(
            a.bytes(),
            kv_bytes(&f.st, &f.g, upto, index),
            "size estimate equals snapshot payload"
        );
        f.fill(&mut mem, 177);
        let mut b = ConversationKv::default();
        kv_save(&mut b, layer, &f.st, &f.g, upto, index, 0, &mut mem, None).expect("save B");
        assert!(upto == 0 || !equal(&a, &b), "fixture changes state");
        kv_restore(&a, layer, &f.st, &f.g, upto, index, &mut mem).expect("restore A over B");
        let mut restored = ConversationKv::default();
        kv_save(
            &mut restored,
            layer,
            &f.st,
            &f.g,
            upto,
            index,
            0,
            &mut mem,
            None,
        )
        .expect("read back restored A");
        assert!(
            equal(&a, &restored),
            "A/B/A byte-exact K/V and indexer state"
        );
        kv_verify(&a, layer, &f.st, &f.g, upto, index, &mut mem)
            .expect("verify restored authoritative and resident bytes without rewriting them");
        if mode == 1 {
            assert!(
                mem.page_tables[&layer].iter().all(|&x| x == -1),
                "stale VRAM pages invalidated"
            );
        }
        if mode == 2 && upto > 0 {
            let b1 = (upto + 3) / 4;
            let b0 = (b1 - f.st.n_slots).max(0);
            let per = if fmt == KV_Q4 {
                q4_per_head(&f.g)
            } else if fmt == KV_INT8 || fmt == KV_VALUE_INT8 {
                256
            } else {
                512
            };
            let code_block = 4 * f.g.n_head_kv as usize * per;
            let (pool, buffer) = if fmt == KV_VALUE_INT8 {
                (KvPool::V, &a.v)
            } else {
                (KvPool::K, &a.k)
            };
            for page in b0..b1 {
                let at = (page % f.st.n_slots) as usize * code_block;
                let got = mem.get(kv_region(layer, pool, true))[at..at + code_block].to_vec();
                let mut expected = vec![0u8; code_block];
                assert!(
                    buffer.read(&mut expected, page as usize * code_block),
                    "read segmented expected draft page"
                );
                assert_eq!(got, expected, "draft ring contains restored pages");
            }
        }
        let mut bad = a.clone();
        bad.head_dim += 1;
        assert!(
            kv_restore(&bad, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
            "reject incompatible geometry"
        );
        if fmt == KV_INT8 {
            // #293: INT8 K/V saved through the Hadamard rotation never restores
            // into a state without it, nor the reverse.
            f.st.kv_rot = true;
            let mut rotated = ConversationKv::default();
            kv_save(
                &mut rotated,
                layer,
                &f.st,
                &f.g,
                upto,
                index,
                0,
                &mut mem,
                None,
            )
            .expect("save rotated INT8");
            assert!(
                kv_restore(&a, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
                "unrotated image into a rotated state rejected"
            );
            f.st.kv_rot = false;
            assert!(
                kv_restore(&rotated, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
                "rotated image into an unrotated state rejected"
            );
            kv_restore(&a, layer, &f.st, &f.g, upto, index, &mut mem)
                .expect("unrotated image still restores");
        }
        if !a.k.is_empty() {
            bad = a.clone();
            bad.k.pop_back().unwrap();
            assert!(
                kv_restore(&bad, layer, &f.st, &f.g, upto, index, &mut mem).is_err(),
                "reject malformed payload"
            );
        }
    }
}

#[test]
fn layer_snapshots_are_byte_exact_across_formats_and_residency_modes() {
    for fmt in [KV_F16, KV_INT8, KV_Q4, HYBRID, KV_VALUE_INT8] {
        for mode in [0, 1, 2] {
            if fmt == HYBRID && mode != 0 {
                continue;
            }
            kv_level(fmt, mode);
        }
    }
}

/// What one `full_session` run observed, for the golden comparison.
struct Observation {
    estimate: usize,
    a: SavedConversation,
    b: SavedConversation,
    restored: SavedConversation,
    ple_prev: [i32; 2],
}

/// `full_session` of conversation_snapshot_test.cpp.
fn full_session(fmt: i32, mode: i32, experts: i64) -> Observation {
    let mut mem = HostMemory::new();
    let main = Fixture::new(&mut mem, KvLayer::Main(0), fmt, mode);
    let draft_fmt = if fmt == HYBRID || fmt == KV_VALUE_INT8 {
        KV_INT8
    } else {
        fmt
    };
    let draft = Fixture::new(&mut mem, KvLayer::Draft, draft_fmt, 2);
    let mut g = main.g;
    g.n_layers = 4;
    g.n_expert = experts;
    g.ssm_state_size = 2;
    g.ssm_v_heads = 2;
    g.ssm_conv_channels = 8;
    let mut main_st = main.st.clone();
    let sizes = state_sizes(&g).expect("whole-session geometry sizes");
    mem.put(StateRegion::Gdn, vec![0; sizes.gdn]);
    mem.put(StateRegion::PleHist, vec![0; sizes.ple]);
    main_st.idx_tail = true;
    main_st.idx_dead = true;
    main_st.idx_block_pos = true;
    mem.put(
        StateRegion::Idx {
            layer: 0,
            kind: IdxKind::Tail,
        },
        vec![0; sizes.tail],
    );
    mem.put(
        StateRegion::Idx {
            layer: 0,
            kind: IdxKind::Dead,
        },
        vec![0; sizes.dead],
    );
    mem.put(
        StateRegion::Idx {
            layer: 0,
            kind: IdxKind::BlockPos,
        },
        vec![0; sizes.block_pos],
    );
    let ss = SessionSpec {
        shape: SessionShape {
            max_cells: 96,
            layer_hi: g.n_layers,
            gdn_alloc: g.n_gdn_layers(),
            qsa_alloc: g.n_qsa_layers(),
            has_gdn_state: true,
            has_ple_hist: true,
            ..Default::default()
        },
        qsa: vec![main_st],
    };
    let mut ids: Vec<i32> = (1..=65).collect();
    let images: Vec<ConversationImageKey> = Vec::new();
    let spare = |mem: &mut HostMemory, ids_len: usize| {
        // A real indexer maintains its spare pooled row as a copy of idx_dead.
        let dead = mem
            .get(StateRegion::Idx {
                layer: 0,
                kind: IdxKind::Dead,
            })
            .to_vec();
        let at = (ids_len / 4) * g.idx_key_dim as usize * 4;
        mem.get_mut(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[at..at + dead.len()]
            .copy_from_slice(&dead);
    };
    let fill = |mem: &mut HostMemory, salt: u8, ids_len: usize| {
        main.fill(mem, salt);
        draft.fill(mem, salt);
        for region in [
            StateRegion::Gdn,
            StateRegion::PleHist,
            StateRegion::Idx {
                layer: 0,
                kind: IdxKind::Tail,
            },
            StateRegion::Idx {
                layer: 0,
                kind: IdxKind::Dead,
            },
            StateRegion::Idx {
                layer: 0,
                kind: IdxKind::BlockPos,
            },
        ] {
            mem.get_mut(region).fill(salt);
        }
        spare(mem, ids_len);
    };
    fill(&mut mem, 13, ids.len());
    let mut checkpoint = ConversationCheckpoint {
        ids: ids[..3].to_vec(),
        ..Default::default()
    };
    checkpoint_save(&mut checkpoint, &ss, &g, &mut mem).expect("save complete running checkpoint");
    checkpoint.used = 17;
    let checkpoints = vec![checkpoint];
    let save = |mem: &mut HostMemory, ids: &[i32]| {
        snapshot_save(
            &mk_view(ids, &images, &checkpoints),
            &ss,
            &g,
            &draft.st,
            mem,
            Default::default(),
            None,
        )
    };
    let estimate =
        snapshot_bytes(&mk_view(&ids, &images, &checkpoints), &ss, &g, &draft.st).unwrap();
    let a = save(&mut mem, &ids).expect("capture complete A");
    assert_eq!(
        a.checkpoints[0].used, 17,
        "upstream checkpoint LRU stamp survives capture"
    );
    fill(&mut mem, 177, ids.len());
    let b = save(&mut mem, &ids).expect("capture complete B");
    assert_ne!(
        a.live.dead, b.live.dead,
        "different opening-state spare keys in regression fixture"
    );
    let mut bad = a.clone();
    bad.kv.last_mut().unwrap().k.pop_back().unwrap();
    assert!(
        matches!(
            snapshot_restore(&bad, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::Invalid(_)
        ),
        "reject invalid late draft before any main-layer write"
    );
    let restored = save(&mut mem, &ids).expect("capture B after refused restore");
    assert!(
        restored.live.gdn == b.live.gdn
            && restored.live.dead == b.live.dead
            && equal(&restored.kv[0], &b.kv[0])
            && equal(&restored.kv[1], &b.kv[1]),
        "refusal preserves all tested state"
    );
    assert_eq!(
        snapshot_restore(&a, &ss, &g, &draft.st, &mut mem),
        RestoreOutcome::Restored,
        "restore complete A"
    );
    let restored = save(&mut mem, &ids).expect("capture restored A");
    assert!(
        restored.live.gdn == a.live.gdn
            && restored.live.ple == a.live.ple
            && restored.live.tails == a.live.tails
            && restored.live.dead == a.live.dead
            && restored.live.block_pos == a.live.block_pos
            && equal(&restored.kv[0], &a.kv[0])
            && equal(&restored.kv[1], &a.kv[1]),
        "whole-session A/B/A exactness including spare key"
    );
    assert_eq!(mem.ple_prev, [64, 65], "PLE token window reconstructed");
    let observation = Observation {
        estimate,
        a: a.clone(),
        b: b.clone(),
        restored,
        ple_prev: mem.ple_prev,
    };
    for dirty in [65i64, 3, 0] {
        assert_eq!(
            snapshot_restore(&a, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::Restored,
            "restore growth fixture base"
        );
        let reuse = ConversationKvReuse {
            kv: a.kv.clone(),
            captured_tokens: 65,
            unchanged_tokens: dirty,
        };
        let original = reuse.kv[0].v.first_address();
        main.fill_after(&mut mem, 91, dirty);
        draft.fill_after(&mut mem, 91, (dirty - 1).max(0));
        mem.get_mut(StateRegion::Gdn).fill(91);
        ids.resize(70, 0);
        for (i, id) in ids.iter_mut().enumerate().skip(65) {
            *id = i as i32 + 1;
        }
        spare(&mut mem, ids.len());
        let fresh = save(&mut mem, &ids).expect("full capture reference after growth or rewind");
        let peak = snapshot_capture_bytes(
            &reuse,
            &mk_view(&ids, &images, &checkpoints),
            &ss,
            &g,
            &draft.st,
        )
        .expect("admit incremental capture peak");
        let mut reused = 0usize;
        let incremental = snapshot_save(
            &mk_view(&ids, &images, &checkpoints),
            &ss,
            &g,
            &draft.st,
            &mut mem,
            reuse,
            Some(&mut reused),
        )
        .expect("capture with retained pages");
        assert!(
            incremental.bytes() <= peak,
            "incremental allocation stays within admitted bound"
        );
        assert!(
            incremental.live.gdn == fresh.live.gdn
                && incremental.live.ple == fresh.live.ple
                && incremental.live.dead == fresh.live.dead
                && equal(&incremental.kv[0], &fresh.kv[0])
                && equal(&incremental.kv[1], &fresh.kv[1]),
            "incremental capture equals full capture after growth or rewind"
        );
        assert_eq!(
            dirty >= 4,
            reused > 0,
            "only complete unchanged pages or rows are retained"
        );
        assert_eq!(
            incremental.kv[0].v.first_address(),
            original,
            "growth never reallocates the retained payload"
        );
        assert_eq!(
            snapshot_restore(&incremental, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::Restored,
            "restore segmented incremental snapshot"
        );
        kv_verify(
            incremental.kv.last().unwrap(),
            KvLayer::Draft,
            &draft.st,
            &g,
            70,
            false,
            &mut mem,
        )
        .expect("incremental draft authoritative and ring read-back");
        ids.truncate(65);
    }
    checkpoint_restore(&a.checkpoints[0], &ss, &g, &mut mem)
        .expect("restore early running checkpoint");
    let spare_row =
        mem.get(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[..sizes.dead].to_vec();
    assert_eq!(
        spare_row, a.checkpoints[0].dead,
        "checkpoint rebuilds spare row over a later completed block"
    );
    assert_eq!(mem.ple_prev, [2, 3], "checkpoint PLE token window");
    observation
}

#[test]
fn whole_session_snapshots_round_trip_exactly() {
    for fmt in [KV_F16, KV_INT8, KV_Q4, KV_VALUE_INT8] {
        for mode in [0, 1] {
            for experts in [256, 512] {
                let _ = full_session(fmt, mode, experts);
            }
        }
    }
    for experts in [256, 512] {
        let _ = full_session(HYBRID, 0, experts);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// conversation_validation_test.cpp

struct Pools {
    st: QsaDesc,
    data: Vec<Vec<u8>>,
}

impl Pools {
    fn new(g: &ModelGeometry, format: i32) -> Self {
        let mut st = QsaDesc {
            max_cells: 96,
            n_pages: 24,
            n_slots: 24,
            idx_pooled_rows: 26,
            kv_int8: format == 1,
            kv_q4: format == 2,
            ..Default::default()
        };
        let per = if format == 2 {
            q4_per_head(g)
        } else {
            g.head_dim as usize * if format == 1 { 1 } else { 2 }
        };
        let mut data = vec![vec![0xa5u8; 96 * g.n_head_kv as usize * per]; 2];
        let scale = if format == 1 {
            96 * g.n_head_kv as usize * (g.head_dim as usize / 64) * 2
        } else {
            0
        };
        data.push(vec![0xa5; scale]);
        data.push(vec![0xa5; scale]);
        data.push(vec![0xa5; 26 * g.idx_key_dim as usize * 4]);
        data.push(vec![0xa5; 3 * g.idx_key_dim as usize * 4]);
        data.push(vec![0xa5; g.idx_key_dim as usize * 4]);
        data.push(vec![0xa5; 4]);
        if format == 2 {
            st.k_q4 = true;
            st.v_q4 = true;
        } else if format == 1 {
            st.k_q = true;
            st.v_q = true;
            st.k_scale = true;
            st.v_scale = true;
        } else {
            st.k_pool = true;
            st.v_pool = true;
        }
        st.idx_pooled = true;
        st.idx_tail = true;
        st.idx_dead = true;
        st.idx_block_pos = true;
        st.page_table = true;
        Self { st, data }
    }

    fn register(&self, mem: &mut HostMemory, layer: KvLayer, main_index: Option<usize>) {
        for (i, pool) in KvPool::ALL.into_iter().enumerate() {
            mem.put(kv_region(layer, pool, false), self.data[i].clone());
        }
        if let Some(j) = main_index {
            mem.put(
                StateRegion::Idx {
                    layer: j,
                    kind: IdxKind::Tail,
                },
                self.data[5].clone(),
            );
            mem.put(
                StateRegion::Idx {
                    layer: j,
                    kind: IdxKind::Dead,
                },
                self.data[6].clone(),
            );
            mem.put(
                StateRegion::Idx {
                    layer: j,
                    kind: IdxKind::BlockPos,
                },
                self.data[7].clone(),
            );
        }
    }

    fn image(&self, g: &ModelGeometry, index: bool) -> ConversationKv {
        let mut k = ConversationKv {
            format: self.st.kv_format().unwrap(),
            cells: 12,
            page_size: 4,
            heads: g.n_head_kv,
            head_dim: g.head_dim,
            idx_dim: g.idx_key_dim,
            pooled_rows: if index { 3 } else { 0 },
            ..Default::default()
        };
        k.k.resize(self.data[0].len() / 8, 13).unwrap();
        k.v.resize(self.data[0].len() / 8, 13).unwrap();
        k.k_scale.resize(self.data[2].len() / 8, 13).unwrap();
        k.v_scale.resize(self.data[2].len() / 8, 13).unwrap();
        k.pooled
            .resize(k.pooled_rows as usize * g.idx_key_dim as usize * 4, 13)
            .unwrap();
        k
    }
}

fn fixture(format: i32, experts: i64, zero_qsa: bool, ple: bool) {
    let g = ModelGeometry {
        n_layers: if zero_qsa { 3 } else { 8 },
        n_expert: experts,
        ssm_state_size: 2,
        ssm_v_heads: 2,
        ssm_conv_channels: 8,
        n_head_kv: 1,
        head_dim: 64,
        idx_key_dim: 8,
        ..ModelGeometry::default()
    };
    let z = state_sizes(&g).expect("checked canonical/pruned/zero-QSA sizing");
    let (first, last, draft) = (
        Pools::new(&g, format),
        Pools::new(&g, format),
        Pools::new(&g, format),
    );
    let mut mem = HostMemory::new();
    mem.put(StateRegion::Gdn, vec![0xa5; z.gdn]);
    mem.put(
        StateRegion::PleHist,
        vec![0xa5; if ple { z.ple } else { 0 }],
    );
    first.register(&mut mem, KvLayer::Main(0), Some(0));
    last.register(&mut mem, KvLayer::Main(1), Some(1));
    draft.register(&mut mem, KvLayer::Draft, None);
    let ss = SessionSpec {
        shape: SessionShape {
            max_cells: 96,
            layer_hi: g.n_layers,
            gdn_alloc: g.n_gdn_layers(),
            qsa_alloc: g.n_qsa_layers(),
            has_gdn_state: true,
            has_ple_hist: ple,
            ..Default::default()
        },
        qsa: if zero_qsa {
            Vec::new()
        } else {
            vec![first.st.clone(), last.st.clone()]
        },
    };
    let n_qsa = g.n_qsa_layers() as usize;
    let checkpoint = |tokens: usize| {
        let mut c = ConversationCheckpoint {
            ids: (0..tokens as i32).map(|i| i + 1).collect(),
            imgs: vec![ConversationImageKey { start: 1, hash: 44 }],
            ..Default::default()
        };
        c.gdn = vec![13; z.gdn];
        c.ple = vec![13; if ple { z.ple } else { 0 }];
        c.tails = vec![13; n_qsa * z.tail];
        c.dead = vec![13; n_qsa * z.dead];
        c.block_pos = vec![13; n_qsa * z.block_pos];
        c
    };
    let mut image = SavedConversation {
        geometry: g.key(),
        layer_hi: g.n_layers,
        live: checkpoint(9),
        checkpoints: vec![checkpoint(5)],
        ..Default::default()
    };
    image.kv.reserve_exact(n_qsa + 1);
    if !zero_qsa {
        image.kv.push(first.image(&g, true));
        image.kv.push(last.image(&g, true));
    }
    image.kv.push(draft.image(&g, false));
    snapshot_validate(&image, &ss, &g, &draft.st)
        .expect("complete image validates without a device");
    let view = ConversationView {
        ids: &image.live.ids,
        images: &image.live.imgs,
        checkpoints: &image.checkpoints,
        cvec: true,
    };
    let estimate =
        snapshot_bytes(&view, &ss, &g, &draft.st).expect("capture estimate works without a device");
    assert_eq!(
        estimate,
        image.bytes(),
        "estimate covers checkpoint/indexer/spare payloads"
    );
    let snapshot_regions = |mem: &HostMemory| -> Vec<(StateRegion, Vec<u8>)> {
        let mut all: Vec<_> = mem.regions.iter().map(|(k, v)| (*k, v.clone())).collect();
        all.sort_by_key(|(k, _)| format!("{k:?}"));
        all
    };
    let pristine = snapshot_regions(&mem);
    let unchanged =
        |mem: &HostMemory| snapshot_regions(mem) == pristine && mem.ple_prev == [-1, -1];
    let reject = |mem: &mut HostMemory, mutate: &dyn Fn(&mut SavedConversation), label: &str| {
        let mut bad = image.clone();
        mutate(&mut bad);
        assert!(
            matches!(
                snapshot_restore(&bad, &ss, &g, &draft.st, mem),
                RestoreOutcome::Invalid(_)
            ),
            "{label}"
        );
        assert!(
            unchanged(mem),
            "invalid restore did not touch any layer or running-state buffer ({label})"
        );
        assert_eq!(
            mem.copy_calls + mem.sync_calls,
            0,
            "invalid restore performs no device calls ({label})"
        );
    };
    reject(
        &mut mem,
        &|s| s.kv.last_mut().unwrap().k.pop_back().unwrap(),
        "late draft corruption rejected before first layer write",
    );
    reject(
        &mut mem,
        &|s| s.geometry[16] = 128,
        "different expert geometry rejected",
    );
    reject(
        &mut mem,
        &|s| s.live.stage_parts.push(Default::default()),
        "layer-split live state rejected before writes",
    );
    reject(
        &mut mem,
        &|s| s.checkpoints[0].stage_parts.push(Default::default()),
        "layer-split checkpoint rejected before writes",
    );
    reject(
        &mut mem,
        &|s| {
            s.kv.pop();
        },
        "missing KV layer rejected",
    );
    reject(
        &mut mem,
        &|s| {
            s.live.gdn.pop();
        },
        "bad live recurrence rejected",
    );
    reject(
        &mut mem,
        &|s| {
            s.checkpoints.last_mut().unwrap().gdn.pop();
        },
        "bad retained checkpoint rejected",
    );
    reject(
        &mut mem,
        &|s| s.checkpoints.last_mut().unwrap().ids[0] = 99,
        "foreign checkpoint prefix rejected",
    );
    reject(
        &mut mem,
        &|s| s.checkpoints.last_mut().unwrap().imgs[0].hash += 1,
        "foreign checkpoint image rejected",
    );
    reject(
        &mut mem,
        &|s| s.live.imgs[0].start = -1,
        "negative image position rejected",
    );
    reject(
        &mut mem,
        &|s| s.live.ids[0] = -1,
        "negative live token rejected",
    );
    reject(
        &mut mem,
        &|s| s.live.ple.push(0),
        "PLE size/enabled mismatch rejected",
    );
    reject(
        &mut mem,
        &|s| s.live.tails.push(0),
        "tail size/zero-QSA mismatch rejected",
    );
    if !zero_qsa {
        reject(
            &mut mem,
            &|s| s.kv[1].pooled.pop_back().unwrap(),
            "late indexer spare row corruption rejected",
        );
        reject(
            &mut mem,
            &|s| {
                s.live.dead.pop();
            },
            "missing indexer spare key rejected",
        );
        reject(
            &mut mem,
            &|s| {
                s.live.block_pos.pop();
            },
            "missing indexer metadata rejected",
        );
        let mut without = ss.clone();
        without.qsa.clear();
        assert!(
            snapshot_validate(&image, &without, &g, &draft.st).is_err(),
            "missing QSA targets rejected"
        );
        reject(
            &mut mem,
            &|s| s.layer_lo = 4,
            "snapshot from another layer range rejected",
        );
        // #216's carve: a split stage owning layers [4, 8) holds GDN rows 3..5 and QSA ordinal 1 only.
        let mut stage = ss.clone();
        stage.shape.layer_lo = 4;
        stage.shape.gdn_alloc = 3;
        stage.shape.qsa_ord0 = 1;
        stage.shape.qsa_alloc = 1;
        let zs = session_sizes(&g, &stage).unwrap();
        assert!(
            zs.gdn == z.gdn / 6 * 3 && zs.tail == z.tail,
            "carved session sizes cover the owned rows only"
        );
        assert!(
            checkpoint_validate(&image.live, &stage, &g).is_err(),
            "whole-model checkpoint rejected by a carve"
        );
        let mut part = image.live.clone();
        part.gdn.resize(zs.gdn, 0);
        part.tails.resize(zs.tail, 0);
        part.dead.resize(zs.dead, 0);
        part.block_pos.resize(zs.block_pos, 0);
        checkpoint_validate(&part, &stage, &g).expect("carve-sized checkpoint validates");
        assert!(
            snapshot_validate(&image, &stage, &g, &draft.st).is_err(),
            "whole-model snapshot rejected by a carve"
        );
        stage.shape.qsa_alloc = 2;
        assert!(
            session_sizes(&g, &stage).is_err(),
            "carve past the last QSA ordinal rejected"
        );
        stage.shape.qsa_alloc = 1;
        stage.shape.gdn_alloc = 7;
        assert!(
            session_sizes(&g, &stage).is_err(),
            "carve past the GDN rows rejected"
        );
    }
    let bad = ModelGeometry {
        ssm_state_size: i64::MAX,
        ..g
    };
    assert!(
        state_sizes(&bad).is_err(),
        "running-state arithmetic overflow rejected"
    );
    let bad = ModelGeometry {
        qsa_interval: 0,
        ..g
    };
    assert!(
        state_sizes(&bad).is_err(),
        "zero layer interval rejected before division"
    );
    let bad = ModelGeometry {
        n_head_kv: i64::MAX,
        ..g
    };
    assert_eq!(
        kv_bytes(&draft.st, &bad, 9, false),
        0,
        "KV byte overflow rejected"
    );

    // Fault injection through the host transfer backend.
    let reset = |mem: &mut HostMemory| {
        let originals = pristine.clone();
        for (region, bytes) in originals {
            mem.regions.insert(region, bytes);
        }
        mem.ple_prev = [-1, -1];
        mem.reset_counters();
    };
    reset(&mut mem);
    mem.fail_sync = 1;
    assert!(
        matches!(
            snapshot_restore(&image, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::TransferFailed(_)
        ),
        "pre-transfer synchronization failure is fatal"
    );
    assert!(
        mem.copy_calls == 0 && unchanged(&mem),
        "pre-sync failure did not mutate state"
    );
    reset(&mut mem);
    mem.fail_copy = 1;
    assert!(
        matches!(
            snapshot_restore(&image, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::TransferFailed(_)
        ),
        "first transfer failure is fatal"
    );
    assert!(unchanged(&mem), "first-copy failure did not mutate state");
    reset(&mut mem);
    mem.fail_copy = 2;
    assert!(
        matches!(
            snapshot_restore(&image, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::TransferFailed(_)
        ),
        "partial transfer failure is fatal, not an invalid-image fallback"
    );
    assert!(
        !unchanged(&mem),
        "fault fixture genuinely produced partial state"
    );
    reset(&mut mem);
    mem.fail_sync = 2;
    assert!(
        matches!(
            snapshot_restore(&image, &ss, &g, &draft.st, &mut mem),
            RestoreOutcome::TransferFailed(_)
        ),
        "post-transfer synchronization failure is fatal"
    );
    assert!(
        mem.copy_calls > 0 && !unchanged(&mem),
        "post-sync failure occurred after state writes"
    );
    reset(&mut mem);
    assert_eq!(
        snapshot_restore(&image, &ss, &g, &draft.st, &mut mem),
        RestoreOutcome::Restored,
        "injected host transfer backend completes a valid restore"
    );
    assert_eq!(mem.get(StateRegion::Gdn), &image.live.gdn[..]);
    assert_eq!(mem.get(StateRegion::PleHist), &image.live.ple[..]);
    assert_eq!(
        mem.ple_prev,
        [8, 9],
        "successful restore publishes correct running state and PLE window"
    );
    kv_verify(
        image.kv.last().unwrap(),
        KvLayer::Draft,
        &draft.st,
        &g,
        9,
        false,
        &mut mem,
    )
    .expect("read-back verifies complete draft payload");
    mem.get_mut(kv_region(KvLayer::Draft, KvPool::K, false))[0] ^= 1;
    assert!(
        kv_verify(
            image.kv.last().unwrap(),
            KvLayer::Draft,
            &draft.st,
            &g,
            9,
            false,
            &mut mem
        )
        .is_err(),
        "read-back detects corrupted draft byte"
    );
    mem.get_mut(kv_region(KvLayer::Draft, KvPool::K, false))[0] ^= 1;
    mem.fail_copy = mem.copy_calls + 1;
    assert!(
        kv_verify(
            image.kv.last().unwrap(),
            KvLayer::Draft,
            &draft.st,
            &g,
            9,
            false,
            &mut mem
        )
        .is_err(),
        "read-back transfer failure is not a successful fingerprint"
    );
    reset(&mut mem);
    mem.copied_bytes = 0;
    let live_view = ConversationView {
        ids: &image.live.ids,
        images: &image.live.imgs,
        checkpoints: &image.checkpoints,
        cvec: true,
    };
    let full = snapshot_save(
        &live_view,
        &ss,
        &g,
        &draft.st,
        &mut mem,
        Default::default(),
        None,
    )
    .expect("full capture through host transfer backend");
    let full_copies = mem.copied_bytes;
    let reuse = ConversationKvReuse {
        kv: full.kv.clone(),
        captured_tokens: 9,
        unchanged_tokens: 9,
    };
    let peak = snapshot_capture_bytes(&reuse, &live_view, &ss, &g, &draft.st)
        .expect("incremental capture admission without transfers");
    mem.copied_bytes = 0;
    let mut reused = 0;
    let incremental = snapshot_save(
        &live_view,
        &ss,
        &g,
        &draft.st,
        &mut mem,
        reuse,
        Some(&mut reused),
    )
    .expect("incremental capture through host backend");
    assert!(
        reused > 0 && mem.copied_bytes + reused == full_copies,
        "reused byte count measures transfers actually omitted"
    );
    assert!(
        incremental.bytes() <= peak && incremental.live.gdn == full.live.gdn,
        "running state refreshed within admitted allocation"
    );
    for i in 0..full.kv.len() {
        assert!(
            equal(&incremental.kv[i], &full.kv[i]),
            "incremental and full capture agree across every payload"
        );
    }
    let mut malformed = ConversationKvReuse {
        kv: full.kv.clone(),
        captured_tokens: 9,
        unchanged_tokens: 9,
    };
    malformed.kv.last_mut().unwrap().k.pop_back().unwrap();
    mem.copy_calls = 0;
    mem.sync_calls = 0;
    assert!(
        snapshot_capture_bytes(&malformed, &live_view, &ss, &g, &draft.st).is_err(),
        "malformed retained draft rejected before admission"
    );
    assert!(
        mem.copy_calls == 0 && mem.sync_calls == 0,
        "invalid retained storage performs no device calls"
    );
    let reuse = ConversationKvReuse {
        kv: full.kv.clone(),
        captured_tokens: 9,
        unchanged_tokens: 9,
    };
    mem.fail_copy = mem.copy_calls + 1;
    assert!(
        snapshot_save(&live_view, &ss, &g, &draft.st, &mut mem, reuse, None).is_err(),
        "incremental capture copy failure is reported (nothing is published)"
    );
    let _ = IDX_BLOCK;
}

#[test]
fn validation_rejects_before_any_device_write_and_faults_are_fatal() {
    for format in [0, 1, 2] {
        for experts in [256, 512] {
            for zero_qsa in [false, true] {
                for ple in [false, true] {
                    fixture(format, experts, zero_qsa, ple);
                }
            }
        }
    }
}

#[test]
fn checkpoint_save_restore_round_trips_through_host_memory() {
    // A direct, single-layer round trip of the running state and PLE window.
    let g = ModelGeometry {
        n_layers: 4,
        ssm_state_size: 2,
        ssm_v_heads: 2,
        ssm_conv_channels: 8,
        ..ModelGeometry::default()
    };
    let z = state_sizes(&g).unwrap();
    let mut mem = HostMemory::new();
    mem.put(StateRegion::Gdn, (0..z.gdn).map(|i| i as u8).collect());
    mem.put(
        StateRegion::PleHist,
        (0..z.ple).map(|i| (i * 3) as u8).collect(),
    );
    for (kind, n) in [
        (IdxKind::Tail, z.tail),
        (IdxKind::Dead, z.dead),
        (IdxKind::BlockPos, z.block_pos),
    ] {
        mem.put(
            StateRegion::Idx { layer: 0, kind },
            (0..n).map(|i| (i * 5 + 1) as u8).collect(),
        );
    }
    let pooled = Pools::new(&g, 0);
    mem.put(
        kv_region(KvLayer::Main(0), KvPool::Pooled, false),
        vec![0; 26 * g.idx_key_dim as usize * 4],
    );
    let mut st = pooled.st.clone();
    st.idx_pooled_rows = 26;
    let ss = SessionSpec {
        shape: SessionShape {
            max_cells: 96,
            layer_hi: 4,
            gdn_alloc: g.n_gdn_layers(),
            qsa_alloc: 1,
            has_gdn_state: true,
            has_ple_hist: true,
            ..Default::default()
        },
        qsa: vec![st],
    };
    let mut c = ConversationCheckpoint {
        ids: vec![5, 6, 7, 8, 9],
        ..Default::default()
    };
    checkpoint_save(&mut c, &ss, &g, &mut mem).unwrap();
    assert_eq!(c.gdn.len(), z.gdn);
    let original: Vec<_> = mem.regions.iter().map(|(k, v)| (*k, v.clone())).collect();
    for region in [StateRegion::Gdn, StateRegion::PleHist] {
        mem.get_mut(region).fill(0xee);
    }
    checkpoint_restore(&c, &ss, &g, &mut mem).unwrap();
    for (region, bytes) in original {
        if matches!(region, StateRegion::Kv { .. }) {
            continue;
        }
        assert_eq!(mem.get(region), &bytes[..], "{region:?}");
    }
    assert_eq!(mem.ple_prev, [8, 9]);
    let row = 5 / IDX_BLOCK as usize;
    let at = row * g.idx_key_dim as usize * 4;
    assert_eq!(
        &mem.get(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[at..at + z.dead],
        &c.dead[..]
    );
}

// ---------------------------------------------------------------------------------------------------------------
// Differential tests against the ORIGINAL C++ (golden/gen_state_golden.cpp).

fn golden_state() -> serde_json::Value {
    serde_json::from_str(include_str!("golden/state_golden.json")).expect("state golden parses")
}
fn fnv(bytes: impl IntoIterator<Item = u8>) -> String {
    let mut h: u64 = 1469598103934665603;
    for b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(1099511628211);
    }
    format!("{h:016x}")
}
fn fnv_buf(buffer: &super::buffer::ConversationBuffer) -> String {
    let mut all = Vec::with_capacity(buffer.size());
    buffer.visit(0, buffer.size(), |chunk, _| {
        all.extend_from_slice(chunk);
        true
    });
    fnv(all)
}
fn assert_kv(json: &serde_json::Value, k: &ConversationKv, ctx: &str) {
    let n = |key: &str| json[key].as_i64().unwrap();
    assert_eq!(i64::from(k.format), n("format"), "{ctx}: format");
    assert_eq!(
        [
            k.cells,
            k.heads,
            k.head_dim,
            k.page_size,
            k.pooled_rows,
            k.idx_dim
        ],
        [
            n("cells"),
            n("heads"),
            n("head_dim"),
            n("page_size"),
            n("pooled_rows"),
            n("idx_dim")
        ],
        "{ctx}: geometry fields"
    );
    assert_eq!(k.bytes() as i64, n("bytes"), "{ctx}: bytes");
    let sizes: Vec<i64> = json["sizes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let got: Vec<i64> = k.buffers().iter().map(|b| b.size() as i64).collect();
    assert_eq!(got, sizes, "{ctx}: payload sizes");
    let hashes: Vec<&str> = json["hash"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let got: Vec<String> = k.buffers().into_iter().map(fnv_buf).collect();
    assert_eq!(got, hashes, "{ctx}: payload hashes");
}
fn assert_checkpoint(json: &serde_json::Value, c: &ConversationCheckpoint, ctx: &str) {
    assert_eq!(
        c.ids.len() as u64,
        json["ids"].as_u64().unwrap(),
        "{ctx}: ids"
    );
    assert_eq!(c.used, json["used"].as_u64().unwrap(), "{ctx}: used");
    assert_eq!(
        c.bytes() as u64,
        json["bytes"].as_u64().unwrap(),
        "{ctx}: bytes"
    );
    let got = [&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos].map(|v| fnv(v.iter().copied()));
    let want: Vec<&str> = json["hash"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(got.to_vec(), want, "{ctx}: running-state hashes");
}
fn assert_image(json: &serde_json::Value, s: &SavedConversation, ctx: &str) {
    assert_eq!(
        s.bytes() as u64,
        json["bytes"].as_u64().unwrap(),
        "{ctx}: image bytes"
    );
    assert_checkpoint(&json["live"], &s.live, &format!("{ctx} live"));
    assert_checkpoint(
        &json["checkpoint"],
        &s.checkpoints[0],
        &format!("{ctx} checkpoint"),
    );
    let kv = json["kv"].as_array().unwrap();
    assert_eq!(kv.len(), s.kv.len(), "{ctx}: layer count");
    for (i, (j, k)) in kv.iter().zip(&s.kv).enumerate() {
        assert_kv(j, k, &format!("{ctx} kv{i}"));
    }
}

#[test]
fn golden_geometry_and_carve_sizes_match_the_original() {
    for case in golden_state()["state_cases"].as_array().unwrap() {
        let key: Vec<i64> = case["geometry"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let g = ModelGeometry {
            n_embd: key[0],
            n_layers: key[1],
            qsa_interval: key[2],
            ssm_state_size: key[3],
            ssm_k_heads: key[4],
            ssm_v_heads: key[5],
            ssm_d_conv: key[6],
            ssm_conv_channels: key[7],
            ssm_value_dim: key[8],
            n_head: key[9],
            n_head_kv: key[10],
            head_dim: key[11],
            idx_q_heads: key[12],
            idx_key_dim: key[13],
            hc: key[14],
            hc_lr: key[15],
            n_expert: key[16],
            n_ff: key[17],
        };
        assert_eq!(g.key().to_vec(), key);
        let sizes = |z: super::state::StateSizes| {
            [z.gdn, z.ple, z.tail, z.dead, z.block_pos]
                .map(|v| v as u64)
                .to_vec()
        };
        let want = |name: &str| -> Vec<u64> {
            case[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect()
        };
        let whole = state_sizes(&g);
        assert_eq!(whole.is_ok(), case["whole_ok"].as_bool().unwrap(), "{case}");
        if let Ok(z) = whole {
            assert_eq!(sizes(z), want("whole"), "{case}");
        }
        let spec = SessionSpec {
            shape: SessionShape {
                gdn_alloc: case["gdn_alloc"].as_i64().unwrap(),
                qsa_ord0: case["qsa_ord0"].as_i64().unwrap(),
                qsa_alloc: case["qsa_alloc"].as_i64().unwrap(),
                ..Default::default()
            },
            qsa: Vec::new(),
        };
        let session = session_sizes(&g, &spec);
        assert_eq!(
            session.is_ok(),
            case["session_ok"].as_bool().unwrap(),
            "{case}"
        );
        if let Ok(z) = session {
            assert_eq!(sizes(z), want("session"), "{case}");
        }
    }
}

#[test]
fn golden_layer_layouts_and_payload_hashes_match_the_original() {
    let golden = golden_state();
    let cases = golden["kv_cases"].as_array().unwrap();
    assert!(cases.len() > 200);
    let mut cached: Option<(i32, i32, i64, HostMemory, Fixture)> = None;
    for case in cases {
        let (fmt, mode, rot) = (
            case["fmt"].as_i64().unwrap() as i32,
            case["mode"].as_i64().unwrap() as i32,
            case["rot"].as_i64().unwrap(),
        );
        let upto = case["upto"].as_i64().unwrap();
        if cached
            .as_ref()
            .is_none_or(|c| (c.0, c.1, c.2) != (fmt, mode, rot))
        {
            let mut mem = HostMemory::new();
            let mut f = Fixture::new(&mut mem, KvLayer::Main(0), fmt, mode);
            f.st.kv_rot = rot != 0;
            f.fill(&mut mem, 13);
            cached = Some((fmt, mode, rot, mem, f));
        }
        let (_, _, _, mem, f) = cached.as_mut().unwrap();
        let index = mode != 2;
        let ctx = format!("fmt {fmt} mode {mode} rot {rot} upto {upto}");
        assert_eq!(
            kv_bytes(&f.st, &f.g, upto, index) as u64,
            case["bytes"].as_u64().unwrap(),
            "{ctx}: kv_bytes"
        );
        let mut image = ConversationKv::default();
        let saved = kv_save(&mut image, f.layer, &f.st, &f.g, upto, index, 0, mem, None);
        assert_eq!(
            saved.is_ok(),
            case["ok"].as_bool().unwrap(),
            "{ctx}: save outcome"
        );
        if saved.is_ok() {
            assert_kv(&case["image"], &image, &ctx);
        }
    }
}

#[test]
fn golden_whole_session_snapshots_match_the_original() {
    let golden = golden_state();
    for case in golden["session_cases"].as_array().unwrap() {
        let (fmt, mode, experts) = (
            case["fmt"].as_i64().unwrap() as i32,
            case["mode"].as_i64().unwrap() as i32,
            case["experts"].as_i64().unwrap(),
        );
        let ctx = format!("fmt {fmt} mode {mode} experts {experts}");
        let seen = full_session(fmt, mode, experts);
        assert_eq!(
            seen.estimate as u64,
            case["estimate"].as_u64().unwrap(),
            "{ctx}: snapshot_bytes"
        );
        assert_image(&case["a"], &seen.a, &format!("{ctx} A"));
        assert_image(&case["b"], &seen.b, &format!("{ctx} B"));
        assert!(case["restored_ok"].as_bool().unwrap());
        assert_image(
            &case["restored"],
            &seen.restored,
            &format!("{ctx} restored"),
        );
        let ple: Vec<i64> = case["ple_prev"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(
            seen.ple_prev.map(i64::from).to_vec(),
            ple,
            "{ctx}: ple_prev"
        );
    }
}
