//! Moved out of the parent module by STRA-338: fn fixture.

#[allow(unused_imports)]
use super::*;


pub(super) fn fixture(format: i32, experts: i64, zero_qsa: bool, ple: bool) {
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
