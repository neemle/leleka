//! The fixture of the snapshot tests: a small model with a first, a last and a drafter layer registered in host
//! memory, a complete saved image, and the checks `Fx` runs on it (sizes, save, restore, rejection before any write).

use super::{
    ConversationCheckpoint, ConversationImageKey, ConversationKvReuse, ConversationView, HostMemory, IDX_BLOCK,
    KvLayer, KvPool, KvTarget, ModelGeometry, Pools, RestoreOutcome, SavedConversation, SessionShape, SessionSpec,
    SnapshotSession, StateRegion, checkpoint_validate, equal, kv_bytes, kv_region, kv_verify, session_sizes,
    snapshot_bytes, snapshot_capture_bytes, snapshot_restore, snapshot_save, snapshot_validate, state_sizes,
};
use crate::conversation::model::ConvResult;
use crate::conversation::state::StateSizes;

/// The three layers' pools of the fixture: the first and last main layers and the drafter.
struct Layers {
    first: Pools,
    last: Pools,
    draft: Pools,
}

fn fixture_geometry(experts: i64, zero_qsa: bool) -> ModelGeometry {
    ModelGeometry {
        n_layers: if zero_qsa { 3 } else { 8 },
        n_expert: experts,
        ssm_state_size: 2,
        ssm_v_heads: 2,
        ssm_conv_channels: 8,
        n_head_kv: 1,
        head_dim: 64,
        idx_key_dim: 8,
        ..ModelGeometry::default()
    }
}

fn fixture_session(g: &ModelGeometry, layers: &Layers, zero_qsa: bool, ple: bool) -> SessionSpec {
    let (first, last) = (&layers.first, &layers.last);
    SessionSpec {
        shape: SessionShape {
            max_cells: 96,
            layer_hi: g.n_layers,
            gdn_alloc: g.n_gdn_layers(),
            qsa_alloc: g.n_qsa_layers(),
            has_gdn_state: true,
            has_ple_hist: ple,
            ..Default::default()
        },
        qsa: if zero_qsa { Vec::new() } else { vec![first.st.clone(), last.st.clone()] },
    }
}

fn fixture_checkpoint(z: &StateSizes, ple: bool, n_qsa: usize, tokens: usize) -> ConversationCheckpoint {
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
}

fn fixture_image(
    g: &ModelGeometry,
    z: &StateSizes,
    layers: &Layers,
    (zero_qsa, ple): (bool, bool),
) -> SavedConversation {
    let n_qsa = g.n_qsa_layers() as usize;
    let mut image = SavedConversation {
        geometry: g.key(),
        layer_hi: g.n_layers,
        live: fixture_checkpoint(z, ple, n_qsa, 9),
        checkpoints: vec![fixture_checkpoint(z, ple, n_qsa, 5)],
        ..Default::default()
    };
    image.kv.reserve_exact(n_qsa + 1);
    if !zero_qsa {
        image.kv.push(layers.first.image(g, true));
        image.kv.push(layers.last.image(g, true));
    }
    image.kv.push(layers.draft.image(g, false));
    image
}

fn view_of(image: &SavedConversation) -> ConversationView<'_> {
    ConversationView { ids: &image.live.ids, images: &image.live.imgs, checkpoints: &image.checkpoints, cvec: true }
}

fn region_snapshot(mem: &HostMemory) -> Vec<(StateRegion, Vec<u8>)> {
    let mut all: Vec<_> = mem.regions.iter().map(|(k, v)| (*k, v.clone())).collect();
    all.sort_by_key(|(k, _)| format!("{k:?}"));
    all
}

/// One fixture instance: the model, its pools registered in the host memory, a complete image and the pristine regions.
struct Fx {
    g: ModelGeometry,
    z: StateSizes,
    draft: Pools,
    ss: SessionSpec,
    image: SavedConversation,
    mem: HostMemory,
    pristine: Vec<(StateRegion, Vec<u8>)>,
}

impl Fx {
    fn new(format: i32, experts: i64, zero_qsa: bool, ple: bool) -> Self {
        let g = fixture_geometry(experts, zero_qsa);
        let z = state_sizes(&g).expect("checked canonical/pruned/zero-QSA sizing");
        let layers =
            Layers { first: Pools::new(&g, format), last: Pools::new(&g, format), draft: Pools::new(&g, format) };
        let mut mem = HostMemory::new();
        mem.put(StateRegion::Gdn, vec![0xa5; z.gdn]);
        mem.put(StateRegion::PleHist, vec![0xa5; if ple { z.ple } else { 0 }]);
        layers.first.register(&mut mem, KvLayer::Main(0), Some(0));
        layers.last.register(&mut mem, KvLayer::Main(1), Some(1));
        layers.draft.register(&mut mem, KvLayer::Draft, None);
        let ss = fixture_session(&g, &layers, zero_qsa, ple);
        let image = fixture_image(&g, &z, &layers, (zero_qsa, ple));
        snapshot_validate(&image, &ss, &g, &layers.draft.st).expect("complete image validates without a device");
        let estimate = snapshot_bytes(&view_of(&image), &ss, &g, &layers.draft.st)
            .expect("capture estimate works without a device");
        assert_eq!(estimate, image.bytes(), "estimate covers checkpoint/indexer/spare payloads");
        let pristine = region_snapshot(&mem);
        Fx { g, z, draft: layers.draft, ss, image, mem, pristine }
    }

    fn unchanged(&self) -> bool {
        region_snapshot(&self.mem) == self.pristine && self.mem.ple_prev == [-1, -1]
    }

    fn restore(&mut self) -> RestoreOutcome {
        snapshot_restore(&self.image, &self.ss, &self.g, &self.draft.st, &mut self.mem)
    }

    fn reject(&mut self, mutate: &dyn Fn(&mut SavedConversation), label: &str) {
        let mut bad = self.image.clone();
        mutate(&mut bad);
        let outcome = snapshot_restore(&bad, &self.ss, &self.g, &self.draft.st, &mut self.mem);
        assert!(matches!(outcome, RestoreOutcome::Invalid(_)), "{label}");
        assert!(self.unchanged(), "invalid restore did not touch any layer or running-state buffer ({label})");
        assert_eq!(self.mem.copy_calls + self.mem.sync_calls, 0, "invalid restore performs no device calls ({label})");
    }

    fn reset(&mut self) {
        let originals = self.pristine.clone();
        for (region, bytes) in originals {
            self.mem.regions.insert(region, bytes);
        }
        self.mem.ple_prev = [-1, -1];
        self.mem.reset_counters();
    }

    fn rejects_corrupted_layers(&mut self) {
        self.reject(
            &|s| s.kv.last_mut().unwrap().k.pop_back().unwrap(),
            "late draft corruption rejected before first layer write",
        );
        self.reject(&|s| s.geometry[16] = 128, "different expert geometry rejected");
        self.reject(&|s| s.live.stage_parts.push(Default::default()), "layer-split live state rejected before writes");
        self.reject(
            &|s| s.checkpoints[0].stage_parts.push(Default::default()),
            "layer-split checkpoint rejected before writes",
        );
        self.reject(
            &|s| {
                s.kv.pop();
            },
            "missing KV layer rejected",
        );
        self.reject(
            &|s| {
                s.live.gdn.pop();
            },
            "bad live recurrence rejected",
        );
    }

    fn rejects_foreign_state(&mut self) {
        self.reject(
            &|s| {
                s.checkpoints.last_mut().unwrap().gdn.pop();
            },
            "bad retained checkpoint rejected",
        );
        self.reject(&|s| s.checkpoints.last_mut().unwrap().ids[0] = 99, "foreign checkpoint prefix rejected");
        self.reject(&|s| s.checkpoints.last_mut().unwrap().imgs[0].hash += 1, "foreign checkpoint image rejected");
        self.reject(&|s| s.live.imgs[0].start = -1, "negative image position rejected");
        self.reject(&|s| s.live.ids[0] = -1, "negative live token rejected");
        self.reject(&|s| s.live.ple.push(0), "PLE size/enabled mismatch rejected");
        self.reject(&|s| s.live.tails.push(0), "tail size/zero-QSA mismatch rejected");
    }

    fn rejects_indexer_state(&mut self) {
        self.reject(&|s| s.kv[1].pooled.pop_back().unwrap(), "late indexer spare row corruption rejected");
        self.reject(
            &|s| {
                s.live.dead.pop();
            },
            "missing indexer spare key rejected",
        );
        self.reject(
            &|s| {
                s.live.block_pos.pop();
            },
            "missing indexer metadata rejected",
        );
        let mut without = self.ss.clone();
        without.qsa.clear();
        let missing = snapshot_validate(&self.image, &without, &self.g, &self.draft.st);
        assert!(missing.is_err(), "missing QSA targets rejected");
        self.reject(&|s| s.layer_lo = 4, "snapshot from another layer range rejected");
    }

    /// #216's carve: a split stage owning layers [4, 8) holds GDN rows 3..5 and QSA ordinal 1 only.
    fn carve_checks(&self) {
        let (g, z, image) = (&self.g, &self.z, &self.image);
        let mut stage = self.ss.clone();
        stage.shape.layer_lo = 4;
        stage.shape.gdn_alloc = 3;
        stage.shape.qsa_ord0 = 1;
        stage.shape.qsa_alloc = 1;
        let zs = session_sizes(g, &stage).unwrap();
        assert!(zs.gdn == z.gdn / 6 * 3 && zs.tail == z.tail, "carved session sizes cover the owned rows only");
        assert!(checkpoint_validate(&image.live, &stage, g).is_err(), "whole-model checkpoint rejected by a carve");
        let mut part = image.live.clone();
        part.gdn.resize(zs.gdn, 0);
        part.tails.resize(zs.tail, 0);
        part.dead.resize(zs.dead, 0);
        part.block_pos.resize(zs.block_pos, 0);
        checkpoint_validate(&part, &stage, g).expect("carve-sized checkpoint validates");
        assert!(
            snapshot_validate(image, &stage, g, &self.draft.st).is_err(),
            "whole-model snapshot rejected by a carve"
        );
        stage.shape.qsa_alloc = 2;
        assert!(session_sizes(g, &stage).is_err(), "carve past the last QSA ordinal rejected");
        stage.shape.qsa_alloc = 1;
        stage.shape.gdn_alloc = 7;
        assert!(session_sizes(g, &stage).is_err(), "carve past the GDN rows rejected");
    }

    fn arithmetic_overflows(&self) {
        let g = self.g;
        let bad = ModelGeometry { ssm_state_size: i64::MAX, ..g };
        assert!(state_sizes(&bad).is_err(), "running-state arithmetic overflow rejected");
        let bad = ModelGeometry { qsa_interval: 0, ..g };
        assert!(state_sizes(&bad).is_err(), "zero layer interval rejected before division");
        let bad = ModelGeometry { n_head_kv: i64::MAX, ..g };
        assert_eq!(kv_bytes(&self.draft.st, &bad, 9, false), 0, "KV byte overflow rejected");
    }

    fn expect_transfer_failure(&mut self, label: &str) {
        assert!(matches!(self.restore(), RestoreOutcome::TransferFailed(_)), "{label}");
    }

    /// Fault injection through the host transfer backend.
    fn transfer_faults(&mut self) {
        self.reset();
        self.mem.fail_sync = 1;
        self.expect_transfer_failure("pre-transfer synchronization failure is fatal");
        assert!(self.mem.copy_calls == 0 && self.unchanged(), "pre-sync failure did not mutate state");
        self.reset();
        self.mem.fail_copy = 1;
        self.expect_transfer_failure("first transfer failure is fatal");
        assert!(self.unchanged(), "first-copy failure did not mutate state");
        self.reset();
        self.mem.fail_copy = 2;
        self.expect_transfer_failure("partial transfer failure is fatal, not an invalid-image fallback");
        assert!(!self.unchanged(), "fault fixture genuinely produced partial state");
        self.reset();
        self.mem.fail_sync = 2;
        self.expect_transfer_failure("post-transfer synchronization failure is fatal");
        assert!(self.mem.copy_calls > 0 && !self.unchanged(), "post-sync failure occurred after state writes");
    }

    fn readback(&mut self) -> ConvResult<u64> {
        let draft = self.image.kv.last().unwrap();
        let target = KvTarget { layer: KvLayer::Draft, st: &self.draft.st, g: &self.g, upto: 9, has_index_rows: false };
        kv_verify(draft, target, &mut self.mem)
    }

    fn restore_and_readback(&mut self) {
        self.reset();
        assert_eq!(
            self.restore(),
            RestoreOutcome::Restored,
            "injected host transfer backend completes a valid restore"
        );
        assert_eq!(self.mem.get(StateRegion::Gdn), &self.image.live.gdn[..]);
        assert_eq!(self.mem.get(StateRegion::PleHist), &self.image.live.ple[..]);
        assert_eq!(self.mem.ple_prev, [8, 9], "successful restore publishes correct running state and PLE window");
        self.readback().expect("read-back verifies complete draft payload");
        self.mem.get_mut(kv_region(KvLayer::Draft, KvPool::K, false))[0] ^= 1;
        assert!(self.readback().is_err(), "read-back detects corrupted draft byte");
        self.mem.get_mut(kv_region(KvLayer::Draft, KvPool::K, false))[0] ^= 1;
        self.mem.fail_copy = self.mem.copy_calls + 1;
        assert!(self.readback().is_err(), "read-back transfer failure is not a successful fingerprint");
    }

    fn reuse_of(full: &SavedConversation) -> ConversationKvReuse {
        ConversationKvReuse { kv: full.kv.clone(), captured_tokens: 9, unchanged_tokens: 9 }
    }

    fn incremental_capture(&mut self) {
        self.reset();
        self.mem.copied_bytes = 0;
        let live_view = view_of(&self.image);
        let (ss, g, st) = (&self.ss, &self.g, &self.draft.st);
        let session = SnapshotSession { ss, g, draft: st };
        let full = snapshot_save(&live_view, session, &mut self.mem, Default::default(), None)
            .expect("full capture through host transfer backend");
        let full_copies = self.mem.copied_bytes;
        let reuse = Self::reuse_of(&full);
        let peak = snapshot_capture_bytes(&reuse, &live_view, ss, g, st)
            .expect("incremental capture admission without transfers");
        self.mem.copied_bytes = 0;
        let mut reused = 0;
        let incremental = snapshot_save(&live_view, session, &mut self.mem, reuse, Some(&mut reused))
            .expect("incremental capture through host backend");
        assert!(
            reused > 0 && self.mem.copied_bytes + reused == full_copies,
            "reused byte count measures transfers actually omitted"
        );
        assert!(
            incremental.bytes() <= peak && incremental.live.gdn == full.live.gdn,
            "running state refreshed within admitted allocation"
        );
        for i in 0..full.kv.len() {
            assert!(equal(&incremental.kv[i], &full.kv[i]), "incremental and full capture agree across every payload");
        }
        self.malformed_reuse(&full);
    }

    fn malformed_reuse(&mut self, full: &SavedConversation) {
        let live_view = view_of(&self.image);
        let (ss, g, st) = (&self.ss, &self.g, &self.draft.st);
        let session = SnapshotSession { ss, g, draft: st };
        let mut malformed = Self::reuse_of(full);
        malformed.kv.last_mut().unwrap().k.pop_back().unwrap();
        self.mem.copy_calls = 0;
        self.mem.sync_calls = 0;
        assert!(
            snapshot_capture_bytes(&malformed, &live_view, ss, g, st).is_err(),
            "malformed retained draft rejected before admission"
        );
        assert!(
            self.mem.copy_calls == 0 && self.mem.sync_calls == 0,
            "invalid retained storage performs no device calls"
        );
        let reuse = Self::reuse_of(full);
        self.mem.fail_copy = self.mem.copy_calls + 1;
        assert!(
            snapshot_save(&live_view, session, &mut self.mem, reuse, None).is_err(),
            "incremental capture copy failure is reported (nothing is published)"
        );
    }
}

pub(super) fn fixture(format: i32, experts: i64, zero_qsa: bool, ple: bool) {
    let mut fx = Fx::new(format, experts, zero_qsa, ple);
    fx.rejects_corrupted_layers();
    fx.rejects_foreign_state();
    if !zero_qsa {
        fx.rejects_indexer_state();
        fx.carve_checks();
    }
    fx.arithmetic_overflows();
    fx.transfer_faults();
    fx.restore_and_readback();
    fx.incremental_capture();
    let _ = IDX_BLOCK;
}
