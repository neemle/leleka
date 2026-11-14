//! The whole-session scenario of the snapshot tests: a main and a draft layer with running state and checkpoints in
//! one host memory, saved and restored, with the observations compared against the golden values.

use super::{
    ConversationCheckpoint, ConversationImageKey, ConversationKv, ConversationKvReuse, Fixture, HYBRID, HostMemory,
    IdxKind, KV_INT8, KV_VALUE_INT8, KvLayer, KvPool, KvTarget, ModelGeometry, Observation, QsaDesc, RestoreOutcome,
    SavedConversation, SessionShape, SessionSpec, SnapshotSession, StateRegion, checkpoint_restore, checkpoint_save,
    equal, kv_region, kv_verify, mk_view, snapshot_bytes, snapshot_capture_bytes, snapshot_restore, snapshot_save,
    state_sizes,
};
use crate::conversation::model::ConvResult;
use crate::conversation::state::StateSizes;

/// The whole-session fixture: a main and a draft layer in one host memory, the session spec and the checkpoints.
struct Session {
    mem: HostMemory,
    main: Fixture,
    draft: Fixture,
    g: ModelGeometry,
    ss: SessionSpec,
    images: Vec<ConversationImageKey>,
    checkpoints: Vec<ConversationCheckpoint>,
    sizes: StateSizes,
}

fn session_geometry(mut g: ModelGeometry, experts: i64) -> ModelGeometry {
    g.n_layers = 4;
    g.n_expert = experts;
    g.ssm_state_size = 2;
    g.ssm_v_heads = 2;
    g.ssm_conv_channels = 8;
    g
}

/// Register the running-state regions; returns the main layer's descriptor with the indexer buffers present.
fn put_session_regions(mem: &mut HostMemory, sizes: &StateSizes, mut main_st: QsaDesc) -> QsaDesc {
    mem.put(StateRegion::Gdn, vec![0; sizes.gdn]);
    mem.put(StateRegion::PleHist, vec![0; sizes.ple]);
    main_st.idx_tail = true;
    main_st.idx_dead = true;
    main_st.idx_block_pos = true;
    mem.put(StateRegion::Idx { layer: 0, kind: IdxKind::Tail }, vec![0; sizes.tail]);
    mem.put(StateRegion::Idx { layer: 0, kind: IdxKind::Dead }, vec![0; sizes.dead]);
    mem.put(StateRegion::Idx { layer: 0, kind: IdxKind::BlockPos }, vec![0; sizes.block_pos]);
    main_st
}

fn session_spec(g: &ModelGeometry, main_st: QsaDesc) -> SessionSpec {
    SessionSpec {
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
    }
}

impl Session {
    fn new(fmt: i32, mode: i32, experts: i64) -> Self {
        let mut mem = HostMemory::new();
        let main = Fixture::new(&mut mem, KvLayer::Main(0), fmt, mode);
        let draft_fmt = if fmt == HYBRID || fmt == KV_VALUE_INT8 { KV_INT8 } else { fmt };
        let draft = Fixture::new(&mut mem, KvLayer::Draft, draft_fmt, 2);
        let g = session_geometry(main.g, experts);
        let sizes = state_sizes(&g).expect("whole-session geometry sizes");
        let main_st = put_session_regions(&mut mem, &sizes, main.st.clone());
        let ss = session_spec(&g, main_st);
        Session { mem, main, draft, g, ss, images: Vec::new(), checkpoints: Vec::new(), sizes }
    }

    /// A real indexer maintains its spare pooled row as a copy of idx_dead.
    fn spare(&mut self, ids_len: usize) {
        let dead = self.mem.get(StateRegion::Idx { layer: 0, kind: IdxKind::Dead }).to_vec();
        let at = (ids_len / 4) * self.g.idx_key_dim as usize * 4;
        self.mem.get_mut(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[at..at + dead.len()]
            .copy_from_slice(&dead);
    }

    fn fill(&mut self, salt: u8, ids_len: usize) {
        self.main.fill(&mut self.mem, salt);
        self.draft.fill(&mut self.mem, salt);
        for region in [
            StateRegion::Gdn,
            StateRegion::PleHist,
            StateRegion::Idx { layer: 0, kind: IdxKind::Tail },
            StateRegion::Idx { layer: 0, kind: IdxKind::Dead },
            StateRegion::Idx { layer: 0, kind: IdxKind::BlockPos },
        ] {
            self.mem.get_mut(region).fill(salt);
        }
        self.spare(ids_len);
    }

    fn save_checkpoint(&mut self, ids: &[i32]) {
        let mut checkpoint = ConversationCheckpoint { ids: ids.to_vec(), ..Default::default() };
        checkpoint_save(&mut checkpoint, &self.ss, &self.g, &mut self.mem).expect("save complete running checkpoint");
        checkpoint.used = 17;
        self.checkpoints = vec![checkpoint];
    }

    fn save(&mut self, ids: &[i32]) -> ConvResult<SavedConversation> {
        let view = mk_view(ids, &self.images, &self.checkpoints);
        let session = SnapshotSession { ss: &self.ss, g: &self.g, draft: &self.draft.st };
        snapshot_save(&view, session, &mut self.mem, Default::default(), None)
    }

    fn restore(&mut self, image: &SavedConversation) -> RestoreOutcome {
        snapshot_restore(image, &self.ss, &self.g, &self.draft.st, &mut self.mem)
    }

    fn estimate(&self, ids: &[i32]) -> usize {
        snapshot_bytes(&mk_view(ids, &self.images, &self.checkpoints), &self.ss, &self.g, &self.draft.st).unwrap()
    }

    /// A refused restore of a corrupted image leaves every tested byte as it was.
    fn refused_restore_preserves(&mut self, a: &SavedConversation, b: &SavedConversation, ids: &[i32]) {
        let mut bad = a.clone();
        bad.kv.last_mut().unwrap().k.pop_back().unwrap();
        assert!(
            matches!(self.restore(&bad), RestoreOutcome::Invalid(_)),
            "reject invalid late draft before any main-layer write"
        );
        let restored = self.save(ids).expect("capture B after refused restore");
        assert!(
            restored.live.gdn == b.live.gdn
                && restored.live.dead == b.live.dead
                && equal(&restored.kv[0], &b.kv[0])
                && equal(&restored.kv[1], &b.kv[1]),
            "refusal preserves all tested state"
        );
    }

    fn restore_a_exactly(&mut self, a: &SavedConversation, ids: &[i32]) -> SavedConversation {
        assert_eq!(self.restore(a), RestoreOutcome::Restored, "restore complete A");
        let restored = self.save(ids).expect("capture restored A");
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
        assert_eq!(self.mem.ple_prev, [64, 65], "PLE token window reconstructed");
        restored
    }

    /// Capture with the retained pages of `reuse`: (admitted peak, snapshot, reused bytes).
    fn capture_incremental(&mut self, ids: &[i32], reuse: ConversationKvReuse) -> (usize, SavedConversation, usize) {
        let view = mk_view(ids, &self.images, &self.checkpoints);
        let (ss, g, st) = (&self.ss, &self.g, &self.draft.st);
        let peak = snapshot_capture_bytes(&reuse, &view, ss, g, st).expect("admit incremental capture peak");
        let mut reused = 0usize;
        let session = SnapshotSession { ss, g, draft: st };
        let incremental = snapshot_save(&view, session, &mut self.mem, reuse, Some(&mut reused))
            .expect("capture with retained pages");
        (peak, incremental, reused)
    }

    /// One growth or rewind cycle: dirty the session from `dirty` on, capture with retained pages and compare.
    fn growth_cycle(&mut self, a: &SavedConversation, ids: &mut Vec<i32>, dirty: i64) {
        assert_eq!(self.restore(a), RestoreOutcome::Restored, "restore growth fixture base");
        let reuse = ConversationKvReuse { kv: a.kv.clone(), captured_tokens: 65, unchanged_tokens: dirty };
        let original = reuse.kv[0].v.first_address();
        self.main.fill_after(&mut self.mem, 91, dirty);
        self.draft.fill_after(&mut self.mem, 91, (dirty - 1).max(0));
        self.mem.get_mut(StateRegion::Gdn).fill(91);
        ids.resize(70, 0);
        for (i, id) in ids.iter_mut().enumerate().skip(65) {
            *id = i as i32 + 1;
        }
        self.spare(ids.len());
        let fresh = self.save(ids).expect("full capture reference after growth or rewind");
        let (peak, incremental, reused) = self.capture_incremental(ids, reuse);
        assert!(incremental.bytes() <= peak, "incremental allocation stays within admitted bound");
        assert!(
            incremental.live.gdn == fresh.live.gdn
                && incremental.live.ple == fresh.live.ple
                && incremental.live.dead == fresh.live.dead
                && equal(&incremental.kv[0], &fresh.kv[0])
                && equal(&incremental.kv[1], &fresh.kv[1]),
            "incremental capture equals full capture after growth or rewind"
        );
        assert_eq!(dirty >= 4, reused > 0, "only complete unchanged pages or rows are retained");
        assert_eq!(incremental.kv[0].v.first_address(), original, "growth never reallocates the retained payload");
        assert_eq!(self.restore(&incremental), RestoreOutcome::Restored, "restore segmented incremental snapshot");
        self.verify_draft(incremental.kv.last().unwrap(), 70);
        ids.truncate(65);
    }

    /// Read the draft's authoritative bytes and its ring back from the device after a restore of `upto` tokens.
    fn verify_draft(&mut self, image: &ConversationKv, upto: i64) {
        let target = KvTarget { layer: KvLayer::Draft, st: &self.draft.st, g: &self.g, upto, has_index_rows: false };
        kv_verify(image, target, &mut self.mem).expect("incremental draft authoritative and ring read-back");
    }

    fn assert_checkpoint_rebuild(&mut self, a: &SavedConversation) {
        checkpoint_restore(&a.checkpoints[0], &self.ss, &self.g, &mut self.mem)
            .expect("restore early running checkpoint");
        let spare_row = self.mem.get(kv_region(KvLayer::Main(0), KvPool::Pooled, false))[..self.sizes.dead].to_vec();
        assert_eq!(spare_row, a.checkpoints[0].dead, "checkpoint rebuilds spare row over a later completed block");
        assert_eq!(self.mem.ple_prev, [2, 3], "checkpoint PLE token window");
    }
}

/// `full_session` of conversation_snapshot_test.cpp.
pub(super) fn full_session(fmt: i32, mode: i32, experts: i64) -> Observation {
    let mut s = Session::new(fmt, mode, experts);
    let mut ids: Vec<i32> = (1..=65).collect();
    s.fill(13, ids.len());
    s.save_checkpoint(&ids[..3]);
    let estimate = s.estimate(&ids);
    let a = s.save(&ids).expect("capture complete A");
    assert_eq!(a.checkpoints[0].used, 17, "upstream checkpoint LRU stamp survives capture");
    s.fill(177, ids.len());
    let b = s.save(&ids).expect("capture complete B");
    assert_ne!(a.live.dead, b.live.dead, "different opening-state spare keys in regression fixture");
    s.refused_restore_preserves(&a, &b, &ids);
    let restored = s.restore_a_exactly(&a, &ids);
    let observation = Observation { estimate, a: a.clone(), b: b.clone(), restored, ple_prev: s.mem.ple_prev };
    for dirty in [65i64, 3, 0] {
        s.growth_cycle(&a, &mut ids, dirty);
    }
    s.assert_checkpoint_rebuild(&a);
    observation
}
