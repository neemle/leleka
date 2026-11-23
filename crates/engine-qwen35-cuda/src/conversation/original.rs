//! Adapter from the Original session owners (cuda-driver's
//! `OriginalSessionBytes`/`OriginalSessionControl`) to the conversation policy:
//! it translates the policy's region vocabulary, and turns the layout facts of
//! `OriginalSessionState` into the [`SessionSpec`] snapshot validation needs.
//!
//! Compiles only where the CUDA driver crate does; the policy it feeds is
//! device-independent and tested on every host.

use super::binding::SessionDevice;
use super::model::{
    HostPools, IdxKind, KvLayer, KvPool, ModelGeometry, QsaDesc, RingBlocks, SessionShape, SessionSpec, StateMemory,
    StateRegion, StreamMap,
};
use leleka_cuda_driver::{
    OriginalIdxKind, OriginalKvLayer, OriginalKvPool, OriginalQsaFacts, OriginalRegion, OriginalRingBlocks,
    OriginalSessionBytes, OriginalSessionControl, OriginalSessionFacts,
};

fn layer(l: KvLayer) -> OriginalKvLayer {
    match l {
        KvLayer::Main(owned) => OriginalKvLayer::Owned(owned),
        KvLayer::Draft => OriginalKvLayer::Draft,
    }
}

fn pool(p: KvPool) -> OriginalKvPool {
    match p {
        KvPool::K => OriginalKvPool::K,
        KvPool::V => OriginalKvPool::V,
        KvPool::KScale => OriginalKvPool::KScale,
        KvPool::VScale => OriginalKvPool::VScale,
        KvPool::Pooled => OriginalKvPool::Pooled,
    }
}

fn region(r: StateRegion) -> OriginalRegion {
    match r {
        StateRegion::Gdn => OriginalRegion::Gdn,
        StateRegion::PleHist => OriginalRegion::PleHist,
        StateRegion::Idx { layer, kind } => OriginalRegion::Idx {
            owned: layer,
            kind: match kind {
                IdxKind::Tail => OriginalIdxKind::Tail,
                IdxKind::Dead => OriginalIdxKind::Dead,
                IdxKind::BlockPos => OriginalIdxKind::BlockPos,
            },
        },
        StateRegion::Kv { layer: l, pool: p, resident } => {
            OriginalRegion::Kv { layer: layer(l), pool: pool(p), resident }
        }
    }
}

/// The pinned model's `ssm_k_heads`: the session layout does not carry it.
const SSM_K_HEADS: i64 = 16;

/// `ModelGeometry` of a session, for the compatibility key and the sizing.
pub fn model_geometry(facts: &OriginalSessionFacts) -> ModelGeometry {
    let g = &facts.geometry;
    ModelGeometry {
        n_embd: g.n_embd as i64,
        n_layers: g.n_layers as i64,
        qsa_interval: g.qsa_interval as i64,
        ssm_state_size: g.state_size as i64,
        ssm_k_heads: SSM_K_HEADS,
        ssm_v_heads: g.value_heads as i64,
        ssm_d_conv: g.conv_width as i64,
        ssm_conv_channels: g.conv_channels as i64,
        ssm_value_dim: g.value_dim as i64,
        n_head: g.heads as i64,
        n_head_kv: g.kv_heads as i64,
        head_dim: g.head_dim as i64,
        idx_q_heads: g.index_heads as i64,
        idx_key_dim: g.index_dim as i64,
        hc: g.hc as i64,
        hc_lr: g.hc_lr as i64,
        n_expert: g.experts as i64,
        n_ff: g.n_ff as i64,
    }
}

/// The authoritative host copy mirrors the pool set of the format.
fn host_pools(q: &OriginalQsaFacts) -> HostPools {
    if q.mode == 0 {
        return HostPools::default();
    }
    let mut pools = HostPools { k_pool: q.has("k_pool"), v_pool: q.has("v_pool"), ..HostPools::default() };
    int8_pools(q, &mut pools);
    q4_pools(q, &mut pools);
    pools
}

fn int8_pools(q: &OriginalQsaFacts, pools: &mut HostPools) {
    let int8 = q.kv_int8 || q.kv_hybrid;
    pools.k_q = int8 && !q.kv_q4 && q.has("k_q");
    pools.v_q = q.kv_int8 && !q.kv_q4 && q.has("v_q");
    pools.k_scale = q.kv_int8 && q.has("k_scale");
    pools.v_scale = q.kv_int8 && q.has("v_scale");
}

fn q4_pools(q: &OriginalQsaFacts, pools: &mut HostPools) {
    pools.k_q4 = q.kv_q4 && q.has("k_q4");
    pools.v_q4 = (q.kv_q4 || q.kv_hybrid) && q.has("v_q4");
}

fn stream_map(q: &OriginalQsaFacts) -> StreamMap {
    StreamMap {
        n_blocks: q.pages as i64,
        n_slots: q.slots as i64,
        complete: ["slot_block", "slot_stamp", "slot_ref", "miss_block", "miss_slot", "ctl"]
            .iter()
            .all(|name| q.has(name)),
    }
}

/// One owned QSA state as snapshot validation sees it.
pub fn qsa_desc(q: &OriginalQsaFacts, max_cells: usize) -> QsaDesc {
    QsaDesc {
        without_key: q.without_key,
        kv_int8: q.kv_int8,
        kv_q4: q.kv_q4,
        kv_hybrid: q.kv_hybrid,
        kv_rot: q.kv_rotate,
        k_pool: q.has("k_pool"),
        v_pool: q.has("v_pool"),
        k_q: q.has("k_q"),
        v_q: q.has("v_q"),
        k_scale: q.has("k_scale"),
        v_scale: q.has("v_scale"),
        k_q4: q.has("k_q4"),
        v_q4: q.has("v_q4"),
        page_table: q.has("page_table"),
        n_pages: q.pages as i64,
        max_cells: max_cells as i64,
        kv_mode: i32::from(q.mode),
        n_slots: q.slots as i64,
        host: host_pools(q),
        map: stream_map(q),
        idx_pooled_rows: q.pooled_rows as i64,
        idx_tail: q.has("idx_tail"),
        idx_dead: q.has("idx_dead"),
        idx_pooled: q.has("idx_pooled"),
        idx_block_pos: q.has("idx_block_pos"),
    }
}

/// The session carve and its QSA states (indexed by global ordinal).
pub fn session_spec(facts: &OriginalSessionFacts) -> SessionSpec {
    let ord0 = facts.qsa_ord0;
    let mut qsa = vec![QsaDesc::default(); ord0];
    qsa.extend(facts.qsa.iter().map(|q| qsa_desc(q, facts.max_cells)));
    SessionSpec {
        shape: SessionShape {
            max_cells: facts.max_cells as i64,
            layer_lo: facts.layer_lo as i64,
            layer_hi: facts.layer_hi as i64,
            qsa_ord0: ord0 as i64,
            qsa_alloc: facts.qsa_alloc as i64,
            gdn_alloc: facts.gdn_alloc as i64,
            has_gdn_state: facts.gdn_state_bytes != 0,
            has_ple_hist: facts.ple_hist_bytes != 0,
        },
        qsa,
    }
}

/// A session whose bytes are reached through the CUDA-driver owners.
pub struct OriginalDevice<T> {
    pub session: T,
    /// The memory services whose governor the free-memory reading follows.
    pub memory: leleka_memory::MemoryServices,
}

fn text(e: leleka_cuda_driver::Error) -> String {
    e.to_string()
}

impl<T: OriginalSessionBytes> StateMemory for OriginalDevice<T> {
    fn synchronize(&mut self) -> Result<(), String> {
        self.session.synchronize().map_err(text)
    }

    fn read(&mut self, r: StateRegion, offset: usize, dst: &mut [u8]) -> Result<(), String> {
        self.session.read(region(r), offset, dst).map_err(text)
    }

    fn write(&mut self, r: StateRegion, offset: usize, src: &[u8]) -> Result<(), String> {
        self.session.write(region(r), offset, src).map_err(text)
    }

    fn set_ple_prev(&mut self, prev: [i32; 2]) {
        self.session.set_ple_prev(prev);
    }

    fn reset_streaming_residency(&mut self, l: KvLayer) -> Result<(), String> {
        match l {
            KvLayer::Main(owned) => self.session.reset_stream_map(owned).map_err(text),
            KvLayer::Draft => Err("the drafter ring has no streaming map".into()),
        }
    }

    fn restore_ring(&mut self, l: KvLayer, format: i32, blocks: RingBlocks) -> Result<(), String> {
        let blocks = OriginalRingBlocks { begin: blocks.begin, end: blocks.end, slots: blocks.slots };
        self.session.restore_ring(layer(l), format, blocks).map_err(text)
    }
}

impl<T: OriginalSessionBytes + OriginalSessionControl> SessionDevice for OriginalDevice<T> {
    fn zero_session(&mut self) -> Result<(), String> {
        self.session.zero_session().map_err(text)
    }

    fn restore_draft(&mut self, resume: usize) -> Result<(), String> {
        self.session.restore_draft(resume).map_err(text)
    }

    fn available_memory(&mut self) -> Option<u64> {
        super::memory::available_memory(&self.memory)
    }

    fn set_steering(&mut self, enabled: bool) {
        self.session.set_steering(enabled);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::state::{checkpoint_targets, session_sizes, state_sizes};
    use leleka_cuda_driver::OriginalGeometryFacts;

    fn qsa_regions(streamed: bool) -> Vec<&'static str> {
        [
            "k_q",
            "v_q",
            "k_scale",
            "v_scale",
            "page_table",
            "idx_tail",
            "idx_dead",
            "idx_pooled",
            "idx_block_pos",
            "step",
            "attention_status",
            "pos_dev",
        ]
        .into_iter()
        .chain(streamed.then_some("slot_block"))
        .collect()
    }

    fn qsa_facts(ordinal: usize, streamed: bool) -> OriginalQsaFacts {
        OriginalQsaFacts {
            ordinal,
            mode: u8::from(streamed),
            pages: 1024,
            slots: if streamed { 80 } else { 1024 },
            pooled_rows: 1026,
            kv_int8: true,
            kv_q4: false,
            kv_hybrid: false,
            kv_rotate: false,
            without_key: false,
            regions: qsa_regions(streamed),
            host_kv_bytes: if streamed { 1 << 20 } else { 0 },
        }
    }

    fn geometry_facts() -> OriginalGeometryFacts {
        OriginalGeometryFacts {
            n_embd: 2560,
            n_layers: 48,
            qsa_interval: 4,
            state_size: 128,
            value_heads: 48,
            conv_width: 4,
            conv_channels: 10240,
            value_dim: 6144,
            heads: 24,
            kv_heads: 2,
            head_dim: 256,
            index_heads: 4,
            index_dim: 128,
            hc: 4,
            hc_lr: 320,
            experts: 512,
            n_ff: 640,
        }
    }

    fn facts(streamed: bool) -> OriginalSessionFacts {
        let qsa = (0..12).map(|j| qsa_facts(j, streamed)).collect();
        OriginalSessionFacts {
            geometry: geometry_facts(),
            max_cells: 4096,
            layer_lo: 0,
            layer_hi: 48,
            qsa_ord0: 0,
            qsa_alloc: 12,
            gdn_alloc: 36,
            gdn_state_bytes: 117_669_888,
            ple_hist_bytes: 368_640,
            qsa,
        }
    }

    #[test]
    fn the_original_session_facts_are_a_valid_snapshot_target() {
        let f = facts(false);
        let g = model_geometry(&f);
        assert_eq!(g, ModelGeometry::default(), "the pinned geometry round-trips through the layout facts");
        let spec = session_spec(&f);
        // The compiled C++ sizes (golden/state_golden.json, "original whole model").
        let z = session_sizes(&g, &spec).unwrap();
        assert_eq!((z.gdn, z.ple, z.tail, z.dead, z.block_pos), (117_669_888, 368_640, 1536, 512, 4));
        assert_eq!(z, state_sizes(&g).unwrap());
        checkpoint_targets(&spec, &g, 100).expect("a session with every running-state buffer takes checkpoints");
        assert!(checkpoint_targets(&spec, &g, 5000).is_err(), "more tokens than cells");
    }

    #[test]
    fn streamed_layers_expose_a_host_copy_and_a_complete_map_only_when_carved() {
        let f = facts(true);
        let d = qsa_desc(&f.qsa[0], f.max_cells);
        assert_eq!(d.kv_mode, 1);
        assert!(d.host.present() && d.host.k_q && d.host.v_q && d.host.k_scale && d.host.v_scale);
        assert!(!d.map.complete, "a map missing its arrays is not usable");
        let resident = qsa_desc(&facts(false).qsa[0], 4096);
        assert!(!resident.host.present());
        assert_eq!(resident.pools(false), [true, true, true, true, true]);
    }

    #[test]
    fn a_carved_stage_session_indexes_states_by_global_ordinal() {
        let mut f = facts(false);
        f.layer_lo = 4;
        f.qsa_ord0 = 1;
        f.qsa_alloc = 1;
        f.gdn_alloc = 3;
        f.qsa.truncate(1);
        f.gdn_state_bytes = 117_669_888 / 12;
        let spec = session_spec(&f);
        assert_eq!(spec.qsa.len(), 2, "one placeholder below the first owned ordinal");
        assert!(spec.owned(0).is_some() && spec.owned(1).is_none());
        let g = model_geometry(&f);
        assert_eq!(session_sizes(&g, &spec).unwrap().gdn, 117_669_888 / 36 * 3);
    }
}
