//! Moved out of the parent module by STRA-338: impl Pools.

#[allow(unused_imports)]
use super::*;


impl Pools {
    pub(super) fn new(g: &ModelGeometry, format: i32) -> Self {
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

    pub(super) fn register(&self, mem: &mut HostMemory, layer: KvLayer, main_index: Option<usize>) {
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

    pub(super) fn image(&self, g: &ModelGeometry, index: bool) -> ConversationKv {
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
