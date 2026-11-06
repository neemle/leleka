//! Moved out of the parent module by STRA-338: fn kv_region, fn mk_view, fn equal, fn q4_per_head, impl Fixture.

#[allow(unused_imports)]
use super::*;


pub(in super::super) fn kv_region(layer: KvLayer, pool: KvPool, resident: bool) -> StateRegion {
    StateRegion::Kv {
        layer,
        pool,
        resident,
    }
}

pub(super) fn mk_view<'a>(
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

pub(super) fn equal(a: &ConversationKv, b: &ConversationKv) -> bool {
    a.k == b.k
        && a.v == b.v
        && a.k_scale == b.k_scale
        && a.v_scale == b.v_scale
        && a.pooled == b.pooled
}

pub(super) fn q4_per_head(g: &ModelGeometry) -> usize {
    (g.head_dim as usize / 32) * 18
}

impl Fixture {
    pub(in super::super) fn new(mem: &mut HostMemory, layer: KvLayer, fmt: i32, mode: i32) -> Self {
        Self::with_geometry(mem, layer, fmt, mode, ModelGeometry::default(), 24)
    }

    /// `n_pages` four-cell pages of the layer's K/V (`max_cells = 4 * n_pages`).
    pub(in super::super) fn with_geometry(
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

    pub(in super::super) fn source(&self, i: usize) -> StateRegion {
        kv_region(self.layer, KvPool::ALL[i], false)
    }

    pub(in super::super) fn fill(&self, mem: &mut HostMemory, salt: u8) {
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

    pub(in super::super) fn fill_after(&self, mem: &mut HostMemory, salt: u8, first_dirty: i64) {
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
