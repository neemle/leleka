//! Allocation of the K/V pools of a snapshot-test layer (fp16, INT8, Q4_0 and hybrid formats, device slots and host
//! pools) in host memory, and the region and view helpers the other snapshot tests share.

use super::{
    ConversationCheckpoint, ConversationImageKey, ConversationKv, ConversationView, Fixture, FixtureGeometry, HYBRID,
    HostMemory, KV_INT8, KV_Q4, KV_VALUE_INT8, KvLayer, KvPool, ModelGeometry, QsaDesc, StateRegion, StreamMap,
};

pub(in super::super) fn kv_region(layer: KvLayer, pool: KvPool, resident: bool) -> StateRegion {
    StateRegion::Kv { layer, pool, resident }
}

pub(super) fn mk_view<'a>(
    ids: &'a [i32],
    images: &'a [ConversationImageKey],
    checkpoints: &'a [ConversationCheckpoint],
) -> ConversationView<'a> {
    ConversationView { ids, images, checkpoints, cvec: true }
}

pub(super) fn equal(a: &ConversationKv, b: &ConversationKv) -> bool {
    a.k == b.k && a.v == b.v && a.k_scale == b.k_scale && a.v_scale == b.v_scale && a.pooled == b.pooled
}

pub(super) fn q4_per_head(g: &ModelGeometry) -> usize {
    (g.head_dim as usize / 32) * 18
}

/// The pool allocator of one fixture layer: pools are registered in the host memory, a zero size allocates nothing.
struct Alloc<'a> {
    mem: &'a mut HostMemory,
    layer: KvLayer,
    host: bool,
}

impl Alloc<'_> {
    fn put(&mut self, pool: KvPool, resident: bool, n: usize) -> bool {
        if n != 0 {
            self.mem.put(kv_region(self.layer, pool, resident), vec![0; n]);
        }
        n != 0
    }
}

/// Row counts and byte widths the pools of one fixture layer are sized from.
struct Dims {
    rows: usize,
    per: usize,
    slot_rows: usize,
    head_scale: usize,
    q4: usize,
    pooled: usize,
}

fn fixture_desc(fmt: i32, mode: i32, n_pages: i64) -> QsaDesc {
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
    st
}

fn fixture_dims(g: &ModelGeometry, st: &QsaDesc, fmt: i32) -> Dims {
    let per = if fmt == KV_Q4 {
        q4_per_head(g)
    } else {
        g.head_dim as usize * if st.kv_int8 || st.kv_hybrid { 1 } else { 2 }
    };
    Dims {
        rows: st.max_cells as usize * g.n_head_kv as usize,
        per,
        slot_rows: st.n_slots as usize * 4 * g.n_head_kv as usize,
        head_scale: (g.head_dim as usize / 64) * 2,
        q4: q4_per_head(g),
        pooled: st.idx_pooled_rows as usize * g.idx_key_dim as usize * 4,
    }
}

fn fixture_sizes(d: &Dims, st: &QsaDesc, fmt: i32) -> [usize; 5] {
    let scale = d.rows * d.head_scale;
    let scales = if fmt == KV_INT8 || fmt == KV_VALUE_INT8 { scale } else { 0 };
    let mut sizes = [d.rows * d.per, d.rows * d.per, scales, scales, d.pooled];
    if st.without_key {
        sizes[0] = 0;
        sizes[2] = 0;
    }
    sizes
}

fn alloc_hybrid(a: &mut Alloc<'_>, st: &mut QsaDesc, d: &Dims, sizes: &mut [usize; 5]) {
    *sizes = [d.rows * d.per, d.rows * d.q4, d.rows * d.head_scale, 0, d.pooled];
    st.k_q = a.put(KvPool::K, false, sizes[0]);
    st.v_q4 = a.put(KvPool::V, false, sizes[1]);
    st.k_scale = a.put(KvPool::KScale, false, sizes[2]);
}

fn alloc_q4(a: &mut Alloc<'_>, st: &mut QsaDesc, d: &Dims, sizes: &[usize; 5]) {
    st.k_q4 = true;
    st.v_q4 = true;
    // Device slots (resident) and, when streamed, the authoritative host pools.
    a.put(KvPool::K, a.host, d.slot_rows * d.per);
    a.put(KvPool::V, a.host, d.slot_rows * d.per);
    if a.host {
        st.host.k_q4 = a.put(KvPool::K, false, sizes[0]);
        st.host.v_q4 = a.put(KvPool::V, false, sizes[1]);
    }
}

fn alloc_int8(a: &mut Alloc<'_>, st: &mut QsaDesc, d: &Dims, sizes: &[usize; 5]) {
    let slot_scale = d.slot_rows * d.head_scale;
    if !st.without_key {
        st.k_q = a.put(KvPool::K, a.host, d.slot_rows * d.per);
        st.k_scale = a.put(KvPool::KScale, a.host, slot_scale);
    }
    st.v_q = a.put(KvPool::V, a.host, d.slot_rows * d.per);
    st.v_scale = a.put(KvPool::VScale, a.host, slot_scale);
    if a.host {
        st.host.k_q = a.put(KvPool::K, false, sizes[0]);
        st.host.v_q = a.put(KvPool::V, false, sizes[1]);
        st.host.k_scale = a.put(KvPool::KScale, false, sizes[2]);
        st.host.v_scale = a.put(KvPool::VScale, false, sizes[3]);
    }
}

fn alloc_float(a: &mut Alloc<'_>, st: &mut QsaDesc, d: &Dims, sizes: &[usize; 5]) {
    st.k_pool = true;
    st.v_pool = true;
    a.put(KvPool::K, a.host, d.slot_rows * d.per);
    a.put(KvPool::V, a.host, d.slot_rows * d.per);
    if a.host {
        st.host.k_pool = a.put(KvPool::K, false, sizes[0]);
        st.host.v_pool = a.put(KvPool::V, false, sizes[1]);
    }
}

fn alloc_pools(a: &mut Alloc<'_>, st: &mut QsaDesc, d: &Dims, (fmt, sizes): (i32, &mut [usize; 5])) {
    if fmt == HYBRID {
        alloc_hybrid(a, st, d, sizes);
    } else if fmt == KV_Q4 {
        alloc_q4(a, st, d, sizes);
    } else if st.kv_int8 {
        alloc_int8(a, st, d, sizes);
    } else {
        alloc_float(a, st, d, sizes);
    }
}

impl Fixture {
    pub(in super::super) fn new(mem: &mut HostMemory, layer: KvLayer, fmt: i32, mode: i32) -> Self {
        Self::with_geometry(mem, layer, fmt, mode, FixtureGeometry { g: ModelGeometry::default(), n_pages: 24 })
    }

    /// `n_pages` four-cell pages of the layer's K/V (`max_cells = 4 * n_pages`).
    pub(in super::super) fn with_geometry(
        mem: &mut HostMemory,
        layer: KvLayer,
        fmt: i32,
        mode: i32,
        geometry: FixtureGeometry,
    ) -> Self {
        let FixtureGeometry { g, n_pages } = geometry;
        let mut st = fixture_desc(fmt, mode, n_pages);
        let d = fixture_dims(&g, &st, fmt);
        let mut sizes = fixture_sizes(&d, &st, fmt);
        let mut a = Alloc { mem, layer, host: mode != 0 };
        alloc_pools(&mut a, &mut st, &d, (fmt, &mut sizes));
        st.idx_pooled = a.put(KvPool::Pooled, false, sizes[4]);
        st.page_table = true;
        if mode == 1 {
            st.map = StreamMap { n_blocks: st.n_pages, n_slots: st.n_slots, complete: true };
            mem.page_tables.insert(layer, vec![5; st.n_pages as usize]);
        } else if mode == 2 {
            mem.ring_pages.insert(layer, st.n_pages as usize);
        }
        Self { g, st, layer, sizes }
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
                *byte = salt.wrapping_add((i * 31) as u8).wrapping_add((j * 7) as u8).wrapping_add((j / 257) as u8);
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
