//! Byte layout of one layer's K/V image: the snapshot format code, the extent and geometry checks, and the sizes of
//! keys, values, scales and pooled indexer rows. `kv_bytes` and `kv_capture_bytes` give the sizes a capture needs.

use super::{
    ConvError, ConvResult, ConversationKv, IDX_BLOCK, KV_HYBRID, KV_ROTATED, KvLayer, KvPool, Layout, ModelGeometry,
    PAGE_SIZE, Q4_0_BLOCK_BYTES, QsaDesc, StateRegion, add, fail, product,
};

impl Layout {
    /// Byte sizes in `ConversationKv` buffer order.
    pub(super) fn sizes(&self) -> [usize; 5] {
        [self.data, self.value_data, self.scales, self.value_scales, self.pooled]
    }
}

pub(super) fn kv_q4_bytes_per_head(head_dim: i64) -> u64 {
    (head_dim / 32) as u64 * Q4_0_BLOCK_BYTES
}

pub(super) fn valid_extent(st: &QsaDesc, upto: i64) -> ConvResult<()> {
    if upto < 0 || upto > st.max_cells || upto > i64::MAX - (PAGE_SIZE - 1) {
        return fail("invalid K/V extent");
    }
    Ok(())
}

/// The K/V geometry the capture can lay out.
fn geometry_ok(st: &QsaDesc, g: &ModelGeometry, int8_keys: bool) -> bool {
    !(g.n_head_kv <= 0
        || g.head_dim <= 0
        || g.head_dim > i64::from(i32::MAX)
        || g.idx_key_dim <= 0
        || (st.kv_q4 && g.head_dim % 32 != 0)
        || (int8_keys && !st.kv_q4 && g.head_dim % 64 != 0))
}

/// The refusals before any size is computed; whether the keys are INT8 (also in the hybrid format).
fn check_layout_inputs(st: &QsaDesc, g: &ModelGeometry, upto: i64) -> ConvResult<bool> {
    valid_extent(st, upto)?;
    if st.kv_hybrid && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8) {
        return fail("hybrid K8V4 requires an identity layout and distinct format flags");
    }
    let int8_keys = st.kv_int8 || st.kv_hybrid;
    if !geometry_ok(st, g, int8_keys) {
        return fail("invalid K/V geometry");
    }
    Ok(int8_keys)
}

/// The snapshot format code. Format 3 identifies snapshot K8V4 only; rotated INT8 K/V is another format too (+16):
/// its bytes mean nothing to a state that does not rotate.
fn format_code(st: &QsaDesc) -> i32 {
    let rotated = if st.kv_rot && !st.kv_q4 && !st.kv_hybrid { KV_ROTATED } else { 0 };
    let base = if st.kv_hybrid { KV_HYBRID } else { st.kv_format().expect("non-hybrid has a format") };
    base + rotated
}

/// Bytes of the keys (or values), their scales and the pooled indexer rows: `(data, scales, pooled)`.
fn byte_counts(
    st: &QsaDesc,
    g: &ModelGeometry,
    cells: i64,
    pooled: i64,
    int8_keys: bool,
) -> ConvResult<(usize, usize, usize)> {
    let per =
        if st.kv_q4 { kv_q4_bytes_per_head(g.head_dim) } else { g.head_dim as u64 * if int8_keys { 1 } else { 2 } };
    let overflow = || ConvError("conversation snapshot: K/V byte count overflow".into());
    let scale_unit = if int8_keys && !st.kv_q4 { (g.head_dim / 64) as u64 * 2 } else { 0 };
    let data = product(&[cells as u64, g.n_head_kv as u64, per]).ok_or_else(overflow)?;
    let scales = product(&[cells as u64, g.n_head_kv as u64, scale_unit]).ok_or_else(overflow)?;
    let pooled_bytes = product(&[pooled as u64, g.idx_key_dim as u64, 4]).ok_or_else(overflow)?;
    Ok((data, scales, pooled_bytes))
}

pub(super) fn layout(st: &QsaDesc, g: &ModelGeometry, upto: i64, index: bool) -> ConvResult<Layout> {
    let int8_keys = check_layout_inputs(st, g, upto)?;
    let cells = ((upto + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    let pooled = if index && upto > 0 { upto / IDX_BLOCK + 1 } else { 0 };
    let (data, scales, pooled_bytes) = byte_counts(st, g, cells, pooled, int8_keys)?;
    let mut l = Layout {
        format: format_code(st),
        cells,
        pooled_rows: pooled,
        page_size: PAGE_SIZE,
        data,
        scales,
        pooled: pooled_bytes,
        value_data: data,
        value_scales: scales,
    };
    if st.without_key {
        l.data = 0;
        l.scales = 0;
    }
    if st.kv_hybrid {
        l.value_data = product(&[cells as u64, g.n_head_kv as u64, kv_q4_bytes_per_head(g.head_dim)])
            .ok_or_else(|| ConvError("conversation snapshot: hybrid V byte count overflow".into()))?;
        l.value_scales = 0;
    }
    Ok(l)
}

/// The extent is inside the state and the mode is a known one.
fn extent_ok(st: &QsaDesc, l: &Layout, upto: i64) -> bool {
    !(upto < 0
        || upto > st.max_cells
        || st.n_pages < 0
        || l.cells / l.page_size > st.n_pages
        || !(0..=2).contains(&st.kv_mode))
}

/// Enough slots, enough pooled rows, and an authoritative host pool wherever the mode needs one.
fn slots_ok(st: &QsaDesc, l: &Layout) -> bool {
    !(st.n_slots <= 0
        || (st.kv_mode == 0 && st.n_slots < st.n_pages)
        || l.pooled_rows > st.idx_pooled_rows
        || (st.kv_mode != 0 && !st.host.present()))
}

fn streaming_map_ok(st: &QsaDesc) -> bool {
    let m = &st.map;
    !(m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !st.page_table || !m.complete)
}

/// Every buffer the drafter ring is made of is there.
fn ring_complete(st: &QsaDesc) -> bool {
    if st.without_key {
        st.v_q && st.v_scale
    } else if st.kv_q4 {
        st.k_q4 && st.v_q4
    } else if st.kv_int8 {
        st.k_q && st.v_q && st.k_scale && st.v_scale
    } else {
        st.k_pool && st.v_pool
    }
}

pub(super) fn valid(st: &QsaDesc, l: &Layout, upto: i64) -> ConvResult<()> {
    if !extent_ok(st, l, upto) || !slots_ok(st, l) {
        return fail("invalid K/V extent or missing authoritative host pool");
    }
    if st.kv_mode == 1 && !streaming_map_ok(st) {
        return fail("invalid streaming map");
    }
    if st.kv_mode == 2 && !(st.page_table && ring_complete(st)) {
        return fail("invalid draft ring");
    }
    Ok(())
}

pub(super) fn region(layer: KvLayer, pool: KvPool, resident: bool) -> StateRegion {
    StateRegion::Kv { layer, pool, resident }
}

pub(super) fn transfer_err(message: String) -> ConvError {
    ConvError(format!("conversation snapshot copy: {message}"))
}

/// Bytes a capture of `image`'s buffers would allocate (peak), given what they
/// already hold. Errors on geometry the capture would refuse.
pub fn kv_capture_bytes(
    image: &ConversationKv,
    st: &QsaDesc,
    g: &ModelGeometry,
    upto: i64,
    index: bool,
) -> ConvResult<usize> {
    let l = layout(st, g, upto, index)?;
    valid(st, &l, upto)?;
    let mut bytes = 0usize;
    for (buffer, size) in image.buffers().into_iter().zip(l.sizes()) {
        let n = buffer.allocation_peak(size);
        if n == usize::MAX || !add(&mut bytes, n) {
            return fail("segmented K/V allocation overflow");
        }
    }
    Ok(bytes)
}

/// `conversation_kv_bytes`: capture size of a fresh image; 0 when the layer
/// cannot be captured (invalid geometry, overflow).
pub fn kv_bytes(st: &QsaDesc, g: &ModelGeometry, upto: i64, index: bool) -> usize {
    kv_capture_bytes(&ConversationKv::default(), st, g, upto, index).unwrap_or(0)
}
