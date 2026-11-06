//! Moved out of the parent module by STRA-338: impl Layout, fn kv_q4_bytes_per_head, fn valid_extent, fn layout, fn valid, fn region ....

#[allow(unused_imports)]
use super::*;


impl Layout {
    /// Byte sizes in `ConversationKv` buffer order.
    pub(super) fn sizes(&self) -> [usize; 5] {
        [
            self.data,
            self.value_data,
            self.scales,
            self.value_scales,
            self.pooled,
        ]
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

pub(super) fn layout(st: &QsaDesc, g: &ModelGeometry, upto: i64, index: bool) -> ConvResult<Layout> {
    valid_extent(st, upto)?;
    if st.kv_hybrid && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8) {
        return fail("hybrid K8V4 requires an identity layout and distinct format flags");
    }
    let int8_keys = st.kv_int8 || st.kv_hybrid;
    if g.n_head_kv <= 0
        || g.head_dim <= 0
        || g.head_dim > i64::from(i32::MAX)
        || g.idx_key_dim <= 0
        || (st.kv_q4 && g.head_dim % 32 != 0)
        || (int8_keys && !st.kv_q4 && g.head_dim % 64 != 0)
    {
        return fail("invalid K/V geometry");
    }
    let cells = ((upto + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
    let per = if st.kv_q4 {
        kv_q4_bytes_per_head(g.head_dim)
    } else {
        g.head_dim as u64 * if int8_keys { 1 } else { 2 }
    };
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    let pooled = if index && upto > 0 {
        upto / IDX_BLOCK + 1
    } else {
        0
    };
    // Format 3 identifies snapshot K8V4 only; rotated INT8 K/V is another
    // format too (+16): its bytes mean nothing to a state that does not rotate.
    let rotated = if st.kv_rot && !st.kv_q4 && !st.kv_hybrid {
        KV_ROTATED
    } else {
        0
    };
    let base = if st.kv_hybrid {
        KV_HYBRID
    } else {
        st.kv_format().expect("non-hybrid has a format")
    };
    let overflow = || ConvError("conversation snapshot: K/V byte count overflow".into());
    let scale_unit = if int8_keys && !st.kv_q4 {
        (g.head_dim / 64) as u64 * 2
    } else {
        0
    };
    let data = product(&[cells as u64, g.n_head_kv as u64, per]).ok_or_else(overflow)?;
    let scales = product(&[cells as u64, g.n_head_kv as u64, scale_unit]).ok_or_else(overflow)?;
    let pooled_bytes = product(&[pooled as u64, g.idx_key_dim as u64, 4]).ok_or_else(overflow)?;
    let mut l = Layout {
        format: base + rotated,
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
        l.value_data = product(&[
            cells as u64,
            g.n_head_kv as u64,
            kv_q4_bytes_per_head(g.head_dim),
        ])
        .ok_or_else(|| ConvError("conversation snapshot: hybrid V byte count overflow".into()))?;
        l.value_scales = 0;
    }
    Ok(l)
}

pub(super) fn valid(st: &QsaDesc, l: &Layout, upto: i64) -> ConvResult<()> {
    if upto < 0
        || upto > st.max_cells
        || st.n_pages < 0
        || l.cells / l.page_size > st.n_pages
        || !(0..=2).contains(&st.kv_mode)
        || st.n_slots <= 0
        || (st.kv_mode == 0 && st.n_slots < st.n_pages)
        || l.pooled_rows > st.idx_pooled_rows
        || (st.kv_mode != 0 && !st.host.present())
    {
        return fail("invalid K/V extent or missing authoritative host pool");
    }
    if st.kv_mode == 1 {
        let m = &st.map;
        if m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !st.page_table || !m.complete {
            return fail("invalid streaming map");
        }
    }
    if st.kv_mode == 2 {
        let complete = if st.without_key {
            st.v_q && st.v_scale
        } else if st.kv_q4 {
            st.k_q4 && st.v_q4
        } else if st.kv_int8 {
            st.k_q && st.v_q && st.k_scale && st.v_scale
        } else {
            st.k_pool && st.v_pool
        };
        if !st.page_table || !complete {
            return fail("invalid draft ring");
        }
    }
    Ok(())
}

pub(super) fn region(layer: KvLayer, pool: KvPool, resident: bool) -> StateRegion {
    StateRegion::Kv {
        layer,
        pool,
        resident,
    }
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
