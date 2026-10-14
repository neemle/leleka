//! Per-layer K/V snapshot sizing, capture, validation and restore, port of
//! `core/conversation_snapshot.cpp` (`conversation_kv_*`).
//!
//! Payloads are the identity-layout pages and completed indexer rows of one
//! layer. For streamed layers the source is the authoritative host pool, never
//! the replaceable VRAM slots; a restore refills the slots lazily (mode 1) or
//! rewrites the drafter ring (mode 2).

use super::cache::ConversationKv;
use super::checked::{add, product};
use super::model::{
    ConvError, ConvResult, IDX_BLOCK, KV_HYBRID, KV_ROTATED, KvLayer, KvPool, ModelGeometry,
    PAGE_SIZE, Q4_0_BLOCK_BYTES, QsaDesc, StateMemory, StateRegion, fail,
};

#[derive(Clone, Copy, Debug)]
struct Layout {
    format: i32,
    cells: i64,
    pooled_rows: i64,
    page_size: i64,
    data: usize,
    scales: usize,
    pooled: usize,
    value_data: usize,
    value_scales: usize,
}

impl Layout {
    /// Byte sizes in `ConversationKv` buffer order.
    fn sizes(&self) -> [usize; 5] {
        [
            self.data,
            self.value_data,
            self.scales,
            self.value_scales,
            self.pooled,
        ]
    }
}

fn kv_q4_bytes_per_head(head_dim: i64) -> u64 {
    (head_dim / 32) as u64 * Q4_0_BLOCK_BYTES
}

fn valid_extent(st: &QsaDesc, upto: i64) -> ConvResult<()> {
    if upto < 0 || upto > st.max_cells || upto > i64::MAX - (PAGE_SIZE - 1) {
        return fail("invalid K/V extent");
    }
    Ok(())
}

fn layout(st: &QsaDesc, g: &ModelGeometry, upto: i64, index: bool) -> ConvResult<Layout> {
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

fn valid(st: &QsaDesc, l: &Layout, upto: i64) -> ConvResult<()> {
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

fn region(layer: KvLayer, pool: KvPool, resident: bool) -> StateRegion {
    StateRegion::Kv {
        layer,
        pool,
        resident,
    }
}

fn transfer_err(message: String) -> ConvError {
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

/// Capture layer `layer` into `image`. A nonzero `unchanged_tokens` is valid
/// only for storage retained from an image actually restored into this
/// session, bounded by every subsequent rewrite: equal token IDs alone do not
/// establish that its K/V bytes are unchanged.
#[allow(clippy::too_many_arguments)]
pub fn kv_save(
    image: &mut ConversationKv,
    layer: KvLayer,
    st: &QsaDesc,
    g: &ModelGeometry,
    upto: i64,
    index: bool,
    unchanged_tokens: i64,
    mem: &mut dyn StateMemory,
    reused_bytes: Option<&mut usize>,
) -> ConvResult<()> {
    let l = layout(st, g, upto, index)?;
    valid(st, &l, upto)?;
    if unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells {
        return fail("invalid unchanged prefix");
    }
    let whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    let present = st.pools(false);
    let sizes = l.sizes();
    let mut reused = 0usize;
    for (i, (buffer, pool)) in image.buffers_mut().into_iter().zip(KvPool::ALL).enumerate() {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        let keep = if i == 4 {
            if index {
                (unchanged_tokens / IDX_BLOCK) as usize * g.idx_key_dim as usize * 4
            } else {
                0
            }
        } else if l.cells != 0 {
            (sizes[i] / l.cells as usize) * whole_cells as usize
        } else {
            0
        };
        if keep > buffer.size() {
            return fail("missing reusable prefix");
        }
        buffer
            .resize(sizes[i], 0)
            .map_err(|_| ConvError("conversation snapshot: allocation failed".into()))?;
        let mut error = None;
        let ok = buffer.visit_mut(keep, sizes[i] - keep, |chunk, at| {
            if chunk.is_empty() {
                return true;
            }
            if !present[i] {
                error = Some(ConvError(
                    "conversation snapshot: missing state buffer".into(),
                ));
                return false;
            }
            match mem.read(region(layer, pool, false), at, chunk) {
                Ok(()) => true,
                Err(message) => {
                    error = Some(transfer_err(message));
                    false
                }
            }
        });
        if !ok {
            return Err(
                error.unwrap_or_else(|| ConvError("conversation snapshot: capture failed".into()))
            );
        }
        reused += keep;
    }
    if let Some(total) = reused_bytes {
        *total += reused;
    }
    Ok(())
}

/// Structural validation of an image against a target: no device calls.
pub fn kv_validate(
    image: &ConversationKv,
    st: &QsaDesc,
    g: &ModelGeometry,
    upto: i64,
    index: bool,
) -> ConvResult<()> {
    let l = layout(st, g, upto, index)?;
    valid(st, &l, upto)?;
    if image.format != l.format
        || image.cells != l.cells
        || image.heads != g.n_head_kv
        || image.head_dim != g.head_dim
        || image.page_size != l.page_size
        || image.pooled_rows != l.pooled_rows
        || image.idx_dim != g.idx_key_dim
    {
        return fail("incompatible K/V geometry");
    }
    let sizes = l.sizes();
    for (buffer, size) in image.buffers().into_iter().zip(sizes) {
        if buffer.size() != size {
            return fail("invalid K/V payload size");
        }
    }
    let present = st.pools(false);
    for (size, present) in sizes.into_iter().zip(present) {
        if size != 0 && !present {
            return fail("missing target state buffer");
        }
    }
    Ok(())
}

/// Write the image into the layer; refills streamed residency afterwards.
/// The caller synchronises the device before and after the whole session.
pub fn kv_restore(
    image: &ConversationKv,
    layer: KvLayer,
    st: &QsaDesc,
    g: &ModelGeometry,
    upto: i64,
    index: bool,
    mem: &mut dyn StateMemory,
) -> ConvResult<()> {
    kv_validate(image, st, g, upto, index)?;
    for (buffer, pool) in image.buffers().into_iter().zip(KvPool::ALL) {
        let mut error = None;
        let ok = buffer.visit(0, buffer.size(), |chunk, at| {
            match mem.write(region(layer, pool, false), at, chunk) {
                Ok(()) => true,
                Err(message) => {
                    error = Some(transfer_err(message));
                    false
                }
            }
        });
        if !ok {
            return Err(
                error.unwrap_or_else(|| ConvError("conversation snapshot: restore failed".into()))
            );
        }
    }
    let residency = |message: String| {
        ConvError(format!(
            "conversation snapshot residency restore: {message}"
        ))
    };
    // VRAM slots still contain the outgoing conversation. Resolve must refill
    // them from the restored authoritative pools before any attention reads.
    if st.kv_mode == 1 {
        mem.reset_streaming_residency(layer).map_err(residency)?;
    }
    if st.kv_mode == 2 && upto > 0 {
        let end = (upto + PAGE_SIZE - 1) / PAGE_SIZE;
        let format = st
            .kv_format()
            .ok_or_else(|| ConvError("conversation snapshot: hybrid ring".into()))?;
        mem.restore_ring(layer, format, (end - st.n_slots).max(0), end, st.n_slots)
            .map_err(residency)?;
    }
    Ok(())
}

struct Verifier<'a> {
    mem: &'a mut dyn StateMemory,
    buffer: Vec<u8>,
    hash: u64,
    error: Option<ConvError>,
}

impl Verifier<'_> {
    /// Compare device bytes at `base + ..` with `expected`, chunked through a
    /// 64 KiB workspace; optionally fold them into the fingerprint.
    fn compare(
        &mut self,
        loc: StateRegion,
        base: usize,
        expected: &[u8],
        include_hash: bool,
    ) -> bool {
        let mut offset = 0;
        while offset < expected.len() {
            let n = self.buffer.len().min(expected.len() - offset);
            if let Err(message) = self.mem.read(loc, base + offset, &mut self.buffer[..n]) {
                self.error = Some(transfer_err(message));
                return false;
            }
            if self.buffer[..n] != expected[offset..offset + n] {
                self.error = Some(ConvError(
                    "conversation snapshot: restored K/V bytes differ".into(),
                ));
                return false;
            }
            if include_hash {
                for &b in &self.buffer[..n] {
                    self.hash ^= u64::from(b);
                    self.hash = self.hash.wrapping_mul(1099511628211);
                }
            }
            offset += n;
        }
        true
    }

    fn failure(&mut self) -> ConvError {
        self.error
            .take()
            .unwrap_or_else(|| ConvError("conversation snapshot: restored K/V bytes differ".into()))
    }
}

/// Diagnostic read-back after a synchronised restore: compares the
/// authoritative bytes (and the resident draft-ring pages), fingerprinting the
/// authoritative payload only (FNV-1a 64). Never changes model state.
pub fn kv_verify(
    image: &ConversationKv,
    layer: KvLayer,
    st: &QsaDesc,
    g: &ModelGeometry,
    upto: i64,
    index: bool,
    mem: &mut dyn StateMemory,
) -> ConvResult<u64> {
    kv_validate(image, st, g, upto, index)?;
    let mut v = Verifier {
        mem,
        buffer: vec![0; 65536],
        hash: 1469598103934665603,
        error: None,
    };
    for (saved, pool) in image.buffers().into_iter().zip(KvPool::ALL) {
        if !saved.visit(0, saved.size(), |chunk, at| {
            v.compare(region(layer, pool, false), at, chunk, true)
        }) {
            return Err(v.failure());
        }
    }
    if st.kv_mode == 2 && image.cells > 0 {
        let end = image.cells / image.page_size;
        let begin = (end - st.n_slots).max(0);
        for (saved, pool) in image.buffers().into_iter().take(4).zip(KvPool::ALL) {
            if saved.is_empty() {
                continue;
            }
            let page_bytes = saved.size() / end as usize;
            for page in begin..end {
                let first = page as usize * page_bytes;
                let ring = (page % st.n_slots) as usize * page_bytes;
                let ok = saved.visit(first, page_bytes, |chunk, at| {
                    v.compare(region(layer, pool, true), ring + at - first, chunk, false)
                });
                if !ok {
                    return Err(v.failure());
                }
            }
        }
    }
    Ok(v.hash)
}
