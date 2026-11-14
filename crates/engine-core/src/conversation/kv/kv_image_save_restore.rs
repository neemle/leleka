//! Capture, validation and restore of one layer's K/V image against device memory. Capture keeps the unchanged prefix
//! of buffers retained from an earlier restore and copies only the rest; restore refills streamed residency.
//! Also the `Verifier` that compares device bytes with the image for the read-back check.

use super::{
    ConvError, ConvResult, ConversationKv, IDX_BLOCK, KvLayer, KvPool, KvTarget, Layout, ModelGeometry, PAGE_SIZE,
    QsaDesc, RingBlocks, StateMemory, StateRegion, Verifier, fail, layout, region, transfer_err, valid,
};

/// Record the geometry of the layout in the image.
fn set_geometry(image: &mut ConversationKv, l: &Layout, g: &ModelGeometry) {
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
}

/// Bytes at the start of buffer `i` (of size `size`) that stay as they are. Recopy the partial page and the indexer's
/// moving spare row. Completed pages/rows strictly before the first rewritten token remain identical.
fn reusable_prefix(
    i: usize,
    size: usize,
    (l, g): (&Layout, &ModelGeometry),
    (index, unchanged_tokens): (bool, i64),
) -> usize {
    if i == 4 {
        return if index { (unchanged_tokens / IDX_BLOCK) as usize * g.idx_key_dim as usize * 4 } else { 0 };
    }
    if l.cells == 0 {
        return 0;
    }
    let whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    (size / l.cells as usize) * whole_cells as usize
}

/// Copy `size - keep` bytes from the device region into the buffer, after `keep` bytes that are kept.
fn capture_buffer(
    buffer: &mut crate::conversation::buffer::ConversationBuffer,
    (keep, size): (usize, usize),
    present: bool,
    (layer, pool): (KvLayer, KvPool),
    mem: &mut (impl StateMemory + ?Sized),
) -> ConvResult<()> {
    let mut error = None;
    let ok = buffer.visit_mut(keep, size - keep, |chunk, at| {
        if chunk.is_empty() {
            return true;
        }
        if !present {
            error = Some(ConvError("conversation snapshot: missing state buffer".into()));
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
    if ok { Ok(()) } else { Err(error.unwrap_or_else(|| ConvError("conversation snapshot: capture failed".into()))) }
}

/// Capture every buffer of the layer; returns the bytes of the retained prefixes that were kept.
fn capture_layer(
    image: &mut ConversationKv,
    layer: KvLayer,
    (st, g, l): (&QsaDesc, &ModelGeometry, &Layout),
    (index, unchanged_tokens): (bool, i64),
    mem: &mut (impl StateMemory + ?Sized),
) -> ConvResult<usize> {
    let present = st.pools(false);
    let sizes = l.sizes();
    let mut reused = 0usize;
    for (i, (buffer, pool)) in image.buffers_mut().into_iter().zip(KvPool::ALL).enumerate() {
        let keep = reusable_prefix(i, sizes[i], (l, g), (index, unchanged_tokens));
        if keep > buffer.size() {
            return fail("missing reusable prefix");
        }
        buffer.resize(sizes[i], 0).map_err(|_| ConvError("conversation snapshot: allocation failed".into()))?;
        capture_buffer(buffer, (keep, sizes[i]), present[i], (layer, pool), mem)?;
        reused += keep;
    }
    Ok(reused)
}

/// Capture layer `layer` into `image`. A nonzero `unchanged_tokens` is valid
/// only for storage retained from an image actually restored into this
/// session, bounded by every subsequent rewrite: equal token IDs alone do not
/// establish that its K/V bytes are unchanged.
pub fn kv_save<M: StateMemory + ?Sized>(
    image: &mut ConversationKv,
    target: KvTarget<'_>,
    unchanged_tokens: i64,
    mem: &mut M,
    reused_bytes: Option<&mut usize>,
) -> ConvResult<()> {
    let KvTarget { layer, st, g, upto, has_index_rows: index } = target;
    let l = layout(st, g, upto, index)?;
    valid(st, &l, upto)?;
    if unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells {
        return fail("invalid unchanged prefix");
    }
    set_geometry(image, &l, g);
    let reused = capture_layer(image, layer, (st, g, &l), (index, unchanged_tokens), mem)?;
    if let Some(total) = reused_bytes {
        *total += reused;
    }
    Ok(())
}

/// The image was captured with the geometry of the layout.
fn geometry_matches(image: &ConversationKv, l: &Layout, g: &ModelGeometry) -> bool {
    image.format == l.format
        && image.cells == l.cells
        && image.heads == g.n_head_kv
        && image.head_dim == g.head_dim
        && image.page_size == l.page_size
        && image.pooled_rows == l.pooled_rows
        && image.idx_dim == g.idx_key_dim
}

/// Structural validation of an image against a target: no device calls.
pub fn kv_validate(image: &ConversationKv, st: &QsaDesc, g: &ModelGeometry, upto: i64, index: bool) -> ConvResult<()> {
    let l = layout(st, g, upto, index)?;
    valid(st, &l, upto)?;
    if !geometry_matches(image, &l, g) {
        return fail("incompatible K/V geometry");
    }
    let sizes = l.sizes();
    if image.buffers().into_iter().zip(sizes).any(|(buffer, size)| buffer.size() != size) {
        return fail("invalid K/V payload size");
    }
    if sizes.into_iter().zip(st.pools(false)).any(|(size, present)| size != 0 && !present) {
        return fail("missing target state buffer");
    }
    Ok(())
}

/// Write the whole buffer into the device region of `pool`.
fn restore_buffer(
    buffer: &crate::conversation::buffer::ConversationBuffer,
    (layer, pool): (KvLayer, KvPool),
    mem: &mut (impl StateMemory + ?Sized),
) -> ConvResult<()> {
    let mut error = None;
    let ok = buffer.visit(0, buffer.size(), |chunk, at| match mem.write(region(layer, pool, false), at, chunk) {
        Ok(()) => true,
        Err(message) => {
            error = Some(transfer_err(message));
            false
        }
    });
    if ok { Ok(()) } else { Err(error.unwrap_or_else(|| ConvError("conversation snapshot: restore failed".into()))) }
}

/// Write the image into the layer; refills streamed residency afterwards.
/// The caller synchronises the device before and after the whole session.
pub fn kv_restore<M: StateMemory + ?Sized>(
    image: &ConversationKv,
    target: KvTarget<'_>,
    mem: &mut M,
) -> ConvResult<()> {
    let KvTarget { layer, st, g, upto, has_index_rows: index } = target;
    kv_validate(image, st, g, upto, index)?;
    for (buffer, pool) in image.buffers().into_iter().zip(KvPool::ALL) {
        restore_buffer(buffer, (layer, pool), mem)?;
    }
    let residency = |message: String| ConvError(format!("conversation snapshot residency restore: {message}"));
    // VRAM slots still contain the outgoing conversation. Resolve must refill
    // them from the restored authoritative pools before any attention reads.
    if st.kv_mode == 1 {
        mem.reset_streaming_residency(layer).map_err(residency)?;
    }
    if st.kv_mode == 2 && upto > 0 {
        let end = (upto + PAGE_SIZE - 1) / PAGE_SIZE;
        let format = st.kv_format().ok_or_else(|| ConvError("conversation snapshot: hybrid ring".into()))?;
        let blocks = RingBlocks { begin: (end - st.n_slots).max(0), end, slots: st.n_slots };
        mem.restore_ring(layer, format, blocks).map_err(residency)?;
    }
    Ok(())
}

impl<M: StateMemory + ?Sized> Verifier<'_, M> {
    /// Compare device bytes at `base + ..` with `expected`, chunked through a
    /// 64 KiB workspace; optionally fold them into the fingerprint.
    pub(super) fn compare(&mut self, loc: StateRegion, base: usize, expected: &[u8], include_hash: bool) -> bool {
        let mut offset = 0;
        while offset < expected.len() {
            let n = self.buffer.len().min(expected.len() - offset);
            if let Err(message) = self.mem.read(loc, base + offset, &mut self.buffer[..n]) {
                self.error = Some(transfer_err(message));
                return false;
            }
            if self.buffer[..n] != expected[offset..offset + n] {
                self.error = Some(ConvError("conversation snapshot: restored K/V bytes differ".into()));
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

    pub(super) fn failure(&mut self) -> ConvError {
        self.error.take().unwrap_or_else(|| ConvError("conversation snapshot: restored K/V bytes differ".into()))
    }
}
