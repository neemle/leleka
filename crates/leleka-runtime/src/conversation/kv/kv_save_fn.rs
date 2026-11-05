//! Moved out of the parent module by STRA-338: fn kv_save, fn kv_validate, fn kv_restore, impl Verifier.

#[allow(unused_imports)]
use super::*;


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

impl Verifier<'_> {
    /// Compare device bytes at `base + ..` with `expected`, chunked through a
    /// 64 KiB workspace; optionally fold them into the fingerprint.
    pub(super) fn compare(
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

    pub(super) fn failure(&mut self) -> ConvError {
        self.error
            .take()
            .unwrap_or_else(|| ConvError("conversation snapshot: restored K/V bytes differ".into()))
    }
}
