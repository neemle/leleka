//! KvShape of the experimental KV-cache kernels (heads, head_dim, page size) with its validity checks for Q4 / INT8 /
//! attention, the pool byte sizes, and the launch-grid planners for FWHT, Q4/Q8 step and gather, keyless and attention.

use super::{
    Context, ExperimentalError, Grid, KvShape, MAX_GRID_YZ, QsaShapes, Result, cvec, grid_x, grid_yz, invalid, keyless,
    kv_q8, q4_0,
};

impl KvShape {
    pub const fn real() -> Self {
        Self { kv_heads: 2, head_dim: 256, page_size: 4 }
    }
    pub fn as_qsa(&self) -> QsaShapes {
        let mut s = QsaShapes::real();
        s.n_head_kv = i64::from(self.kv_heads);
        s.n_head = 12 * i64::from(self.kv_heads);
        s.head_dim = i64::from(self.head_dim);
        s.page_size = i64::from(self.page_size);
        s
    }
    pub(super) fn base(&self) -> Result<()> {
        if self.kv_heads == 0 || self.page_size == 0 || self.head_dim == 0 {
            return invalid("KV shape needs positive heads, head_dim and page_size");
        }
        if u64::from(self.kv_heads) > MAX_GRID_YZ || self.page_size > 1 << 20 || self.kv_heads > 64 {
            return invalid("KV shape is beyond the closed programs' limits");
        }
        Ok(())
    }
    /// Q4_0 and the FWHT are 256-wide (`need_256`).
    pub fn check_q4(&self) -> Result<()> {
        self.base()?;
        if self.head_dim != 256 {
            return invalid("head_dim must be 256 (the Hadamard transform's size)");
        }
        Ok(())
    }
    /// INT8: whole 64-value groups (`validate`).
    pub fn check_q8(&self) -> Result<()> {
        self.base()?;
        if !self.head_dim.is_multiple_of(kv_q8::KV_Q8_GROUP as u32) {
            return invalid("head_dim must be a multiple of 64");
        }
        Ok(())
    }
    /// The attention kernels: `head_dim == 256`, `n_head == 12 * n_kv_heads` (derived here).
    pub fn check_attn(&self) -> Result<()> {
        self.check_q4()
    }
    pub fn n_head(&self) -> u32 {
        12 * self.kv_heads
    }
    /// Rows of the pool arrays for `pages` pages.
    pub fn rows(&self, pages: u64) -> u64 {
        pages * u64::from(self.kv_heads) * u64::from(self.page_size)
    }
    pub fn q4_bytes(&self, pages: u64) -> u64 {
        self.rows(pages) * q4_0::bytes_per_head(self.head_dim as usize)
    }
    pub fn q8_code_bytes(&self, pages: u64) -> u64 {
        self.rows(pages) * u64::from(self.head_dim)
    }
    pub fn q8_scale_bytes(&self, pages: u64) -> u64 {
        self.rows(pages) * u64::from(self.head_dim / kv_q8::KV_Q8_GROUP as u32) * 2
    }
    /// fp16 scratch of a gather: `[id][kv_head][head_dim]`.
    pub fn gather_scratch_bytes(&self, max_ids: u64) -> u64 {
        max_ids * u64::from(self.kv_heads) * u64::from(self.head_dim) * 2
    }
}

/// `fwht256_cuda`: `rows` rows of 256 floats, 4 rows per block.
pub fn fwht_grid(rows: u64) -> Result<Grid> {
    Ok([grid_x(rows.div_ceil(4))?, 1, 1])
}
pub fn fwht_bytes(rows: u64) -> u64 {
    rows * 256 * 4
}
pub fn q4_step_grid(shape: &KvShape) -> Result<Grid> {
    shape.check_q4()?;
    Ok([shape.kv_heads, shape.head_dim / q4_0::QK4_0 as u32, 2])
}
pub fn q4_batch_grid(tokens: u64, shape: &KvShape) -> Result<Grid> {
    shape.check_q4()?;
    Ok([grid_x(tokens)?, shape.kv_heads, shape.head_dim / q4_0::QK4_0 as u32])
}
pub fn q4_gather_grid(max_ids: u64, shape: &KvShape) -> Result<Grid> {
    shape.check_q4()?;
    let blocks = max_ids * u64::from(shape.kv_heads) * u64::from(shape.head_dim / q4_0::QK4_0 as u32);
    Ok([grid_x(blocks.div_ceil(4))?, 1, 1])
}
pub fn q8_step_grid(shape: &KvShape, with_keys: bool) -> Result<Grid> {
    shape.check_q8()?;
    Ok([shape.kv_heads, shape.head_dim / kv_q8::KV_Q8_GROUP as u32, if with_keys { 2 } else { 1 }])
}
pub fn q8_gather_grid(max_ids: u64, shape: &KvShape) -> Result<Grid> {
    shape.check_q8()?;
    let total = max_ids * u64::from(shape.kv_heads) * u64::from(shape.head_dim / 4);
    Ok([grid_x(total.div_ceil(256))?, 1, 1])
}
/// `ceil(n_u4 / 128)` blocks of a grid-stride copy, capped at 4096.
pub fn copy_u4_grid(n_u4: u64) -> Result<Grid> {
    Ok([grid_x(n_u4.div_ceil(128).min(4096))?, 1, 1])
}

/// `kv_stream_resolve`'s host guards (the slot sweep needs at least one resolve block of slots, a block's
/// scale run must be 16-byte aligned, one call's distinct blocks must fit).
pub fn check_stream_resolve(shape: &KvShape, n_slots: u64, n_q: u64, cap: u64) -> Result<()> {
    shape.check_q8()?;
    if n_q == 0 || n_q > MAX_GRID_YZ || cap == 0 || cap > i32::MAX as u64 {
        return invalid("streaming resolve needs 1..=65535 queries and a positive cap");
    }
    if n_slots > i32::MAX as u64 {
        return invalid("streaming resolve has too many slots");
    }
    leleka_experimental_ref::kv_stream::check_resolve(&shape.as_qsa(), n_slots as i64, n_q as i64, cap as i64)
        .map_err(|e| ExperimentalError::Invalid(stream_error_text(e)))
}
pub(super) fn stream_error_text(e: leleka_experimental_ref::kv_stream::StreamError) -> &'static str {
    use leleka_experimental_ref::kv_stream::StreamError as E;
    match e {
        E::TooFewSlots => {
            "kv_stream: fewer slots than the resolve block (1024): the clock sweep would take a slot twice"
        }
        E::CallTooLarge => "kv_stream: slots cannot hold the distinct blocks of one call",
        E::ScaleRunAlignment => "kv_stream: a block's scale run must be a multiple of 16 bytes",
        E::BadMissOrder => "kv_stream: bad miss order",
        E::BlockOutOfRange => "kv_stream: block out of range",
        E::NotStreamable => "kv_stream: the format cannot stream",
    }
}

/// `keyless_route_query`: one block per (token, head).
pub fn keyless_grid(tokens: u64, heads: u64) -> Result<Grid> {
    keyless::check_route_geometry(tokens as i64, heads as i64, keyless::DIM as i64)
        .map_err(|_| ExperimentalError::Invalid("keyless routing geometry is invalid"))?;
    Ok([grid_x(tokens * heads)?, 1, 1])
}
pub const fn keyless_matrices_bytes(heads: u64) -> u64 {
    heads * 256 * 256 * 4
}

/// `cvec_apply`: one block per (hyper-connection stream, token).
pub fn cvec_grid(hc: u64, tokens: u64, n_embd: u64) -> Result<Grid> {
    if n_embd == 0 || n_embd > (cvec::THREADS * cvec::MAXK) as u64 {
        return invalid("control vector: unsupported n_embd");
    }
    Ok([grid_yz(hc)?, grid_yz(tokens)?, 1])
}

/// `qsa_decode_attn_batch`'s chunk launch: `(n_chunks, n_kv_heads, n_q)`.
pub fn attn_chunk_grid(cap: u64, shape: &KvShape, n_q: u64) -> Result<Grid> {
    shape.check_attn()?;
    if cap == 0 || cap > i32::MAX as u64 || n_q == 0 || n_q > MAX_GRID_YZ {
        return invalid("attention needs a positive cap and 1..=65535 queries");
    }
    Ok([grid_x(cap.div_ceil(leleka_experimental_ref::attn::CHUNK as u64))?, shape.kv_heads, n_q as u32])
}
pub fn attn_merge_grid(shape: &KvShape, n_q: u64) -> Result<Grid> {
    shape.check_attn()?;
    Ok([shape.n_head(), grid_yz(n_q)?, 1])
}
/// `qsa_decode_attn_scratch_floats(cap)`: the per-query stride of the three partial buffers.
pub fn attn_scratch_floats(cap: u64, shape: &KvShape) -> u64 {
    leleka_experimental_ref::attn::scratch_floats(cap as i64, &shape.as_qsa())
}

impl Context<'_> {
    /// Unload every cached experimental module, taking each slot before the single attempt. A poisoned context
    /// only retains the driver.
    pub(crate) fn unload_experimental(&self) -> crate::Result<()> {
        let mut result = Ok(());
        for slot in &self.experimental {
            let Some(program) = slot.take() else { continue };
            if self.poisoned.get() {
                std::mem::forget(std::rc::Rc::clone(&self.driver.api));
                continue;
            }
            let guard = match self.enter() {
                Ok(guard) => guard,
                Err(error) => {
                    self.poisoned.set(true);
                    result = crate::combine(result, Err(error));
                    continue;
                }
            };
            let unload = self.driver.api.unload(program.module);
            if unload.is_err() {
                self.poisoned.set(true);
                std::mem::forget(std::rc::Rc::clone(&self.driver.api));
            }
            result = crate::combine(result, crate::combine(unload, guard.finish()));
        }
        result
    }
}
