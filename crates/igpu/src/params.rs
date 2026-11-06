//! Uniform parameter blocks of the kernels, the attention shape and the MoE plan.

#[allow(unused_imports)]
use super::*;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Dims {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) nb: u32,
    pub(super) flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct NormParams {
    pub(super) m: u32,
    pub(super) e: u32,
    pub(super) nb: u32,
    pub(super) eps: f32,
}

/// What attention needs to know about its operands (see [`Recorder::attention`]).
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    /// Tokens in this batch, at positions `pos0..pos0 + m`.
    pub m: usize,
    pub pos0: usize,
    /// Sliding-window length, or 0 for full attention.
    pub window: usize,
    /// KV width (`kv heads * 64`) and query width (`heads * 64`).
    pub kv_width: usize,
    pub q_width: usize,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct AttentionParams {
    pub(super) m: u32,
    pub(super) pos0: u32,
    pub(super) window: u32,
    pub(super) kw: u32,
    pub(super) qw: u32,
    pub(super) scale: f32,
    pub(super) pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Quad {
    pub(super) a: u32,
    pub(super) b: u32,
    pub(super) c: u32,
    pub(super) d: u32,
}

/// Experts the router chooses among, and how many it picks per token (gpt-oss-20b).
pub const ROUTER_EXPERTS: usize = 32;
pub const ROUTER_USED: usize = 4;

/// The activation's two constants (`alpha`, `limit`).
#[derive(Clone, Copy, Debug)]
pub struct SwigluParams {
    pub alpha: f32,
    pub limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SwigluUniform {
    pub(super) rows: u32,
    pub(super) n: u32,
    pub(super) nb: u32,
    pub(super) alpha: f32,
    pub(super) limit: f32,
    pub(super) pad: [u32; 3],
}

/// Which tokens go to which expert for one layer, laid out for the grouped products: entries (a token's
/// choice of an expert) sorted by expert, tokens ascending within an expert, cut into tiles of at most one
/// workgroup's rows.
pub struct MoePlan {
    pub(super) tiles: Buf,
    pub(super) rowmap: Buf,
    pub(super) entry_of: Buf,
    pub(super) tile_count: usize,
    pub(super) entries: usize,
    pub(super) experts: usize,
    pub(super) tokens: usize,
    pub(super) used: usize,
}

impl MoePlan {
    /// Number of (token, expert) entries.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// Row counts per expert, for tests and diagnostics.
    pub fn tiles(&self) -> usize {
        self.tile_count
    }
}

impl Quad {
    /// A block holding `a` and `b`, the rest zero.
    pub(super) fn pair(a: u32, b: u32) -> Self {
        Self { a, b, c: 0, d: 0 }
    }
}
