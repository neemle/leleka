//! Buffers, uploaded matrices and activations that live on the device.

#[allow(unused_imports)]
use super::*;

/// A device-resident array of 32-bit values (floats or words).
pub struct Buf {
    pub(super) buffer: wgpu::Buffer,
    pub(super) len: usize,
}

impl Buf {
    /// Number of 32-bit elements.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Weights as the shaders read them.
pub struct GpuMatrix {
    pub(super) kind: WeightKind,
    pub(super) rows: usize,
    pub(super) blocks: usize,
    pub(super) quants: wgpu::Buffer,
    pub(super) scales: wgpu::Buffer,
}

impl GpuMatrix {
    pub fn kind(&self) -> WeightKind {
        self.kind
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns (the shared dimension), `32 * blocks`.
    pub fn cols(&self) -> usize {
        self.blocks * BLOCK
    }
}

/// Quantized activations as the shaders read them (`[m][blocks]`): int8 words and f32 block scales.
pub struct GpuActivations {
    pub(super) m: usize,
    pub(super) blocks: usize,
    pub(super) quants: wgpu::Buffer,
    pub(super) scales: wgpu::Buffer,
}

impl GpuActivations {
    pub fn rows(&self) -> usize {
        self.m
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }
}
