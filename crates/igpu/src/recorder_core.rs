//! The command recorder with its dispatch helper and the dense matrix products.

use super::{
    Buf, DeviceExt, Dims, Gpu, GpuActivations, GpuError, GpuMatrix, Operands, ProductOutput, WeightKind, entry,
};

/// Kernel launches recorded for one submission. Nothing runs until [`Recorder::submit`].
pub struct Recorder<'g> {
    pub(super) gpu: &'g Gpu,
    pub(super) encoder: wgpu::CommandEncoder,
}

/// The uniform block of a product of `m` rows by `n` columns over `nb` blocks.
pub(super) fn product_dims(m: usize, n: usize, nb: usize, flags: u32) -> Dims {
    Dims {
        m: m as u32,
        n: n as u32,
        nb: nb as u32,
        flags,
    }
}

/// The workgroups of a product: `n` columns by `m` rows in tiles of `tile` outputs per thread (8 x 8 threads).
pub(super) fn tile_groups(n: usize, m: usize, tile: (u32, u32)) -> (u32, u32, u32) {
    (
        n.div_ceil(8 * tile.1 as usize) as u32,
        m.div_ceil(8 * tile.0 as usize) as u32,
        1,
    )
}

/// The bindings every GEMM kernel shares: dims, weight quants and scales, activation quants and scales, output
/// and bias.
pub(super) fn gemm_entries<'a>(
    dims_buf: &'a wgpu::Buffer,
    (w, a, out): (&'a GpuMatrix, &'a GpuActivations, &'a Buf),
    bias_buffer: &'a wgpu::Buffer,
) -> [wgpu::BindGroupEntry<'a>; 7] {
    [
        entry(0, dims_buf),
        entry(1, &w.quants),
        entry(2, &w.scales),
        entry(3, &a.quants),
        entry(4, &a.scales),
        entry(5, &out.buffer),
        entry(6, bias_buffer),
    ]
}

/// The shapes of a product of the first `m` rows of `a` with `w` into `out` (with an optional bias).
fn check_matmul(w: &GpuMatrix, a: &GpuActivations, m: usize, out: &Buf, bias: Option<&Buf>) -> Result<(), GpuError> {
    if w.blocks != a.blocks || m > a.m {
        return Err(GpuError::Shape(format!(
            "weights have {} blocks per row, activations {}; {m} of {} rows",
            w.blocks, a.blocks, a.m
        )));
    }
    let n = w.rows;
    if m == 0 || out.len < m * n || bias.is_some_and(|b| b.len < n) {
        return Err(GpuError::Shape(format!(
            "output of {} floats or bias too small for {m} x {n}",
            out.len
        )));
    }
    Ok(())
}

impl Recorder<'_> {
    pub(super) fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        entries: &[wgpu::BindGroupEntry<'_>],
        groups: (u32, u32, u32),
    ) {
        let bind = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries,
        });
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }

    pub(super) fn uniform<T: bytemuck::Pod>(&self, value: &T) -> wgpu::Buffer {
        self.gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(value),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    /// `out[m][n] = a x w^T`, plus `bias[n]` when given, plus the previous contents of `out` when
    /// `accumulate` is set (the residual add of a projection).
    pub fn matmul(&mut self, ops: Operands, out: ProductOutput, accumulate: bool) -> Result<(), GpuError> {
        self.matmul_rows(ops, ops.a.m, out, accumulate)
    }

    /// As [`Recorder::matmul`] for the first `m` rows of `a` (scratch activations are sized for the largest
    /// batch).
    pub fn matmul_rows(
        &mut self,
        ops: Operands,
        m: usize,
        io: ProductOutput,
        accumulate: bool,
    ) -> Result<(), GpuError> {
        let Operands { w, a } = ops;
        let ProductOutput { out, bias } = io;
        check_matmul(w, a, m, out, bias)?;
        let n = w.rows;
        let flags = u32::from(bias.is_some()) | (u32::from(accumulate) << 1);
        let dims_buf = self.uniform(&product_dims(m, n, w.blocks, flags));
        let pipeline = match w.kind {
            WeightKind::Q8_0 => &self.gpu.gemm_q8,
            WeightKind::Mxfp4 => &self.gpu.gemm_mxfp4,
        };
        let bias_buffer = bias.map_or(&self.gpu.no_bias, |b| &b.buffer);
        let groups = tile_groups(n, m, self.gpu.tile);
        self.dispatch(pipeline, &gemm_entries(&dims_buf, (w, a, out), bias_buffer), groups);
        Ok(())
    }
}
