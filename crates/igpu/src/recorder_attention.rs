//! RoPE, KV store, attention and submitting the recorded passes.

use super::{
    AttentionBufs, AttentionParams, AttentionShape, Buf, GpuError, KvStoreShape, Quad, Recorder, RopeShape, entry,
    groups_1d,
};

impl AttentionParams {
    /// The kernel's uniform block for `shape`.
    fn of(shape: &AttentionShape) -> Self {
        Self {
            m: shape.m as u32,
            pos0: shape.pos0 as u32,
            window: shape.window as u32,
            kw: shape.kv_width as u32,
            qw: shape.q_width as u32,
            scale: shape.scale,
            pad: [0; 2],
        }
    }
}

/// Whether the attention geometry is one the kernel supports: head dimension 64, 8 query heads per KV head.
fn attention_geometry_ok(shape: &AttentionShape) -> bool {
    let AttentionShape {
        m, kv_width, q_width, ..
    } = *shape;
    kv_width != 0 && kv_width.is_multiple_of(64) && q_width == kv_width / 64 * 8 * 64 && m != 0 && m <= 65535
}

/// The shapes of an attention call: the geometry and every buffer large enough.
fn check_attention(
    shape: AttentionShape,
    (queries, keys, values): (&Buf, &Buf, &Buf),
    (sinks, out): (&Buf, &Buf),
) -> Result<(), GpuError> {
    let AttentionShape {
        m,
        pos0,
        kv_width,
        q_width,
        ..
    } = shape;
    let positions = pos0 + m;
    let fits = queries.len >= m * q_width
        && out.len >= m * q_width
        && keys.len >= positions * kv_width / 2
        && values.len >= positions * kv_width / 2
        && sinks.len >= q_width / 64;
    if !attention_geometry_ok(&shape) || !fits {
        return Err(GpuError::Shape(format!("attention shape {shape:?}")));
    }
    Ok(())
}

impl Recorder<'_> {
    /// Launch a kernel whose bindings are one uniform block followed by storage buffers 1, 2, ...
    pub(super) fn run_simple<T: bytemuck::Pod>(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        params: &T,
        buffers: &[&wgpu::Buffer],
        groups: (u32, u32, u32),
    ) {
        let uniform = self.uniform(params);
        let mut entries = vec![entry(0, &uniform)];
        entries.extend(buffers.iter().enumerate().map(|(i, b)| entry(i as u32 + 1, b)));
        self.dispatch(pipeline, &entries, groups);
    }

    /// Rotate `m` tokens' `heads` heads of `hd` floats each in place with the per-token `(cos, sin)` table
    /// `rot` (`[m][hd / 2][2]`).
    pub fn rope(&mut self, x: &Buf, rot: &Buf, shape: RopeShape) -> Result<(), GpuError> {
        let RopeShape { token_count: m, head_count: heads, head_dim: hd } = shape;
        if hd == 0 || !hd.is_multiple_of(2) || x.len < m * heads * hd || rot.len < m * hd {
            return Err(GpuError::Shape(format!("rope of {m} x {heads} x {hd}")));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.rope,
            &Quad {
                a: m as u32,
                b: heads as u32,
                c: hd as u32,
                d: 0,
            },
            &[&x.buffer, &rot.buffer],
            groups_1d(m * heads * hd / 2, 256),
        );
        Ok(())
    }

    /// Store `m` rows of `kw` floats as half precision into `cache` at positions `pos0..`.
    pub fn kv_store(&mut self, src: &Buf, cache: &Buf, shape: KvStoreShape) -> Result<(), GpuError> {
        let KvStoreShape { row_count: m, kv_width: kw, first_position: pos0 } = shape;
        if kw == 0 || !kw.is_multiple_of(2) || src.len < m * kw || cache.len < (pos0 + m) * kw / 2 {
            return Err(GpuError::Shape(format!("kv store of {m} x {kw} at position {pos0}")));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.kv_store,
            &Quad {
                a: m as u32,
                b: kw as u32,
                c: pos0 as u32,
                d: 0,
            },
            &[&src.buffer, &cache.buffer],
            groups_1d(m * kw / 2, 256),
        );
        Ok(())
    }

    /// Causal sliding or full attention with sinks for `shape.m` tokens; head dimension 64, 8 query heads
    /// per KV head. `queries` and `out` are `[m][q_width]`; the caches hold `[position][kv_width]` halves
    /// (two per word) and must already contain the keys and values of positions up to `pos0 + m - 1`;
    /// `sinks` has one logit per query head.
    pub fn attention(&mut self, shape: AttentionShape, bufs: AttentionBufs) -> Result<(), GpuError> {
        let AttentionBufs { queries, keys, values, sinks, out } = bufs;
        check_attention(shape, (queries, keys, values), (sinks, out))?;
        let gpu = self.gpu;
        self.run_simple(
            &gpu.attention,
            &AttentionParams::of(&shape),
            &[
                &queries.buffer,
                &keys.buffer,
                &values.buffer,
                &sinks.buffer,
                &out.buffer,
            ],
            ((shape.kv_width / 64) as u32, shape.m as u32, 1),
        );
        Ok(())
    }

    /// Submit everything recorded and wait for it to finish.
    pub fn submit(self) -> Result<(), GpuError> {
        self.gpu.queue.submit([self.encoder.finish()]);
        self.gpu
            .device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        Ok(())
    }
}
