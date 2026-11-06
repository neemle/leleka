//! Normalization with quantization, SwiGLU, quantize and the expert router passes.

#[allow(unused_imports)]
use super::*;

/// The shapes of an RMSNorm-and-quantize pass over `rows` rows of `e` floats.
fn check_norm(
    (x, weight, normalized): (&Buf, &Buf, &Buf),
    rows: usize,
    e: usize,
    act: &GpuActivations,
) -> Result<(), GpuError> {
    if e == 0 || !e.is_multiple_of(BLOCK) || act.m < rows || act.blocks != e / BLOCK {
        return Err(GpuError::Shape(format!(
            "{rows} x {e} norm does not fit the activations ({} x {})",
            act.m,
            act.blocks * BLOCK
        )));
    }
    if x.len < rows * e || normalized.len < rows * e || weight.len < e {
        return Err(GpuError::Shape("a norm buffer is too small".into()));
    }
    Ok(())
}

/// The shapes of a SwiGLU-and-quantize pass over `rows` rows of `n` floats.
fn check_swiglu((gate, up): (&Buf, &Buf), rows: usize, n: usize, act: &GpuActivations) -> Result<(), GpuError> {
    if n == 0 || !n.is_multiple_of(BLOCK) || act.m < rows || act.blocks != n / BLOCK {
        return Err(GpuError::Shape(format!("swiglu of {rows} x {n}")));
    }
    if gate.len < rows * n || up.len < rows * n {
        return Err(GpuError::Shape("a swiglu buffer is too small".into()));
    }
    Ok(())
}

/// The shapes of a router pass over `m` rows of `e` floats.
fn check_router(
    (h, weights, bias): (&Buf, &Buf, &Buf),
    (m, e): (usize, usize),
    (ids, expert_weights): (&Buf, &Buf),
) -> Result<(), GpuError> {
    let fits = h.len >= m * e
        && weights.len >= ROUTER_EXPERTS * e
        && bias.len >= ROUTER_EXPERTS
        && ids.len >= m * ROUTER_USED
        && expert_weights.len >= m * ROUTER_USED;
    if m == 0 || m > 65535 || !fits {
        return Err(GpuError::Shape(format!("router of {m} x {e}")));
    }
    Ok(())
}

impl Recorder<'_> {
    /// RMSNorm of `x` (`rows` rows of `e` floats) with `weight`, written to `normalized` and quantized to
    /// Q8_0 into `act` (which must have at least `rows` rows and `e` columns).
    #[allow(clippy::too_many_arguments)] // mirrors the kernel's bindings
    pub fn rmsnorm_quant(
        &mut self,
        x: &Buf,
        weight: &Buf,
        eps: f32,
        rows: usize,
        e: usize,
        normalized: &Buf,
        act: &GpuActivations,
    ) -> Result<(), GpuError> {
        check_norm((x, weight, normalized), rows, e, act)?;
        let params = self.uniform(&NormParams {
            m: rows as u32,
            e: e as u32,
            nb: (e / BLOCK) as u32,
            eps,
        });
        let pipeline = &self.gpu.rmsnorm_quant;
        let bind = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, &params),
                entry(1, &x.buffer),
                entry(2, &weight.buffer),
                entry(3, &normalized.buffer),
                entry(4, &act.quants),
                entry(5, &act.scales),
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(rows as u32, 1, 1);
        Ok(())
    }

    /// Quantize `rows` rows of `e` floats of `x` to Q8_0 into `act`.
    pub fn quantize(&mut self, x: &Buf, rows: usize, e: usize, act: &GpuActivations) -> Result<(), GpuError> {
        if e == 0 || !e.is_multiple_of(BLOCK) || act.m < rows || act.blocks != e / BLOCK {
            return Err(GpuError::Shape(format!("quantize of {rows} x {e}")));
        }
        if x.len < rows * e {
            return Err(GpuError::Shape("a quantize buffer is too small".into()));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.quantize,
            &Quad {
                a: rows as u32,
                b: e as u32,
                c: (e / BLOCK) as u32,
                d: 0,
            },
            &[&x.buffer, &act.quants, &act.scales],
            groups_1d(rows * e / BLOCK, 64),
        );
        Ok(())
    }

    /// The expert activation of `gate` and `up` (`rows` x `n` each) quantized to Q8_0 into `act`.
    pub fn swiglu_quant(
        &mut self,
        gate: &Buf,
        up: &Buf,
        rows: usize,
        n: usize,
        activation: SwigluParams,
        act: &GpuActivations,
    ) -> Result<(), GpuError> {
        check_swiglu((gate, up), rows, n, act)?;
        let gpu = self.gpu;
        self.run_simple(
            &gpu.swiglu_quant,
            &SwigluUniform {
                rows: rows as u32,
                n: n as u32,
                nb: (n / BLOCK) as u32,
                alpha: activation.alpha,
                limit: activation.limit,
                pad: [0; 3],
            },
            &[&gate.buffer, &up.buffer, &act.quants, &act.scales],
            groups_1d(rows * n / BLOCK, 64),
        );
        Ok(())
    }

    /// Router logits and top-4 selection for 32 experts: `ids` and `weights` receive `[m][4]` entries.
    #[allow(clippy::too_many_arguments)] // mirrors the kernel's bindings
    pub fn router(
        &mut self,
        h: &Buf,
        weights: &Buf,
        bias: &Buf,
        m: usize,
        e: usize,
        ids: &Buf,
        expert_weights: &Buf,
    ) -> Result<(), GpuError> {
        check_router((h, weights, bias), (m, e), (ids, expert_weights))?;
        let gpu = self.gpu;
        self.run_simple(
            &gpu.router,
            &Quad {
                a: m as u32,
                b: e as u32,
                c: 0,
                d: 0,
            },
            &[
                &h.buffer,
                &weights.buffer,
                &bias.buffer,
                &ids.buffer,
                &expert_weights.buffer,
            ],
            (m as u32, 1, 1),
        );
        Ok(())
    }
}
