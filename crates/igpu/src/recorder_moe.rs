//! The expert matrix product and the weighted combine of expert outputs.

#[allow(unused_imports)]
use super::*;

/// The shapes of a grouped expert product; returns the rows per expert (`n`).
fn check_moe_matmul(
    w: &GpuMatrix,
    a: &GpuActivations,
    plan: &MoePlan,
    gather: bool,
    (bias, out): (Option<&Buf>, &Buf),
) -> Result<usize, GpuError> {
    if w.kind != WeightKind::Mxfp4 {
        return Err(GpuError::Shape("grouped products are built for MXFP4 experts".into()));
    }
    if w.blocks != a.blocks || !w.rows.is_multiple_of(plan.experts) {
        return Err(GpuError::Shape(format!(
            "{} weight rows for {} experts, {} vs {} blocks",
            w.rows, plan.experts, w.blocks, a.blocks
        )));
    }
    let n = w.rows / plan.experts;
    if (!gather && a.m < plan.entries) || out.len < plan.entries * n || bias.is_some_and(|b| b.len < w.rows) {
        return Err(GpuError::Shape(format!(
            "grouped product of {} entries x {n}",
            plan.entries
        )));
    }
    Ok(n)
}

impl Recorder<'_> {
    /// A product over the expert weights `w` (`experts * n` rows) for the compact rows of `plan`: compact row
    /// `i` of `out` (`[entries][n]`) is the activation row `plan.rowmap[i]` of `a` when `gather` is set,
    /// else row `i` of `a`, times the rows of its expert; plus the expert's slice of `bias` when given.
    pub fn moe_matmul(
        &mut self,
        w: &GpuMatrix,
        a: &GpuActivations,
        plan: &MoePlan,
        gather: bool,
        bias: Option<&Buf>,
        out: &Buf,
    ) -> Result<(), GpuError> {
        let n = check_moe_matmul(w, a, plan, gather, (bias, out))?;
        if plan.entries == 0 {
            return Ok(());
        }
        let dims = Dims {
            m: plan.entries as u32,
            n: n as u32,
            nb: w.blocks as u32,
            flags: u32::from(bias.is_some()) | (u32::from(gather) << 2),
        };
        let dims_buf = self.uniform(&dims);
        let bias_buffer = bias.map_or(&self.gpu.no_bias, |b| &b.buffer);
        let groups = (
            n.div_ceil(8 * self.gpu.moe_tile.1 as usize) as u32,
            plan.tile_count as u32,
            1,
        );
        let gpu = self.gpu;
        self.dispatch(
            &gpu.gemm_moe,
            &[
                entry(0, &dims_buf),
                entry(1, &w.quants),
                entry(2, &w.scales),
                entry(3, &a.quants),
                entry(4, &a.scales),
                entry(5, &out.buffer),
                entry(6, bias_buffer),
                entry(7, &plan.tiles.buffer),
                entry(8, &plan.rowmap.buffer),
            ],
            groups,
        );
        Ok(())
    }

    /// Add each token's weighted expert outputs (`down`, compact `[entries][e]`) to its residual row of `x`,
    /// in slot order.
    pub fn moe_combine(
        &mut self,
        down: &Buf,
        plan: &MoePlan,
        expert_weights: &Buf,
        x: &Buf,
        e: usize,
    ) -> Result<(), GpuError> {
        let m = plan.tokens;
        if down.len < plan.entries * e || expert_weights.len < m * plan.used || x.len < m * e {
            return Err(GpuError::Shape(format!("moe combine of {m} x {e}")));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.moe_combine,
            &Quad {
                a: m as u32,
                b: e as u32,
                c: plan.used as u32,
                d: 0,
            },
            &[&down.buffer, &plan.entry_of.buffer, &expert_weights.buffer, &x.buffer],
            groups_1d(m * e, 256),
        );
        Ok(())
    }
}
