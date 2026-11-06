//! Moved out of the parent module by STRA-338: impl QsaPromptIndexWorkspace (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    pub(super) fn append_select_inner<'lease>(
        &'lease mut self,
        (p0, t): (u32, u32),
        inputs: [&[f32]; 8],
        weights: [&DeviceBuffer<'_>; 4],
        ws: &mut NativeBatchWorkspace<'ctx>,
        decode: bool,
    ) -> Result<QsaPromptSelection<'lease, 'ctx>> {
        self.check_select_inputs((p0, t, decode), inputs)?;
        let gamma = self.weights(weights, ws)?;
        let (outputs, handles) = self.admit_outputs(t as usize, gamma, ws)?;
        let operation = self.run_selected((p0, t, decode), inputs, (gamma, handles), ws);
        self.finish_select(operation, outputs, (p0, t), inputs[1])
    }
    /// Checks the geometry, the lengths of the prior image and rows and that every input value is finite.
    fn check_select_inputs(&self, (p0, t, decode): (u32, u32, bool), inputs: [&[f32]; 8]) -> Result<()> {
        if decode && t != 1 {
            return Err(Error::InvalidQwenShape);
        }
        let (n, p) = (t as usize, p0 as usize);
        if !self.select_bounds_ok(p, n) || !select_lengths_ok(p, n, inputs) {
            return Err(Error::InvalidQwenShape);
        }
        if inputs.into_iter().any(|x| x.iter().any(|v| !v.is_finite())) {
            return Err(Error::NonFiniteMmqOutput("QSA prompt input/prior"));
        }
        Ok(())
    }
    fn select_bounds_ok(&self, p: usize, n: usize) -> bool {
        n != 0
            && n <= self.capacity
            && p.checked_add(n).is_some_and(|e| e <= crate::serving_context::geometry().cells())
    }
    /// Budget check, exact-size allocation and alias admission of the five outputs; releases them on failure.
    fn admit_outputs(
        &self,
        n: usize,
        gamma: [ffi::BufferHandle; 4],
        ws: &NativeBatchWorkspace<'ctx>,
    ) -> Result<(Outputs<'ctx>, [ffi::BufferHandle; 5])> {
        let output_bytes = n * (512 * 2 + 6144 + CAP + 4) * 4;
        if self
            .context
            .allocated_bytes()
            .checked_add(output_bytes + RESERVE)
            .is_none_or(|x| x > self.context.budget_bytes())
            || self.context.memory_info()?.0 < output_bytes + RESERVE
        {
            return Err(Error::BudgetExceeded);
        }
        let sizes = [n * 512 * 4, n * 512 * 4, n * 6144 * 4, n * CAP * 4, n * 4 * 4];
        let outputs = self.allocate_outputs(&sizes)?;
        let handles: [ffi::BufferHandle; 5] =
            std::array::from_fn(|i| outputs[i].as_ref().and_then(|b| b.handle).expect("allocated exact owner"));
        if let Err(primary) = self.admit_alias_free(&outputs, &handles, &sizes, (gamma, ws)) {
            release_outputs(outputs);
            return Err(primary);
        }
        Ok((outputs, handles))
    }
    fn allocate_outputs(&self, sizes: &[usize; 5]) -> Result<Outputs<'ctx>> {
        let mut outputs: Outputs<'ctx> = std::array::from_fn(|_| None);
        for (i, size) in sizes.iter().enumerate() {
            match self.context.allocate(*size) {
                Ok(b) => outputs[i] = Some(b),
                Err(primary) => {
                    release_outputs(outputs);
                    return Err(primary);
                }
            }
        }
        Ok(outputs)
    }
    fn admit_alias_free(
        &self,
        outputs: &Outputs<'ctx>,
        handles: &[ffi::BufferHandle; 5],
        sizes: &[usize; 5],
        (gamma, ws): ([ffi::BufferHandle; 4], &NativeBatchWorkspace<'ctx>),
    ) -> Result<()> {
        for (i, b) in outputs.iter().enumerate() {
            let b = b.as_ref().ok_or(Error::ContextPoisoned)?;
            if !std::ptr::eq(b.context, self.context) || b.len() != sizes[i] {
                return Err(Error::InvalidQwenShape);
            }
            handles[i].validate_projection_extent(sizes[i], 4)?;
            ws.reject_alias(handles[i], sizes[i])?;
            self.output_clear_of(i, handles, sizes, gamma)?;
        }
        Ok(())
    }
    /// Output `i` must not overlap a workspace buffer, an earlier output or a weight.
    fn output_clear_of(
        &self,
        i: usize,
        handles: &[ffi::BufferHandle; 5],
        sizes: &[usize; 5],
        gamma: [ffi::BufferHandle; 4],
    ) -> Result<()> {
        for other in self.buffers.iter().flatten() {
            if handles[i].overlaps(sizes[i], other.handle.ok_or(Error::ContextPoisoned)?, other.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for j in 0..i {
            if handles[i].overlaps(sizes[i], handles[j], sizes[j]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for (j, g) in gamma.iter().enumerate() {
            if handles[i].overlaps(sizes[i], *g, if j < 2 { 1024 } else { 512 }) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn run_selected(
        &mut self,
        (p0, t, decode): (u32, u32, bool),
        inputs: [&[f32]; 8],
        (gamma, handles): ([ffi::BufferHandle; 4], [ffi::BufferHandle; 5]),
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        let [pooled, tail, dead, raw, k, v, qfull, index_q] = inputs;
        self.run(p0, t, pooled, tail, dead, raw, k, v, qfull, index_q, gamma, handles, ws, decode)
    }
    /// Reads the final state back; any failure releases (or, on a poisoned context, leaks) the outputs.
    fn finish_select<'lease>(
        &'lease mut self,
        operation: Result<()>,
        outputs: Outputs<'ctx>,
        (p0, t): (u32, u32),
        prior_tail: &[f32],
    ) -> Result<QsaPromptSelection<'lease, 'ctx>> {
        if let Err(primary) = operation {
            self.discard_outputs(outputs);
            return Err(primary);
        }
        match self.final_state(p0 as usize, t as usize, prior_tail) {
            Ok(state) => Ok(QsaPromptSelection { owner: self, outputs, t, p0, state }),
            Err(primary) => {
                self.discard_outputs(outputs);
                Err(primary)
            }
        }
    }
    fn discard_outputs(&self, outputs: Outputs<'ctx>) {
        if self.context.is_poisoned() {
            std::mem::forget(outputs);
        } else {
            release_outputs(outputs);
        }
    }
}

type Outputs<'ctx> = [Option<DeviceBuffer<'ctx>>; 5];

fn release_outputs(outputs: Outputs<'_>) {
    for b in outputs.into_iter().flatten() {
        let _ = b.release();
    }
}

/// The prior image and the row inputs must have exactly the lengths of an `n`-row append at position `p`.
fn select_lengths_ok(p: usize, n: usize, inputs: [&[f32]; 8]) -> bool {
    let [prior_pooled, prior_tail, prior_dead, raw, k, v, qfull, index_q] = inputs;
    prior_pooled.len() == p / 4 * 128
        && prior_tail.len() == 384
        && prior_dead.len() == 128
        && raw.len() == n * 128
        && k.len() == n * 512
        && v.len() == n * 512
        && qfull.len() == n * 12288
        && index_q.len() == n * 512
}
