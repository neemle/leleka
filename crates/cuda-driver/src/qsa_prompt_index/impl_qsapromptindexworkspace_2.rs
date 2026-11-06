//! Moved out of the parent module by STRA-338: impl QsaPromptIndexWorkspace (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_select_inner<'lease>(
        &'lease mut self,
        p0: u32,
        t: u32,
        prior_pooled: &[f32],
        prior_tail: &[f32],
        prior_dead: &[f32],
        raw: &[f32],
        k: &[f32],
        v: &[f32],
        qfull: &[f32],
        index_q: &[f32],
        weights: [&DeviceBuffer<'_>; 4],
        ws: &mut NativeBatchWorkspace<'ctx>,
        decode: bool,
    ) -> Result<QsaPromptSelection<'lease, 'ctx>> {
        if decode && t != 1 {
            return Err(Error::InvalidQwenShape);
        }
        let n = t as usize;
        let p = p0 as usize;
        if n == 0
            || n > self.capacity
            || p.checked_add(n).is_none_or(|e| e > crate::serving_context::geometry().cells())
            || prior_pooled.len() != p / 4 * 128
            || prior_tail.len() != 384
            || prior_dead.len() != 128
            || raw.len() != n * 128
            || k.len() != n * 512
            || v.len() != n * 512
            || qfull.len() != n * 12288
            || index_q.len() != n * 512
        {
            return Err(Error::InvalidQwenShape);
        }
        if [prior_pooled, prior_tail, prior_dead, raw, k, v, qfull, index_q]
            .into_iter()
            .any(|x| x.iter().any(|v| !v.is_finite()))
        {
            return Err(Error::NonFiniteMmqOutput("QSA prompt input/prior"));
        }
        let gamma = self.weights(weights, ws)?;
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
        let mut outputs: [Option<DeviceBuffer<'ctx>>; 5] = std::array::from_fn(|_| None);
        let sizes = [n * 512 * 4, n * 512 * 4, n * 6144 * 4, n * CAP * 4, n * 4 * 4];
        let operation = (|| {
            for (i, size) in sizes.iter().enumerate() {
                outputs[i] = Some(self.context.allocate(*size)?);
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            for b in outputs.into_iter().flatten() {
                let _ = b.release();
            }
            return Err(primary);
        }
        let handles: [ffi::BufferHandle; 5] =
            std::array::from_fn(|i| outputs[i].as_ref().and_then(|b| b.handle).expect("allocated exact owner"));
        let admission = (|| {
            for (i, b) in outputs.iter().enumerate() {
                let b = b.as_ref().ok_or(Error::ContextPoisoned)?;
                if !std::ptr::eq(b.context, self.context) || b.len() != sizes[i] {
                    return Err(Error::InvalidQwenShape);
                }
                handles[i].validate_projection_extent(sizes[i], 4)?;
                ws.reject_alias(handles[i], sizes[i])?;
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
            }
            Ok(())
        })();
        if let Err(primary) = admission {
            for b in outputs.into_iter().flatten() {
                let _ = b.release();
            }
            return Err(primary);
        }
        let operation = self.run(
            p0,
            t,
            prior_pooled,
            prior_tail,
            prior_dead,
            raw,
            k,
            v,
            qfull,
            index_q,
            gamma,
            handles,
            ws,
            decode,
        );
        if let Err(primary) = operation {
            if self.context.is_poisoned() {
                std::mem::forget(outputs);
            } else {
                for b in outputs.into_iter().flatten() {
                    let _ = b.release();
                }
            }
            return Err(primary);
        }
        let state = self.final_state(p, n, prior_tail);
        match state {
            Ok(state) => Ok(QsaPromptSelection { owner: self, outputs, t, p0, state }),
            Err(primary) => {
                if self.context.is_poisoned() {
                    std::mem::forget(outputs);
                } else {
                    for b in outputs.into_iter().flatten() {
                        let _ = b.release();
                    }
                }
                Err(primary)
            }
        }
    }
}
