//! The prefill pass over the layers on the iGPU and the packing of half-precision words.

use super::prefill_run::{PrefillRun, upload_inputs};
use super::{GpuPrefill, Instant, Model, ModelError, PrefillJob, PrefillSpan, State, Timings};

impl GpuPrefill {
    /// As the [`PrefillAccelerator`] implementation, but returns the hidden states of every token
    /// (`tokens.len() * n_embd` floats) instead of the last one only; for quality evaluation.
    pub fn prefill_all_hidden(
        &mut self,
        model: &Model,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let job = PrefillJob {
            model,
            cache: state,
            span: PrefillSpan { tokens, pos0 },
            all_hidden: true,
        };
        Ok(self.prefill_part(job, &mut |_| true)?.expect("not cancelled"))
    }

    /// Prefill `tokens` at positions `pos0..` reading the earlier rows from and storing this run's rows into `cache`
    /// layer by layer; returns the hidden state of the last token (of every token with `all_hidden`), or `None`
    /// when `progress` asked to stop. [`PrefillAccelerator::prefill`] is this with the decoder's own cache.
    pub fn prefill_part(
        &mut self,
        job: PrefillJob,
        mut progress: &mut (impl FnMut(f64) -> bool + ?Sized),
    ) -> Result<Option<Vec<f32>>, ModelError> {
        let PrefillJob { model, cache, span, all_hidden } = job;
        let PrefillSpan { tokens, pos0 } = span;
        Self::check(model)?;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let started = Instant::now();
        self.timings = Timings {
            tokens: tokens.len(),
            ..Timings::default()
        };
        let n = tokens.len();
        check_room(cache.capacity(), n, pos0)?;
        let inputs = upload_inputs(&self.gpu, model, tokens, pos0, self.batch)?;
        let scratch = self.scratch(model)?;
        let run = PrefillRun::new(&self.gpu, &model.config, (inputs, scratch), (pos0, n));
        let completed = run.layers(model, cache, &mut progress, &mut self.timings)?;
        if !completed {
            self.timings.total = started.elapsed();
            return Ok(None);
        }
        let hidden = run.read_hidden(all_hidden)?;
        self.timings.total = started.elapsed();
        Ok(Some(hidden))
    }
}

/// A chunk of `n` tokens at `pos0` must be non-empty and fit the cache.
fn check_room(capacity: usize, n: usize, pos0: usize) -> Result<(), ModelError> {
    if n == 0 || pos0 + n > capacity {
        return Err(ModelError::ContextFull {
            position: pos0 + n,
            capacity,
        });
    }
    Ok(())
}

/// Two halves per word, the first in the low bits (the layout the kernels use).
pub(super) fn pack_halves(halves: &[u16]) -> Vec<u32> {
    halves
        .chunks(2)
        .map(|p| u32::from(p[0]) | (u32::from(*p.get(1).unwrap_or(&0)) << 16))
        .collect()
}

pub(super) fn unpack_halves(words: &[u32]) -> Vec<u16> {
    words
        .iter()
        .flat_map(|w| [(w & 0xFFFF) as u16, (w >> 16) as u16])
        .collect()
}
