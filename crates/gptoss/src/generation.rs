//! Chunk forward, per-position logits and greedy generation.

use super::{MatvecJob, Model, ModelError, State, ops};

impl Model {
    /// Run `tokens` (positions `pos0..`) through all layers as one batch. With `want_logits` the logits
    /// of the last token are computed into `state.logits` and its greedy successor is returned.
    pub(super) fn forward_chunk(
        &self,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
    ) -> Result<Option<u32>, ModelError> {
        let xs = self.forward_hidden(state, tokens, pos0)?;
        let Some(last) = xs.last().filter(|_| want_logits) else {
            return Ok(None);
        };
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let started = std::time::Instant::now();
        let next = self.next_from_hidden(state, last)?;
        state.profile.lm_head += started.elapsed();
        Ok(Some(next))
    }

    /// Feed `tokens` at positions `pos0..` as one batch (their keys and values join the cache) and return the
    /// logits after each of them, in order; `state.logits` holds the last set. The values are bit for bit what
    /// feeding the tokens one at a time gives, which is what lets speculative decoding stay exact. The output
    /// projection reads its weights once for all the tokens.
    pub fn logits_after_each(
        &self,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let xs = self.forward_hidden(state, tokens, pos0)?;
        if xs.is_empty() {
            return Ok(Vec::new());
        }
        let started = std::time::Instant::now();
        let all = self.output_logits(&xs)?;
        state.logits.clone_from(&all[xs.len() - 1]);
        state.profile.lm_head += started.elapsed();
        Ok(all)
    }

    /// The logits after each hidden state: one output projection that reads its weights once for all of them.
    fn output_logits(&self, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ModelError> {
        let n = xs.len();
        let mut acts = Vec::with_capacity(n);
        let mut h = vec![0.0f32; self.config.n_embd];
        for x in xs {
            ops::rms_norm(x, &self.output_norm, self.config.rms_eps, &mut h);
            acts.push(self.quantize(&h)?);
        }
        let flat = self
            .run_region(vec![MatvecJob {
                matrix: self.output.clone(),
                first_row: 0,
                rows: self.config.vocab,
                acts,
                bias: None,
            }])?
            .remove(0);
        let vocab = self.config.vocab;
        Ok((0..n).map(|t| (0..vocab).map(|r| flat[r * n + t]).collect()).collect())
    }

    /// Feed `prompt` and then generate up to `max_new` tokens greedily, stopping early on `stop`.
    pub fn generate_greedy(
        &self,
        state: &mut State,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
    ) -> Result<Vec<u32>, ModelError> {
        let mut next = self.prefill(state, prompt, 0)?.unwrap_or(0);
        let mut out = Vec::new();
        let mut pos = prompt.len();
        while out.len() < max_new && !prompt.is_empty() {
            if stop.contains(&next) {
                break;
            }
            out.push(next);
            if out.len() == max_new {
                break;
            }
            next = self.forward(state, next, pos)?;
            pos += 1;
        }
        Ok(out)
    }
}
