//! Single-token forward, chunked prefill and prefix reuse.

use super::{Model, ModelError, PrefillAccelerator, PrefillOffload, PrefillSpan, Reuse, State};

impl Model {
    /// Run one token at position `pos`, fill `state.logits` and return the greedy next token.
    pub fn forward(&self, state: &mut State, token: u32, pos: usize) -> Result<u32, ModelError> {
        Ok(self
            .forward_chunk(state, &[token], pos, true)?
            .expect("logits were requested"))
    }

    /// Feed `tokens` at positions `pos0..` in chunks of [`Model::prefill_chunk`] tokens, so every weight
    /// row is read once per chunk instead of once per token. The results (KV cache, logits) are bit for
    /// bit what feeding the tokens one at a time gives. Returns the greedy token after the last one.
    pub fn prefill(&self, state: &mut State, tokens: &[u32], pos0: usize) -> Result<Option<u32>, ModelError> {
        let mut next = None;
        let mut done = 0;
        while done < tokens.len() {
            let end = (done + self.prefill_chunk).min(tokens.len());
            next = self.forward_chunk(state, &tokens[done..end], pos0 + done, end == tokens.len())?;
            done = end;
        }
        Ok(next)
    }

    /// Run `prompt` through the model, keeping the cached keys and values of the longest common prefix
    /// with what `state` already holds (the previous prompt and its generated tokens). The last prompt
    /// token is always recomputed, because its logits are needed. The result is bit for bit what a fresh
    /// state gives for the same prompt.
    pub fn prefill_reuse(&self, state: &mut State, prompt: &[u32]) -> Result<Reuse, ModelError> {
        Ok(self
            .prefill_reuse_with(state, prompt, &mut |_, _| true)?
            .expect("the progress callback never cancels"))
    }

    /// How many leading prompt tokens the cache already holds (never the whole prompt: the last token is computed).
    fn reusable_prefix(state: &State, prompt: &[u32]) -> Result<usize, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Invalid("empty prompt".into()));
        }
        let common = state.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        Ok(common.min(prompt.len() - 1))
    }

    /// As [`Model::prefill_reuse`], calling `progress(done, total)` after every chunk (`done` counts the
    /// reused tokens too). If it returns `false` the prefill stops and `None` is returned; the cache then
    /// holds the tokens processed so far.
    pub fn prefill_reuse_with(
        &self,
        state: &mut State,
        prompt: &[u32],
        progress: &mut (impl FnMut(usize, usize) -> bool + ?Sized),
    ) -> Result<Option<Reuse>, ModelError> {
        let reused = Self::reusable_prefix(state, prompt)?;
        state.truncate(reused);
        let mut next = None;
        let mut done = reused;
        while done < prompt.len() {
            let end = (done + self.prefill_chunk).min(prompt.len());
            next = self.forward_chunk(state, &prompt[done..end], done, end == prompt.len())?;
            done = end;
            if !progress(done, prompt.len()) {
                return Ok(None);
            }
        }
        Ok(Some(Reuse {
            reused,
            computed: prompt.len() - reused,
            next: next.expect("the last chunk produces logits"),
        }))
    }

    /// As [`Model::prefill_reuse_with`] with the long middle part run by `accelerator` when at least
    /// `min_tokens` prompt tokens need computing; shorter prompts take the CPU path. The accelerator
    /// returns the hidden state of the last token after storing every layer's keys and values; the output
    /// projection and the greedy choice run here ([`Model::next_from_hidden`]). `progress` receives the
    /// number of prompt tokens finished (reused ones included) and the total.
    pub fn prefill_reuse_accelerated<A: PrefillAccelerator + ?Sized>(
        &self,
        state: &mut State,
        prompt: &[u32],
        accelerate: PrefillOffload<A>,
        progress: &mut (impl FnMut(usize, usize) -> bool + ?Sized),
    ) -> Result<Option<Reuse>, ModelError> {
        let PrefillOffload { accelerator, min_tokens } = accelerate;
        let reused = Self::reusable_prefix(state, prompt)?;
        if prompt.len() - reused < min_tokens || !accelerator.admit(self, prompt.len() - reused) {
            return self.prefill_reuse_with(state, prompt, progress);
        }
        state.truncate(reused);
        let total = prompt.len();
        let span = PrefillSpan { tokens: &prompt[reused..], pos0: reused };
        let hidden = accelerator.prefill(self, state, span, &mut |fraction| {
            progress(reused + ((total - reused) as f64 * fraction) as usize, total)
        })?;
        let Some(hidden) = hidden else {
            return Ok(None);
        };
        state.set_cached_tokens(prompt);
        let next = self.next_from_hidden(state, &hidden)?;
        Ok(Some(Reuse {
            reused,
            computed: total - reused,
            next,
        }))
    }

    /// Tokens per prefill chunk.
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    pub fn set_prefill_chunk(&mut self, tokens: usize) {
        self.prefill_chunk = tokens.max(1);
    }

    /// Whether weight products over several tokens decode each weight row once for up to [`MULTI_MAX`] tokens
    /// (the default) or run the one-token kernel per token. Both give the same values bit for bit; the switch
    /// exists for paired speed measurements (`examples/batch_cost.rs`).
    pub fn set_multi_activation(&mut self, on: bool) {
        self.multi_activation = on;
    }
}
