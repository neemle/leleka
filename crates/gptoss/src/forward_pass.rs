//! The forward pass of one token through every layer.

use super::{Model, ModelError, State, dequantize_q8_0_row};

/// What one forward pass threads through its layers: the batch shape, the RoPE rotations of every token,
/// the scratch row for normalised activations and the lap timer behind the phase profile.
pub(super) struct Pass {
    pub(super) n: usize,
    pub(super) pos0: usize,
    pub(super) rotations: Vec<Vec<(f32, f32)>>,
    pub(super) h: Vec<f32>,
    lap_start: std::time::Instant,
}

impl Pass {
    /// Time since the previous lap; starts the next one.
    pub(super) fn lap(&mut self) -> std::time::Duration {
        let elapsed = self.lap_start.elapsed();
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        self.lap_start = std::time::Instant::now();
        elapsed
    }
}

impl Model {
    /// Run `tokens` (positions `pos0..`) through all layers as one batch and return the final hidden state of
    /// every token (empty for no tokens). The tokens are appended to the cached ones.
    pub(super) fn forward_hidden(
        &self,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        self.check_forward_request(state, tokens, pos0)?;
        let mut xs = self.embed_tokens(tokens);
        let mut pass = self.start_pass(n, pos0);
        for l in 0..self.layers.len() {
            self.attention_block(state, l, &mut xs, &mut pass)?;
            self.moe_block(state, l, &mut xs, &mut pass)?;
        }
        state.profile.tokens += n as u32;
        state.tokens.truncate(pos0);
        state.tokens.extend_from_slice(tokens);
        Ok(xs)
    }

    /// The refusals of a forward pass, in the order they are checked.
    fn check_forward_request(&self, state: &State, tokens: &[u32], pos0: usize) -> Result<(), ModelError> {
        let n = tokens.len();
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= self.config.vocab) {
            return Err(ModelError::TokenOutOfRange(*bad));
        }
        if pos0 + n > state.capacity {
            return Err(ModelError::ContextFull {
                position: pos0 + n - 1,
                capacity: state.capacity,
            });
        }
        if pos0 > state.tokens.len() {
            return Err(ModelError::Invalid(format!(
                "position {pos0} leaves a gap after the {} cached tokens",
                state.tokens.len()
            )));
        }
        Ok(())
    }

    /// The embedding row of every token, dequantized.
    fn embed_tokens(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let row_bytes = self.embd.row_bytes();
        tokens
            .iter()
            .map(|token| {
                let mut x = vec![0.0f32; self.config.n_embd];
                dequantize_q8_0_row(
                    &self.embd.data()[*token as usize * row_bytes..(*token as usize + 1) * row_bytes],
                    &mut x,
                );
                x
            })
            .collect()
    }

    /// The pass context: the RoPE rotation of every position of the batch and fresh scratch.
    fn start_pass(&self, n: usize, pos0: usize) -> Pass {
        let c = &self.config;
        let hd = c.head_dim;
        let rotations: Vec<Vec<(f32, f32)>> = (0..n)
            .map(|t| {
                let mut r = vec![(0.0f32, 0.0f32); hd / 2];
                c.yarn.rotation((pos0 + t) as u32, hd, &mut r);
                r
            })
            .collect();
        Pass {
            n,
            pos0,
            rotations,
            h: vec![0.0f32; c.n_embd],
            lap_start: std::time::Instant::now(),
        }
    }
}
