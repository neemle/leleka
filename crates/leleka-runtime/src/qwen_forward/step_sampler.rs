//! Per-request sampling for the plain (non-MTP) decode path.
//!
//! The Q6 output stage already materialises the complete finite logit vector
//! on the host, so the Original sampler chain is applied there with the
//! bit-exact CPU reference (`leleka-sampler-ref`, verified against the
//! Original's host oracle). The GPU `OriginalSampler` (cuda-driver) replaces
//! this only once its compiled asset is pinned; the token contract is the same.
//!
//! Draw positions follow the Original verify window of one row: the row that
//! follows the fed token at sequence index `p` draws Philox counter `p`
//! (`sp.counter = pos0`, row `t = 0`), and the penalty history is the last
//! `min(penalty_last_n, 4096)` tokens of `prompt ++ generated`, the fed token
//! last (`penalty_rows` with a one-token window).
use super::contract::{Error, Result};
use leleka_sampler_ref::chain::{PENALTY_WINDOW_CAP, SamplerParams, sample_row};

pub(crate) const VOCABULARY: usize = 248_320;

/// One request's sampling plan and the tokens it has produced so far.
pub(crate) struct StepSampler {
    params: SamplerParams,
    prompt: Box<[i32]>,
    generated: Vec<i32>,
}

impl StepSampler {
    /// `params` must carry the resolved seed; its `counter` is ignored and set per draw.
    pub(crate) fn new(params: SamplerParams, prompt: &[u32]) -> Result<Self> {
        if prompt.is_empty() || prompt.iter().any(|&t| t as usize >= VOCABULARY) {
            return Err(Error::InvalidToken);
        }
        Ok(Self {
            params,
            prompt: prompt.iter().map(|&t| t as i32).collect(),
            generated: Vec::new(),
        })
    }

    /// The fed token at `position` is the first whose logits are sampled (the last prompt
    /// token); earlier prompt steps stay on the ordinary path and are never sampled.
    pub(crate) fn wants(&self, position: u64) -> bool {
        position >= self.prompt.len() as u64 - 1
    }

    /// Sequence index of the token that must be fed next.
    fn fed_index(&self) -> u64 {
        self.prompt.len() as u64 - 1 + self.generated.len() as u64
    }

    /// Sample the token following the fed token at `position` from its complete logits.
    pub(crate) fn pick(&mut self, logits: &[f32], position: u64) -> Result<u32> {
        if logits.len() != VOCABULARY {
            return Err(Error::InvalidDimension);
        }
        if position != self.fed_index() {
            return Err(Error::IdentityMismatch);
        }
        let h = usize::try_from(self.params.penalty_last_n.max(0))
            .map_err(|_| Error::Overflow)?
            .min(PENALTY_WINDOW_CAP);
        let total = self.prompt.len() + self.generated.len();
        let take = h.min(total);
        let mut history = Vec::new();
        history
            .try_reserve_exact(take)
            .map_err(|_| Error::InputAllocation)?;
        for i in total - take..total {
            history.push(if i < self.prompt.len() {
                self.prompt[i]
            } else {
                self.generated[i - self.prompt.len()]
            });
        }
        let mut params = self.params;
        params.counter = position;
        let token = sample_row(logits, &history, &params, 0).map_err(|_| Error::InvalidDimension)?;
        if token < 0 || token as usize >= VOCABULARY {
            return Err(Error::InvalidToken);
        }
        self.generated
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        self.generated.push(token);
        Ok(token as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampled(seed: u64) -> SamplerParams {
        SamplerParams {
            top_k: 8,
            top_p: 0.9,
            temperature: 0.8,
            seed,
            ..SamplerParams::default()
        }
    }

    fn logits(salt: usize) -> Vec<f32> {
        (0..VOCABULARY)
            .map(|i| ((i.wrapping_mul(2_654_435_761).wrapping_add(salt * 97)) % 1009) as f32 / 101.0 - 5.0)
            .collect()
    }

    #[test]
    fn only_the_last_prompt_step_and_later_are_sampled() {
        let s = StepSampler::new(sampled(1), &[5, 6, 7]).unwrap();
        assert!(!s.wants(0) && !s.wants(1));
        assert!(s.wants(2) && s.wants(3));
    }

    #[test]
    fn draws_follow_the_originals_counter_and_history_rule() {
        let prompt = [11u32, 22, 33];
        let mut params = sampled(99);
        params.penalty_last_n = 4;
        params.penalty_repeat = 1.3;
        params.penalty_present = 0.5;
        let mut s = StepSampler::new(params, &prompt).unwrap();
        let mut seen: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        for step in 0..6u64 {
            let l = logits(step as usize);
            let position = 2 + step;
            let got = s.pick(&l, position).unwrap();
            // independent expectation: window = last 4 of everything fed so far, counter = position
            let start = seen.len().saturating_sub(4);
            let want_params = SamplerParams { counter: position, ..params };
            let want = sample_row(&l, &seen[start..], &want_params, 0).unwrap();
            assert_eq!(got as i32, want, "step {step}");
            seen.push(got as i32);
        }
    }

    #[test]
    fn same_seed_replays_and_a_different_seed_diverges() {
        let run = |seed| {
            let mut s = StepSampler::new(sampled(seed), &[1, 2]).unwrap();
            (0..16u64)
                .map(|i| {
                    let l = vec![0.0f32; VOCABULARY];
                    s.pick(&l, 1 + i).unwrap()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
    }

    #[test]
    fn greedy_with_penalties_is_the_penalised_argmax() {
        let mut params = SamplerParams { greedy: true, temperature: 0.0, ..sampled(1) };
        params.penalty_last_n = 8;
        params.penalty_repeat = 100.0;
        let mut l = vec![-1.0f32; VOCABULARY];
        l[10] = 5.0;
        l[11] = 4.0;
        let mut s = StepSampler::new(params, &[10]).unwrap();
        // token 10 sits in the window and is divided by 100, so 11 wins
        assert_eq!(s.pick(&l, 0).unwrap(), 11);
    }

    #[test]
    fn position_and_shape_mismatches_are_refused() {
        let mut s = StepSampler::new(sampled(1), &[1, 2, 3]).unwrap();
        let l = logits(0);
        assert_eq!(s.pick(&l, 5), Err(Error::IdentityMismatch));
        assert_eq!(s.pick(&l[..10], 2), Err(Error::InvalidDimension));
        assert!(StepSampler::new(sampled(1), &[]).is_err());
        assert!(StepSampler::new(sampled(1), &[VOCABULARY as u32]).is_err());
        // a refused step consumed nothing
        assert!(s.pick(&l, 2).is_ok());
        assert_eq!(s.pick(&l, 2), Err(Error::IdentityMismatch));
    }
}
