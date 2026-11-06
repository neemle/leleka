//! Token sampling from logits: greedy, or temperature with nucleus (top-p) filtering.
//!
//! Sampling looks at the 1,024 largest logits only (a partial selection over the vocabulary is far
//! cheaper than a full sort of 201,088 entries per token). With top-p and the usual temperatures the
//! nucleus lies far inside that set; at very high temperature the mass beyond rank 1,024 is ignored.

/// Candidates considered when sampling.
const CANDIDATES: usize = 1024;

/// A small deterministic random generator (SplitMix64); one stream per seed.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 53 bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The index of the first largest logit.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, l) in logits.iter().enumerate() {
        if *l > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// The CANDIDATES largest logits with their indices, best first (ties by lower index, like argmax).
fn top_candidates(logits: &[f32]) -> Vec<(f32, u32)> {
    let mut best: Vec<(f32, u32)> = if logits.len() > CANDIDATES {
        let mut copy: Vec<f32> = logits.to_vec();
        let (_, kth, _) = copy.select_nth_unstable_by(CANDIDATES - 1, |a, b| b.total_cmp(a));
        let threshold = *kth;
        logits
            .iter()
            .enumerate()
            .filter(|(_, l)| **l >= threshold)
            .map(|(i, l)| (*l, i as u32))
            .collect()
    } else {
        logits.iter().enumerate().map(|(i, l)| (*l, i as u32)).collect()
    };
    best.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    best.truncate(CANDIDATES);
    best
}

/// Nucleus: how many of the weights (best first) make the smallest prefix whose probability reaches top_p.
fn nucleus_len(weights: &[f64], total: f64, top_p: f64) -> usize {
    let mut keep = weights.len();
    if top_p.is_finite() && top_p < 1.0 {
        let target = top_p.max(0.0) * total;
        let mut cumulative = 0.0;
        for (i, w) in weights.iter().enumerate() {
            cumulative += w;
            if cumulative >= target {
                keep = i + 1;
                break;
            }
        }
    }
    keep
}

/// Choose a token. `temperature <= 0` (or a non-finite one) is greedy; `top_p >= 1` keeps every candidate.
pub fn sample(logits: &[f32], temperature: f64, top_p: f64, rng: &mut Rng) -> u32 {
    if !(temperature.is_finite() && temperature > 0.0) || logits.len() <= 1 {
        return argmax(logits);
    }
    // the CANDIDATES largest logits, best first (ties by lower index, like argmax)
    let best = top_candidates(logits);
    let max = best[0].0;
    let weights: Vec<f64> = best
        .iter()
        .map(|(l, _)| ((f64::from(*l) - f64::from(max)) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let keep = nucleus_len(&weights, total, top_p);
    let kept_total: f64 = weights[..keep].iter().sum();
    let mut draw = rng.next_f64() * kept_total;
    for (i, w) in weights[..keep].iter().enumerate() {
        draw -= w;
        if draw < 0.0 {
            return best[i].1;
        }
    }
    best[keep - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_cases_return_the_first_maximum() {
        let logits = [0.5f32, 2.0, 2.0, -1.0];
        assert_eq!(argmax(&logits), 1);
        let mut rng = Rng::new(1);
        assert_eq!(sample(&logits, 0.0, 1.0, &mut rng), 1);
        assert_eq!(sample(&logits, f64::NAN, 1.0, &mut rng), 1);
        assert_eq!(sample(&logits, -1.0, 0.5, &mut rng), 1);
        assert_eq!(sample(&[3.0], 1.0, 1.0, &mut rng), 0);
    }

    #[test]
    fn the_generator_is_deterministic_and_uniform_enough() {
        let (mut a, mut b) = (Rng::new(42), Rng::new(42));
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut rng = Rng::new(7);
        let mut buckets = [0u32; 10];
        for _ in 0..100_000 {
            let x = rng.next_f64();
            assert!((0.0..1.0).contains(&x));
            buckets[(x * 10.0) as usize] += 1;
        }
        for count in buckets {
            assert!((9_500..=10_500).contains(&count), "{buckets:?}");
        }
    }

    #[test]
    fn sampling_follows_the_softmax_probabilities() {
        // probabilities proportional to exp(logit / T): 1 : e : e^2 at T = 1
        let logits = [0.0f32, 1.0, 2.0];
        let mut rng = Rng::new(3);
        let mut counts = [0u32; 3];
        let n = 60_000;
        for _ in 0..n {
            counts[sample(&logits, 1.0, 1.0, &mut rng) as usize] += 1;
        }
        let z = 1.0 + std::f64::consts::E + std::f64::consts::E.powi(2);
        for (i, expected) in [1.0 / z, std::f64::consts::E / z, std::f64::consts::E.powi(2) / z]
            .into_iter()
            .enumerate()
        {
            let got = f64::from(counts[i]) / f64::from(n);
            assert!((got - expected).abs() < 0.01, "token {i}: {got} vs {expected}");
        }
    }

    #[test]
    fn a_low_temperature_concentrates_on_the_best_token() {
        let logits = [0.0f32, 1.0, 2.0];
        let mut rng = Rng::new(5);
        let hits = (0..2_000).filter(|_| sample(&logits, 0.05, 1.0, &mut rng) == 2).count();
        assert!(hits > 1_990, "{hits}");
    }

    #[test]
    fn top_p_cuts_the_tail_but_keeps_at_least_one_token() {
        // probabilities about 0.665, 0.245, 0.090 at T = 1
        let logits = [2.0f32, 1.0, 0.0];
        let mut rng = Rng::new(9);
        for _ in 0..2_000 {
            // top_p 0.5 keeps only the best token; 0.8 keeps the first two
            assert_eq!(sample(&logits, 1.0, 0.5, &mut rng), 0);
            assert_ne!(sample(&logits, 1.0, 0.8, &mut rng), 2);
            assert_eq!(sample(&logits, 1.0, 0.0, &mut rng), 0);
        }
        let seen_second = (0..2_000).any(|_| sample(&logits, 1.0, 0.8, &mut rng) == 1);
        assert!(seen_second);
    }

    #[test]
    fn large_vocabularies_use_the_candidate_window() {
        let mut logits = vec![-10.0f32; 201_088];
        logits[123_456] = 5.0;
        logits[7] = 4.9;
        let mut rng = Rng::new(11);
        let mut counts = std::collections::HashMap::new();
        for _ in 0..1_000 {
            *counts.entry(sample(&logits, 1.0, 1.0, &mut rng)).or_insert(0u32) += 1;
        }
        // two tokens dominate; anything else is far below one percent
        assert!(counts[&123_456] > 400 && counts[&7] > 400, "{counts:?}");
        // exact ties beyond the window do not break selection
        let tied = vec![1.0f32; 5_000];
        let t = sample(&tied, 1.0, 1.0, &mut rng);
        assert!((t as usize) < 5_000);
    }
}
