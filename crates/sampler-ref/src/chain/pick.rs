use super::{SamplerError, SamplerParams};

/// How many leading entries survive top_p (at least `min_keep`).
pub(super) fn top_p_cut(l: &[f32], mx: f32, p: &SamplerParams) -> usize {
    let k = l.len();
    let mut sum = 0.0f64;
    for &x in l.iter() {
        sum += (f64::from(x) - f64::from(mx)).exp();
    }
    let mut cum = 0.0f64;
    let mut cut = k;
    for (i, &x) in l.iter().enumerate() {
        cum += (f64::from(x) - f64::from(mx)).exp() / sum;
        if cum >= f64::from(p.top_p) {
            cut = i + 1;
            break;
        }
    }
    if (cut as i64) < i64::from(p.min_keep) {
        cut = if i64::from(p.min_keep) < k as i64 {
            p.min_keep as usize
        } else {
            k
        };
    }
    cut
}

/// The survivors count after min_p: the first entry below `l[0] + ln(min_p)` ends the list.
pub(super) fn min_p_cut(l: &[f32], n_keep: usize, min_p: f32) -> usize {
    let thresh = l[0] + min_p.ln();
    for (i, &x) in l.iter().enumerate().take(n_keep) {
        if x < thresh {
            return i;
        }
    }
    n_keep
}

/// Temperature-scaled softmax over the first `n_keep` entries and the Philox pick for `u`.
pub(super) fn draw_scaled(l: &[f32], n_keep: usize, inv_t: f32, u: f32) -> (usize, f32) {
    let scaled = |i: usize| l[i] * inv_t;
    let mut smx = scaled(0);
    for i in 1..n_keep {
        smx = smx.max(scaled(i));
    }
    let exps: Vec<f64> = (0..n_keep)
        .map(|i| (f64::from(scaled(i)) - f64::from(smx)).exp())
        .collect();
    let mut sum = 0.0f64;
    for &e in &exps {
        sum += e;
    }
    let mut cum = 0.0f64;
    let mut pi = n_keep.saturating_sub(1);
    for (i, &e) in exps.iter().enumerate() {
        cum += e / sum;
        if f64::from(u) < cum {
            pi = i;
            break;
        }
    }
    let prob = if n_keep > 0 {
        (exps[pi] / sum) as f32
    } else {
        1.0
    };
    (pi, prob)
}

/// The shape checks of `sample_tokens`, in order.
pub(super) fn check_shapes(
    logits_len: usize,
    n_tokens: usize,
    n_vocab: usize,
    history: Option<(&[i32], usize)>,
    p: &SamplerParams,
) -> Result<(), SamplerError> {
    check_logits_len(logits_len, n_tokens, n_vocab)?;
    let hl = history.map_or(0, |(_, hl)| hl);
    if p.penalty_last_n > 0 && (history.is_none() || hl == 0) {
        return Err(SamplerError::HistoryRequired);
    }
    if let Some((h, hl)) = history
        && h.len() != n_tokens * hl
    {
        return Err(SamplerError::HistoryShape {
            expected: n_tokens * hl,
            actual: h.len(),
        });
    }
    Ok(())
}

fn check_logits_len(logits_len: usize, n_tokens: usize, n_vocab: usize) -> Result<(), SamplerError> {
    let expected = n_tokens
        .checked_mul(n_vocab)
        .ok_or(SamplerError::LogitsLength {
            expected: usize::MAX,
            actual: logits_len,
        })?;
    if logits_len != expected {
        return Err(SamplerError::LogitsLength {
            expected,
            actual: logits_len,
        });
    }
    Ok(())
}
