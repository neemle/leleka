//! Completed-window head logit/logprob readout (verify.cpp `copy_logits`,
//! `window_logprobs`, STRATA_LOGPOS / STRATA_LOGPOS_TOPK). The math here is pure
//! host code; the Verifier admits only logits of a GENUINELY completed window
//! (never a capture-only graph) before handing rows to it.
use std::io::Write;

/// STRATA_LOGPOS_TOPK: clamp(0, 256); unset or unparsable is 0 (off).
pub fn logpos_topk_from_environment() -> usize {
    parse_topk(crate::settings::var("STRATA_LOGPOS_TOPK").ok().as_deref())
}
pub(crate) fn parse_topk(value: Option<&str>) -> usize {
    // atoi: leading whitespace, optional sign, digits; anything else is 0.
    let Some(v) = value else { return 0 };
    let t = v.trim_start();
    let (neg, digits) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let end = digits.find(|c: char| !c.is_ascii_digit()).unwrap_or(digits.len());
    let n: i64 = digits[..end].parse().unwrap_or(0);
    let n = if neg { -n } else { n };
    n.clamp(0, 256) as usize
}

/// printf("%.Nf") for a double that may be NaN (glibc prints `nan`/`-nan`).
fn fixed(v: f64, decimals: usize) -> String {
    if v.is_nan() {
        if v.is_sign_negative() { "-nan".into() } else { "nan".into() }
    } else if v.is_infinite() {
        if v < 0.0 { "-inf".into() } else { "inf".into() }
    } else {
        format!("{v:.decimals$}")
    }
}

/// One row's measurement line (without the optional top-k tail).
#[derive(Clone, Debug, PartialEq)]
pub struct RowLogprob {
    pub position: i64,
    pub target: i32,
    pub target_logprob: f64,
    pub top: usize,
    pub top_logprob: f64,
    pub hit: bool,
    /// `NAN` when `extra_id` does not apply.
    pub extra_logprob: f64,
    /// Target logprob renormalized over every token but `extra_id`; `NAN` when not applicable.
    pub target_without_extra: f64,
}

/// The first index of the row's maximum.
fn argmax_first(row: &[f32]) -> usize {
    let mut top = 0usize;
    for v in 1..row.len() {
        if row[v] > row[top] {
            top = v;
        }
    }
    top
}

/// `(sum, sum_without)` of `exp(x - maxv)` over the row, the second without the `extra_id` entry.
fn exp_sums(row: &[f32], maxv: f64, extra_id: i32) -> (f64, f64) {
    let (mut sum, mut sum_without) = (0.0f64, 0.0f64);
    for (v, &x) in row.iter().enumerate() {
        let e = (f64::from(x) - maxv).exp();
        sum += e;
        if v as i64 != i64::from(extra_id) {
            sum_without += e;
        }
    }
    (sum, sum_without)
}

/// Analyse one logit row exactly like `Verifier::window_logprobs`.
/// `None` when the target is outside the vocabulary (the row is skipped).
pub fn analyse_row(row: &[f32], position: i64, target: i32, extra_id: i32) -> Option<RowLogprob> {
    let n = row.len();
    if target < 0 || target as usize >= n {
        return None;
    }
    let top = argmax_first(row);
    let maxv = f64::from(row[top]);
    let has_extra = extra_id >= 0 && (extra_id as usize) < n;
    let (sum, sum_without) = exp_sums(row, maxv, extra_id);
    let lse = maxv + sum.ln();
    let extra = if has_extra { f64::from(row[extra_id as usize]) - lse } else { f64::NAN };
    let without = if has_extra && target != extra_id && sum_without > 0.0 {
        f64::from(row[target as usize]) - (maxv + sum_without.ln())
    } else {
        f64::NAN
    };
    Some(RowLogprob {
        position,
        target,
        target_logprob: f64::from(row[target as usize]) - lse,
        top,
        top_logprob: maxv - lse,
        hit: top == target as usize,
        extra_logprob: extra,
        target_without_extra: without,
    })
}

/// `id:logprob` of the `k` most likely tokens (ties: lower id first, so the
/// result is deterministic where `partial_sort` is not).
pub fn top_k(row: &[f32], k: usize) -> Vec<(i32, f64)> {
    let k = k.min(row.len());
    if k == 0 {
        return Vec::new();
    }
    let maxv = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let maxv = f64::from(maxv);
    let sum: f64 = row.iter().map(|&x| (f64::from(x) - maxv).exp()).sum();
    let lse = maxv + sum.ln();
    let mut order: Vec<i32> = (0..row.len() as i32).collect();
    order.sort_by(|&a, &b| {
        row[b as usize].partial_cmp(&row[a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
    });
    order.truncate(k);
    order.into_iter().map(|id| (id, f64::from(row[id as usize]) - lse)).collect()
}

/// One tab-separated line, same columns as Original:
/// `pos target logprob top top_logprob hit extra_logprob target_without_extra [id:logprob ...]`.
pub fn write_row_line(out: &mut (impl Write + ?Sized), r: &RowLogprob, topk: &[(i32, f64)]) -> std::io::Result<()> {
    write!(
        out,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        r.position,
        r.target,
        fixed(r.target_logprob, 9),
        r.top,
        fixed(r.top_logprob, 9),
        i32::from(r.hit),
        fixed(r.extra_logprob, 9),
        fixed(r.target_without_extra, 9)
    )?;
    for (id, lp) in topk {
        write!(out, "\t{}:{}", id, fixed(*lp, 6))?;
    }
    writeln!(out)
}

/// Consecutive logit rows of one window: `values` holds rows of `vocabulary` floats.
#[derive(Clone, Copy, Debug)]
pub struct LogitRows<'a> {
    pub values: &'a [f32],
    pub vocabulary: usize,
}

/// What a logprob readout reports besides the target: the token to renormalize without (`extra_id`) and how many top
/// entries to print per row.
#[derive(Clone, Copy, Debug)]
pub struct LogprobReadout {
    pub extra_id: i32,
    pub topk: usize,
}

/// The whole readout over `rows` consecutive logit rows of width `vocab`.
pub fn write_window_logprobs(
    out: &mut (impl Write + ?Sized),
    rows: LogitRows<'_>,
    targets: &[i32],
    first_position: i64,
    readout: LogprobReadout,
) -> std::io::Result<()> {
    let LogitRows { values: logits, vocabulary: vocab } = rows;
    let LogprobReadout { extra_id, topk } = readout;
    for (t, &target) in targets.iter().enumerate() {
        let Some(row) = logits.get(t * vocab..(t + 1) * vocab) else { break };
        let Some(r) = analyse_row(row, first_position + t as i64, target, extra_id) else { continue };
        let tail = top_k(row, topk);
        write_row_line(out, &r, &tail)?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lse(row: &[f32]) -> f64 {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + row.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    }

    #[test]
    fn topk_environment_is_atoi_clamped() {
        assert_eq!(parse_topk(None), 0);
        assert_eq!(parse_topk(Some("")), 0);
        assert_eq!(parse_topk(Some("x")), 0);
        assert_eq!(parse_topk(Some("5")), 5);
        assert_eq!(parse_topk(Some("  12abc")), 12);
        assert_eq!(parse_topk(Some("-3")), 0);
        assert_eq!(parse_topk(Some("999")), 256);
        assert_eq!(parse_topk(Some("+7")), 7);
    }

    #[test]
    fn row_analysis_matches_closed_form() {
        let row = [0.0f32, 1.0, 3.0, 2.0];
        let r = analyse_row(&row, 100, 1, -1).unwrap();
        let l = lse(&row);
        assert_eq!(r.top, 2);
        assert!(!r.hit);
        assert!((r.target_logprob - (1.0 - l)).abs() < 1e-12);
        assert!((r.top_logprob - (3.0 - l)).abs() < 1e-12);
        assert!(r.extra_logprob.is_nan() && r.target_without_extra.is_nan());
        assert!(analyse_row(&row, 0, 2, -1).unwrap().hit);
    }

    #[test]
    fn extra_id_renormalizes_without_cancellation() {
        let row = [0.0f32, 1.0, 40.0, 2.0];
        let r = analyse_row(&row, 0, 3, 2).unwrap();
        let l = lse(&row);
        assert!((r.extra_logprob - (40.0 - l)).abs() < 1e-12);
        // without token 2 the mass is e^0 + e^1 + e^2
        let without = (0f64.exp() + 1f64.exp() + 2f64.exp()).ln();
        assert!((r.target_without_extra - (2.0 - without)).abs() < 1e-9, "{}", r.target_without_extra);
        // target == extra: no renormalized value
        assert!(analyse_row(&row, 0, 2, 2).unwrap().target_without_extra.is_nan());
        // extra id outside the vocabulary: neither column applies
        let r = analyse_row(&row, 0, 3, 99).unwrap();
        assert!(r.extra_logprob.is_nan() && r.target_without_extra.is_nan());
    }

    #[test]
    fn out_of_range_targets_are_skipped() {
        assert!(analyse_row(&[1.0, 2.0], 0, -1, -1).is_none());
        assert!(analyse_row(&[1.0, 2.0], 0, 2, -1).is_none());
    }

    #[test]
    fn ties_pick_the_first_top_and_topk_orders_deterministically() {
        let row = [5.0f32, 5.0, 1.0, 5.0];
        assert_eq!(analyse_row(&row, 0, 0, -1).unwrap().top, 0);
        let k = top_k(&row, 3);
        assert_eq!(k.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1, 3]);
        assert!(top_k(&row, 0).is_empty());
        assert_eq!(top_k(&row, 99).len(), 4);
        let l = lse(&row);
        assert!((k[0].1 - (5.0 - l)).abs() < 1e-12);
    }

    #[test]
    fn line_format_is_original_columns_with_nan_and_topk_tail() {
        let row = [0.0f32, 1.0, 3.0, 2.0];
        let mut out = Vec::new();
        write_window_logprobs(
            &mut out,
            LogitRows { values: &row, vocabulary: 4 },
            &[1],
            7,
            LogprobReadout { extra_id: -1, topk: 2 },
        )
        .unwrap();
        let line = String::from_utf8(out).unwrap();
        let cols: Vec<&str> = line.trim_end().split('\t').collect();
        assert_eq!(cols.len(), 8 + 2);
        assert_eq!(&cols[..2], ["7", "1"]);
        assert_eq!(cols[3], "2");
        assert_eq!(cols[5], "0");
        assert_eq!((cols[6], cols[7]), ("nan", "nan"));
        assert!(cols[8].starts_with("2:") && cols[9].starts_with("3:"), "{line}");
        assert_eq!(cols[2].split('.').nth(1).unwrap().len(), 9);
        assert_eq!(cols[8].split('.').nth(1).unwrap().len(), 6);
    }

    #[test]
    fn window_readout_stops_at_available_rows() {
        let logits = [0.0f32, 1.0, 1.0, 0.0];
        let mut out = Vec::new();
        write_window_logprobs(
            &mut out,
            LogitRows { values: &logits, vocabulary: 2 },
            &[1, 0, 1],
            0,
            LogprobReadout { extra_id: -1, topk: 0 },
        )
        .unwrap();
        assert_eq!(String::from_utf8(out).unwrap().lines().count(), 2);
    }
}
