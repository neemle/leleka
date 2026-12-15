//! Literal Original sampler host histories and absolute coupled draw positions.
//! These are metadata helpers, never model/session/commit capabilities. The
//! caller must pass the actual consumed tail and genuine current verify window.
#[cfg(test)]
use super::contract::{Error, Result};
#[cfg(test)]
use leleka_cuda_driver::SamplerParams;
#[cfg(test)]
pub(crate) const PENALTY_WINDOW_CAP: usize = 4096;

/// Original serve's seed==0 fallback takes the actual steady clock tick supplied
/// by the operator adapter. It is resolved once, never per draft or GPU row.
#[cfg(test)]
pub(crate) fn request_params(params: SamplerParams, steady_clock_tick: u64) -> Result<SamplerParams> {
    let mut p = params.for_request().map_err(|_| Error::InvalidDimension)?;
    if p.seed == 0 {
        p.seed = steady_clock_tick;
    }
    p.counter = 0;
    Ok(p)
}

/// Target verifier counter is pos0 + t. One immutable parameter record per call.
#[cfg(test)]
pub(crate) fn target_params(mut p: SamplerParams, pos0: usize, rows: usize) -> Result<SamplerParams> {
    if rows == 0 || rows > 64 {
        return Err(Error::InvalidDimension);
    }
    pos0.checked_add(rows - 1).ok_or(Error::Overflow)?;
    p.counter = u64::try_from(pos0).map_err(|_| Error::Overflow)?;
    Ok(p)
}

#[cfg(test)]
pub(crate) fn penalty_rows(tail: &[i32], window: &[i32], h: usize) -> Result<Box<[i32]>> {
    if window.is_empty() || window.len() > 64 || h > PENALTY_WINDOW_CAP {
        return Err(Error::InvalidDimension);
    }
    let count = window.len().checked_mul(h).ok_or(Error::Overflow)?;
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    out.resize(count, -1);
    for t in 0..window.len() {
        let avail = tail.len().checked_add(t + 1).ok_or(Error::Overflow)?;
        let take = h.min(avail);
        for j in 0..take {
            let i = avail - take + j;
            out[t * h + h - take + j] = if i < tail.len() { tail[i] } else { window[i - tail.len()] };
        }
    }
    Ok(out.into_boxed_slice())
}

#[cfg(test)]
pub(crate) fn coupled_hist_len(penalty_last_n: i32) -> usize {
    if penalty_last_n <= 0 { 0 } else { (penalty_last_n as usize).min(PENALTY_WINDOW_CAP) }
}
#[cfg(test)]
pub(crate) fn coupled_hist_base(tail: &[i32], next: i32, penalty_last_n: i32) -> Result<[i32; PENALTY_WINDOW_CAP]> {
    let h = coupled_hist_len(penalty_last_n);
    let mut base = [-1; PENALTY_WINDOW_CAP];
    if h > 0 {
        let rows = penalty_rows(tail, &[next], h)?;
        base[PENALTY_WINDOW_CAP - h..].copy_from_slice(&rows);
    }
    Ok(base)
}
/// The original cell pairs residual c with token c+1; it predicts c+2.
/// The verifying target draw for that draft is exactly counter c+1.
#[cfg(test)]
pub(crate) fn coupled_draft_cell(p: usize, accepted: usize, j: usize) -> Result<i32> {
    p.checked_add(accepted).and_then(|n| n.checked_add(j)).and_then(|n| i32::try_from(n).ok()).ok_or(Error::Overflow)
}
/// `(uint64_t)(cell + 1)`. Cell -1 is real: `draft_first` for a window at p = 0 drafts from
/// cell p - 1, whose verifying row draws counter 0. Anything below -1 has no Original meaning.
#[cfg(test)]
pub(crate) fn coupled_draft_counter(cell: i32) -> Result<u64> {
    if cell < -1 {
        return Err(Error::InvalidDimension);
    }
    Ok((i64::from(cell) + 1) as u64)
}
#[cfg(test)]
pub(crate) fn coupled_hist_start(j: usize, h: usize) -> Result<usize> {
    if j >= 8 || h > PENALTY_WINDOW_CAP {
        return Err(Error::InvalidDimension);
    }
    PENALTY_WINDOW_CAP.checked_add(j).and_then(|n| n.checked_sub(h)).ok_or(Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    // Independent concatenate/take-last specification before candidate.
    fn expected_penalty_rows(tail: &[i32], window: &[i32], h: usize) -> Vec<i32> {
        let mut expected = Vec::new();
        for t in 0..window.len() {
            let mut consumed = tail.to_vec();
            consumed.extend_from_slice(&window[..=t]);
            let start = consumed.len().saturating_sub(h);
            expected.extend(std::iter::repeat_n(-1, h - (consumed.len() - start)));
            expected.extend_from_slice(&consumed[start..]);
        }
        expected
    }
    fn assert_absolute_counters() {
        for accepted in 0..=8 {
            for j in 0..8 {
                let cell = coupled_draft_cell(123, accepted, j).expect("cell");
                assert_eq!(coupled_draft_counter(cell).expect("counter"), 124 + accepted as u64 + j as u64);
            }
        }
    }
    fn assert_penalty_row_refusals() {
        assert_eq!(&*penalty_rows(&[], &[5, 9], 3).expect("front pad"), &[-1, -1, 5, -1, 5, 9]);
        assert!(penalty_rows(&[], &[], 1).is_err());
        assert!(penalty_rows(&[], &[1], 4097).is_err());
        assert!(coupled_draft_cell(usize::MAX, 1, 0).is_err());
        assert_eq!(coupled_draft_counter(-1).expect("draft_first at p=0"), 0);
        assert!(coupled_draft_counter(-2).is_err());
    }
    #[test]
    fn original_history_first_coupled_absolute_counter_and_request_boundary() {
        let tail = [3, 7, 3, 11];
        let window = [19, 7, 23];
        let h = 7;
        let expected = expected_penalty_rows(&tail, &window, h);
        assert_eq!(&*penalty_rows(&tail, &window, h).expect("rows"), expected);
        let base = coupled_hist_base(&tail, 19, h as i32).expect("base");
        assert_eq!(&base[PENALTY_WINDOW_CAP - h..], &expected[..h]);
        assert_absolute_counters();
        assert_penalty_row_refusals();
        let mut params = SamplerParams::default();
        params.temperature = 0.0;
        let p = request_params(params, 77).expect("request");
        assert!(p.greedy);
        assert_eq!(p.seed, 77);
        assert_eq!(target_params(p, 44, 3).expect("counter").counter, 44);
    }

    fn fixture() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../sampler-ref/tests/fixtures/sampler_oracle.json"))
            .expect("oracle fixture")
    }
    fn ints(v: &serde_json::Value) -> Vec<i32> {
        v.as_array().expect("array").iter().map(|x| x.as_i64().expect("int") as i32).collect()
    }
    fn assert_fixture_penalty_row(c: &serde_json::Value) {
        let tail = ints(&c["tail"]);
        let window = ints(&c["window"]);
        let h = c["h"].as_u64().expect("h") as usize;
        assert_eq!(&*penalty_rows(&tail, &window, h).expect("rows"), &ints(&c["rows"])[..]);
        let next = c["next"].as_i64().expect("next") as i32;
        let base = coupled_hist_base(&tail, next, h as i32).expect("base");
        assert_eq!(&base[PENALTY_WINDOW_CAP - h..], &ints(&c["base"])[..]);
        assert!(base[..PENALTY_WINDOW_CAP - h].iter().all(|&v| v == -1));
    }
    fn assert_fixture_cell(r: &serde_json::Value) {
        let (p, a, j, cell, counter) = (
            r[0].as_i64().expect("p"),
            r[1].as_u64().expect("a") as usize,
            r[2].as_u64().expect("j") as usize,
            r[3].as_i64().expect("cell"),
            r[4].as_u64().expect("c"),
        );
        if p > i64::from(i32::MAX) / 2 {
            assert!(coupled_draft_cell(p as usize, a, j).is_err() || cell <= i64::from(i32::MAX));
            return;
        }
        let got = coupled_draft_cell(p as usize, a, j).expect("cell");
        assert_eq!(i64::from(got), cell);
        assert_eq!(coupled_draft_counter(got).expect("counter"), counter);
    }
    fn assert_fixture_counters(counters: &serde_json::Value) {
        for r in counters["cells"].as_array().expect("cells") {
            assert_fixture_cell(r);
        }
        for r in counters["hist_len"].as_array().expect("hist_len") {
            let v = ints(r);
            if v[1] == PENALTY_WINDOW_CAP as i32 {
                assert_eq!(coupled_hist_len(v[0]) as i32, v[2], "{v:?}");
            }
        }
        for r in counters["hist_start"].as_array().expect("hist_start") {
            let v = ints(r);
            if v[0] == PENALTY_WINDOW_CAP as i32 && v[1] < 8 {
                assert_eq!(coupled_hist_start(v[1] as usize, v[2] as usize).expect("start") as i32, v[3]);
            }
        }
    }
    /// The existing host helpers against the Original's own headers (`penalty_rows`,
    /// `coupled_hist_base`, `coupled_hist_len/start`, `coupled_draft_cell/counter`).
    #[test]
    fn host_helpers_match_the_original_headers_fixture() {
        let f = fixture();
        let rows = f["penalty_rows"].as_array().expect("rows");
        assert!(rows.len() >= 50);
        for c in rows {
            assert_fixture_penalty_row(c);
        }
        assert_fixture_counters(&f["counters"]);
    }
}
