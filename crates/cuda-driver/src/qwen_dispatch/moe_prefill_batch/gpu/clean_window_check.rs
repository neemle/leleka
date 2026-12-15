//! Checks of a clean MoE prefill window in the GPU smoke test: GEMM call sequence, dequantization, image packing,
//! route against a host softmax/top-10, shared SwiGLU and the combine, all against host references.

use super::{
    Captured, EXPERTS, Error, FF, Fixture, HostGemm, MoeRouteBatch, N, Result, SELECTED, Window, bf_bits, bf_value,
    close, f16_bits, f16_value, halves_of, mismatch, q8_0, read, sigm, words_of,
};

pub(super) fn check_clean(
    f: &Fixture<'_>,
    gemm: &HostGemm,
    window: Window,
    route: &MoeRouteBatch,
    slot: &[i32],
) -> Result<()> {
    let Window { tokens, with_combine, with_lo, .. } = window;
    let captured = gemm.captured.borrow();
    // router (hi [+ lo]), gate, up, down, scalar (hi [+ lo])
    let expected_calls = 1 + usize::from(with_lo) + 3 + 1 + usize::from(with_lo);
    if gemm.calls.get() != expected_calls || captured.x.len() != expected_calls {
        return mismatch("unexpected GEMM call sequence");
    }
    check_dequantized_scratch(&captured)?;
    check_mixed_images(f, with_lo)?;
    check_route(&captured, route, tokens)?;
    let h = check_swiglu(&captured, f, tokens)?;
    check_down_reads_h(&captured, with_lo, &h)?;
    if with_combine {
        check_combine(&captured, f, (tokens, route), slot)?;
    }
    Ok(())
}
/// The down GEMM consumed exactly the device H.
fn check_down_reads_h(captured: &Captured, with_lo: bool, h: &[u16]) -> Result<()> {
    let down_x = captured.x.get(3 + usize::from(with_lo)).ok_or(Error::InvalidDriverValue("down call missing"))?;
    if down_x.0 != FF || halves_of(&down_x.1) != h {
        return mismatch("down GEMM did not read the H image");
    }
    Ok(())
}
/// Dequantization is exact against the host transcription of group32<Q8_0>.
fn check_dequantized_scratch(captured: &Captured) -> Result<()> {
    for ((rows, half), (r, c, salt)) in captured.scratch.iter().zip([(FF, N, 1usize), (FF, N, 2), (N, FF, 3)]) {
        if *rows != r || half != &q8_0(r, c, salt).1 {
            return mismatch("dequantized FP16 shared weights differ from the original group32<Q8_0>");
        }
    }
    Ok(())
}
/// The images of `mixed`.
fn check_mixed_images(f: &Fixture<'_>, with_lo: bool) -> Result<()> {
    let (h_img, bf_img) = (halves_of(&read(&f.images.mixed_h)?), halves_of(&read(&f.images.mixed_bf)?));
    let lo_img = if with_lo { halves_of(&read(&f.images.mixed_bf_lo)?) } else { Vec::new() };
    for (i, &s) in f.host_mixed.iter().enumerate() {
        let hi = bf_bits(s);
        if h_img[i] != f16_bits(s) || bf_img[i] != hi || (with_lo && lo_img[i] != bf_bits(s - bf_value(hi))) {
            return mismatch("mixed images differ from bf()/bf_lo()/hf()");
        }
    }
    Ok(())
}
/// Route against a host softmax / top-10 of the adapter's own logits.
fn check_route(captured: &Captured, route: &MoeRouteBatch, tokens: usize) -> Result<()> {
    let logits = captured
        .y
        .iter()
        .rev()
        .find(|(rows, _)| *rows == EXPERTS)
        .map(|(_, y)| y)
        .ok_or(Error::InvalidDriverValue("router call missing"))?;
    for t in 0..tokens {
        check_route_row(&logits[t * EXPERTS..(t + 1) * EXPERTS], route, t)?;
    }
    Ok(())
}
fn check_route_row(row: &[f32], route: &MoeRouteBatch, t: usize) -> Result<()> {
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let probabilities: Vec<f32> = {
        let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        exps.iter().map(|v| v / total).collect()
    };
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]).then(a.cmp(&b)));
    let picked = &order[..SELECTED];
    let sum: f32 = picked.iter().map(|&e| probabilities[e]).sum::<f32>().max(6.103_515_6e-5);
    for (rank, &expert) in picked.iter().enumerate() {
        if route.ids[t * SELECTED + rank] != expert as i32
            || !close(route.weights[t * SELECTED + rank], probabilities[expert] / sum, 2e-4)
        {
            return mismatch("route differs from the host softmax / top-10");
        }
    }
    Ok(())
}
/// The `nth` captured result with `rows` rows.
fn by_rows(captured: &Captured, rows: usize, nth: usize) -> Option<&Vec<f32>> {
    captured.y.iter().filter(|(r, _)| *r == rows).nth(nth).map(|(_, y)| y)
}
/// Shared expert H = hf_sat(silu(gate) * up) as FP16; returns the device H image.
fn check_swiglu(captured: &Captured, f: &Fixture<'_>, tokens: usize) -> Result<Vec<u16>> {
    let gate = by_rows(captured, FF, 0).ok_or(Error::InvalidDriverValue("gate call missing"))?;
    let up = by_rows(captured, FF, 1).ok_or(Error::InvalidDriverValue("up call missing"))?;
    let h = halves_of(&read(&f.products.sh_h)?);
    for i in 0..tokens * FF {
        let a = gate[i];
        let want = (a / (1.0 + (-a).exp()) * up[i]).clamp(-65504.0, 65504.0);
        if !close(f16_value(h[i]), f16_value(f16_bits(want)), 4e-3) {
            return mismatch("swiglu_pair differs from the host reference");
        }
    }
    Ok(h)
}
fn check_combine(
    captured: &Captured,
    f: &Fixture<'_>,
    (tokens, route): (usize, &MoeRouteBatch),
    slot: &[i32],
) -> Result<()> {
    let shared = by_rows(captured, N, 0).ok_or(Error::InvalidDriverValue("down result missing"))?;
    let sg = captured.y.last().map(|(_, y)| y).ok_or(Error::InvalidDriverValue("scalar call missing"))?;
    let bo = words_of(&read(&f.products.bo)?);
    for t in 0..tokens {
        for d in 0..N {
            let mut s = 0f32;
            for k in 0..SELECTED {
                s = route.weights[t * SELECTED + k].mul_add(f.host_dm[slot[t * SELECTED + k] as usize * N + d], s);
            }
            let want = s + shared[t * N + d] * sigm(sg[t]);
            if !close(bo[t * N + d], want, 2e-4) {
                return mismatch("combine differs from the host reference");
            }
        }
    }
    Ok(())
}
