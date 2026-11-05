//! Moved out of the parent module by STRA-338: fn run_case, fn check_clean.

#[allow(unused_imports)]
use super::*;


/// One complete program for `tokens` rows; returns the completion and, when the
/// program finished clean, the checks against the host reference.
pub(super) fn run_case(
    context: &Context<'_>,
    batch: &mut GdnPrefillBatch<'_>,
    tokens: usize,
    poison: Poison,
    expect: Option<GdnBatchStage>,
) -> Result<()> {
    let fixture = Fixture::new(context, tokens, poison)?;
    let gemm = HostGemm {
        poison,
        captured: RefCell::new(Captured::default()),
        calls: Cell::new(0),
    };
    let result = (|| -> Result<()> {
        let mut prefix = batch.begin(tokens, &gemm)?;
        let program = (|| -> Result<()> {
            prefix.pack_mixed(
                &fixture.mixed,
                &fixture.mixed_h,
                &fixture.mixed_bf,
                Some(&fixture.mixed_bf_lo),
            )?;
            prefix.project_qkv(
                GdnNativeFormat::Q8_0,
                &fixture.qkv_w,
                &fixture.scratch,
                &fixture.qkv,
            )?;
            prefix.project_z(
                GdnNativeFormat::Q8_0,
                &fixture.z_w,
                &fixture.scratch,
                &fixture.z,
            )?;
            prefix.project_alpha_beta(&fixture.alpha_w, &fixture.beta_w, &fixture.ab)?;
            prefix.gates(&fixture.dt, &fixture.a, &fixture.gate, &fixture.beta)?;
            prefix.conv(
                &fixture.history,
                &fixture.conv_w,
                &fixture.next_history,
                &fixture.h,
            )?;
            prefix.l2()?;
            prefix.recurrence(&fixture.state, &fixture.next_state, &fixture.y)?;
            prefix.out_norm(&fixture.gamma, &fixture.y16)?;
            prefix.project_out(
                GdnNativeFormat::Q8_0,
                &fixture.out_w,
                &fixture.scratch,
                &fixture.bo,
            )
        })();
        let completion = prefix.finish();
        program?;
        let completion = completion?;
        if completion.numerical_refusal() != expect {
            return mismatch("refusal stage differs from the expected earliest stage");
        }
        // The immutable inputs are untouched in every case.
        if read(&fixture.state)? != bytes_of(&fixture.host_state)
            || read(&fixture.history)? != bytes_of(&fixture.host_history)
        {
            return mismatch("prior state or history was modified");
        }
        let history = completion.into_next_history();
        if expect.is_some() {
            return match history {
                Err(stage) if Some(stage) == expect => Ok(()),
                _ => mismatch("refused batch must withhold its history"),
            };
        }
        let history =
            history.map_err(|_| Error::InvalidDriverValue("clean batch lost its history"))?;
        check_clean(&fixture, &gemm, tokens, &history)
    })();
    combine(result, fixture.release())
}

pub(super) fn check_clean(
    f: &Fixture<'_>,
    gemm: &HostGemm,
    tokens: usize,
    next_history: &[f32],
) -> Result<()> {
    // Five projections' FP16 matrices, the images and four GEMM calls with the lo pass.
    let captured = gemm.captured.borrow();
    if gemm.calls.get() != 3 + 4 || captured.x.len() != 7 {
        return mismatch("unexpected GEMM call sequence");
    }
    // Dequantization is exact against the host transcription of group32<8>.
    for ((rows, half), (r, c, salt)) in
        captured
            .scratch
            .iter()
            .zip([(C, N, 1usize), (ZV, N, 2), (N, ZV, 3)])
    {
        if *rows != r || half != &q8_0(r, c, salt).1 {
            return mismatch("dequantized FP16 weights differ from the original group32<Q8_0>");
        }
    }
    // The images of `mixed`.
    let (h_img, bf_img, lo_img) = (
        halves_of(&read(&f.mixed_h)?),
        halves_of(&read(&f.mixed_bf)?),
        halves_of(&read(&f.mixed_bf_lo)?),
    );
    for (i, &s) in f.host_mixed.iter().enumerate() {
        let hi = bf_bits(s);
        if h_img[i] != f16_bits(s) || bf_img[i] != hi || lo_img[i] != bf_bits(s - bf_value(hi)) {
            return mismatch("mixed images differ from bf()/bf_lo()/hf()");
        }
    }
    // Downstream kernels against the host reference built from the adapter's own outputs.
    let by_rows = |rows: usize, nth: usize| -> Option<&Vec<f32>> {
        captured
            .y
            .iter()
            .filter(|(r, _)| *r == rows)
            .nth(nth)
            .map(|(_, y)| y)
    };
    let qkv = by_rows(C, 0).ok_or(Error::InvalidDriverValue("qkv call missing"))?;
    let z = by_rows(ZV, 0).ok_or(Error::InvalidDriverValue("z call missing"))?;
    // alpha, alpha(lo), beta, beta(lo): the last call holds the complete interleaved ab.
    let ab = captured
        .y
        .iter()
        .rev()
        .find(|(r, _)| *r == HV)
        .map(|(_, y)| y)
        .ok_or(Error::InvalidDriverValue("ab calls missing"))?;
    let want = reference(
        tokens,
        qkv,
        z,
        ab,
        &f.host_history,
        &f.host_conv_w,
        &f.host_dt,
        &f.host_a,
        &f.host_gamma,
        &f.host_state,
    );
    if next_history != want.next_history.as_slice() {
        return mismatch("next history is not the exact last three inputs");
    }
    let h = words_of(&read(&f.h)?);
    let state = words_of(&read(&f.next_state)?);
    let y = words_of(&read(&f.y)?);
    let y16 = halves_of(&read(&f.y16)?);
    for (name, got, expected) in [
        ("conv+l2", &h, &want.h),
        ("next state", &state, &want.next_state),
        ("normalized output", &y, &want.y),
    ] {
        if got.len() != expected.len()
            || got
                .iter()
                .zip(expected)
                .any(|(g, e)| !g.is_finite() || !close(*g, *e, 2e-4))
        {
            return Err(Error::InvalidDriverValue(match name {
                "conv+l2" => "conv+l2 differs from the host reference",
                "next state" => "next state differs from the host reference",
                _ => "normalized output differs from the host reference",
            }));
        }
    }
    if y16
        .iter()
        .zip(&want.y16)
        .any(|(g, e)| !close(f16_value(*g), f16_value(*e), 4e-3))
    {
        return mismatch("y16 differs from the host reference");
    }
    // The Out GEMM consumed exactly the device y16.
    let last = captured
        .x
        .last()
        .ok_or(Error::InvalidDriverValue("out call missing"))?;
    if last.0 != ZV || halves_of(&last.1) != y16 {
        return mismatch("Out GEMM did not read the y16 image");
    }
    Ok(())
}
