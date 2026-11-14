//! Runs one complete GDN prefill program over the fixture and checks the completion, untouched inputs, the GEMM call
//! sequence, exact dequantization, image packing and every device output against the host reference.

use super::{
    C, Captured, Cell, Context, Error, Fixture, GdnBatchPrefix, GdnBatchStage, GdnNativeFormat, GdnPrefillBatch, HV,
    HostGemm, N, Poison, Projections, RefCell, Reference, Result, ZV, bf_bits, bf_value, bytes_of, close, combine,
    f16_bits, f16_value, halves_of, mismatch, q8_0, read, reference, words_of,
};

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
    let gemm = HostGemm { poison, captured: RefCell::new(Captured::default()), calls: Cell::new(0) };
    let result = check_case(batch, &fixture, &gemm, tokens, expect);
    combine(result, fixture.release())
}

/// Runs the whole program on `fixture`, then compares the completion with `expect`.
fn check_case(
    batch: &mut GdnPrefillBatch<'_>,
    fixture: &Fixture<'_>,
    gemm: &HostGemm,
    tokens: usize,
    expect: Option<GdnBatchStage>,
) -> Result<()> {
    let mut prefix = batch.begin(tokens, gemm)?;
    let program = push_program(&mut prefix, fixture);
    let completion = prefix.finish();
    program?;
    let completion = completion?;
    if completion.numerical_refusal() != expect {
        return mismatch("refusal stage differs from the expected earliest stage");
    }
    inputs_untouched(fixture)?;
    let history = completion.into_next_history();
    if expect.is_some() {
        return match history {
            Err(stage) if Some(stage) == expect => Ok(()),
            _ => mismatch("refused batch must withhold its history"),
        };
    }
    let history = history.map_err(|_| Error::InvalidDriverValue("clean batch lost its history"))?;
    check_clean(fixture, gemm, tokens, &history)
}

/// The ten calls of the program, in order.
fn push_program<'lease>(prefix: &mut GdnBatchPrefix<'lease, '_>, fixture: &'lease Fixture<'lease>) -> Result<()> {
    let (i, o) = (&fixture.inp, &fixture.out);
    prefix.pack_mixed(&i.mixed, &i.mixed_h, &i.mixed_bf, Some(&i.mixed_bf_lo))?;
    prefix.project_qkv(GdnNativeFormat::Q8_0, &i.qkv_w, &i.scratch, &o.qkv)?;
    prefix.project_z(GdnNativeFormat::Q8_0, &i.z_w, &i.scratch, &o.z)?;
    prefix.project_alpha_beta(&i.alpha_w, &i.beta_w, &o.ab)?;
    prefix.gates(&i.dt, &i.a, &o.gate, &o.beta)?;
    prefix.conv(&i.history, &i.conv_w, &o.next_history, &o.h)?;
    prefix.l2()?;
    prefix.recurrence(&i.state, &o.next_state, &o.y)?;
    prefix.out_norm(&i.gamma, &o.y16)?;
    prefix.project_out(GdnNativeFormat::Q8_0, &i.out_w, &i.scratch, &o.bo)
}

/// The immutable inputs are untouched in every case.
fn inputs_untouched(fixture: &Fixture<'_>) -> Result<()> {
    if read(&fixture.inp.state)? != bytes_of(&fixture.host.state)
        || read(&fixture.inp.history)? != bytes_of(&fixture.host.history)
    {
        return mismatch("prior state or history was modified");
    }
    Ok(())
}

pub(super) fn check_clean(f: &Fixture<'_>, gemm: &HostGemm, tokens: usize, next_history: &[f32]) -> Result<()> {
    let captured = gemm.captured.borrow();
    check_call_sequence(gemm, &captured)?;
    check_dequantized(&captured)?;
    check_images(f)?;
    // Downstream kernels against the host reference built from the adapter's own outputs.
    let want = host_reference(f, &captured, tokens)?;
    if next_history != want.next_history.as_slice() {
        return mismatch("next history is not the exact last three inputs");
    }
    let y16 = check_outputs(f, &want)?;
    check_out_gemm(&captured, &y16)
}

/// Five projections' FP16 matrices, the images and four GEMM calls with the lo pass.
fn check_call_sequence(gemm: &HostGemm, captured: &Captured) -> Result<()> {
    if gemm.calls.get() != 3 + 4 || captured.x.len() != 7 {
        return mismatch("unexpected GEMM call sequence");
    }
    Ok(())
}

/// The Out GEMM consumed exactly the device y16.
fn check_out_gemm(captured: &Captured, y16: &[u16]) -> Result<()> {
    let last = captured.x.last().ok_or(Error::InvalidDriverValue("out call missing"))?;
    if last.0 != ZV || halves_of(&last.1) != y16 {
        return mismatch("Out GEMM did not read the y16 image");
    }
    Ok(())
}

/// Dequantization is exact against the host transcription of group32<8>.
fn check_dequantized(captured: &Captured) -> Result<()> {
    for ((rows, half), (r, c, salt)) in captured.scratch.iter().zip([(C, N, 1usize), (ZV, N, 2), (N, ZV, 3)]) {
        if *rows != r || half != &q8_0(r, c, salt).1 {
            return mismatch("dequantized FP16 weights differ from the original group32<Q8_0>");
        }
    }
    Ok(())
}

/// The images of `mixed`.
fn check_images(f: &Fixture<'_>) -> Result<()> {
    let (h_img, bf_img, lo_img) =
        (halves_of(&read(&f.inp.mixed_h)?), halves_of(&read(&f.inp.mixed_bf)?), halves_of(&read(&f.inp.mixed_bf_lo)?));
    for (i, &s) in f.host.mixed.iter().enumerate() {
        let hi = bf_bits(s);
        if h_img[i] != f16_bits(s) || bf_img[i] != hi || lo_img[i] != bf_bits(s - bf_value(hi)) {
            return mismatch("mixed images differ from bf()/bf_lo()/hf()");
        }
    }
    Ok(())
}

/// The host reference built from the adapter's own qkv, z and (last) interleaved ab outputs.
fn host_reference(f: &Fixture<'_>, captured: &Captured, tokens: usize) -> Result<Reference> {
    let by_rows = |rows: usize, nth: usize| -> Option<&Vec<f32>> {
        captured.y.iter().filter(|(r, _)| *r == rows).nth(nth).map(|(_, y)| y)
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
    Ok(reference(tokens, Projections { qkv, z, ab }, &f.host))
}

/// The device words are finite and close to the reference words of the same name.
fn check_words(name: &str, got: &[f32], expected: &[f32]) -> Result<()> {
    if got.len() != expected.len() || got.iter().zip(expected).any(|(g, e)| !g.is_finite() || !close(*g, *e, 2e-4)) {
        return Err(Error::InvalidDriverValue(match name {
            "conv+l2" => "conv+l2 differs from the host reference",
            "next state" => "next state differs from the host reference",
            _ => "normalized output differs from the host reference",
        }));
    }
    Ok(())
}

/// The device outputs against the reference; returns the `y16` image for the Out GEMM comparison.
fn check_outputs(f: &Fixture<'_>, want: &Reference) -> Result<Vec<u16>> {
    let h = words_of(&read(&f.out.h)?);
    let state = words_of(&read(&f.out.next_state)?);
    let y = words_of(&read(&f.out.y)?);
    let y16 = halves_of(&read(&f.out.y16)?);
    for (name, got, expected) in
        [("conv+l2", &h, &want.h), ("next state", &state, &want.next_state), ("normalized output", &y, &want.y)]
    {
        check_words(name, got, expected)?;
    }
    if y16.iter().zip(&want.y16).any(|(g, e)| !close(f16_value(*g), f16_value(*e), 4e-3)) {
        return mismatch("y16 differs from the host reference");
    }
    Ok(y16)
}
