//! CPU side of the expert benchmark on one blob: quantizes the activations, runs gate/up and down, and checks the
//! native kernels against the ggml reference for width invariance and K-quant/IQ routes, timing both for the report.

use super::{
    FF, H, Instant, Kind, NT, NativeActivation, NativeFormat, bench, bits, c_int, cpu, dot, elapsed, ggml_rows,
    iq4nl_hq, name, numerical, outputs, printf, refs, rel, zeros,
};
use std::ffi::CStr;

type Fail<T> = std::result::Result<T, String>;

/// The quantized activations and the gate/up result `ff` shared by the phases of `cpu_blob`.
struct Case<'a> {
    f: &'a NativeFormat,
    blob: &'a [u8],
    act: [NativeActivation; NT],
    hq: [NativeActivation<1024>; NT],
    ff: Vec<f32>,
}

impl<'a> Case<'a> {
    fn new(f: &'a NativeFormat, blob: &'a [u8], x: &[f32]) -> Fail<Self> {
        let mut act: [NativeActivation; NT] = std::array::from_fn(|_| NativeActivation::default());
        let hq: [NativeActivation<1024>; NT] = std::array::from_fn(|_| NativeActivation::default());
        let ff = numerical(zeros::<f32>(NT * FF))?;
        quantize_acts(&mut act, f.gu, x, H)?;
        let mut case = Case { f, blob, act, hq, ff };
        case.gate_up()?;
        Ok(case)
    }
    fn gate_up(&mut self) -> Fail<()> {
        numerical(cpu::native_gu_rows(self.f, self.blob, &refs(&self.act), &mut outputs(&mut self.ff, FF), 0..FF))
    }
    /// Quantizes `ff` (as left by the throughput loops) into `hq`, runs down, then re-runs GU for width invariance.
    fn down(&mut self) -> Fail<Vec<f32>> {
        // Original quantizes the ff left by the explicit throughput loops, BEFORE
        // re-running GU for width invariance. Do not quantize hq again afterwards.
        quantize_acts(&mut self.hq, self.f.down, &self.ff, FF)?;
        let mut got = numerical(zeros::<f32>(NT * H))?;
        numerical(cpu::native_down_rows(self.f, self.blob, &refs(&self.hq), &mut outputs(&mut got, H), 0..H))?;
        self.gate_up()?;
        Ok(got)
    }
}

fn quantize_acts<const B: usize>(acts: &mut [NativeActivation<B>], kind: Kind, src: &[f32], width: usize) -> Fail<()> {
    for (k, a) in acts.iter_mut().enumerate() {
        numerical(a.quantize(kind, &src[k * width..(k + 1) * width]))?;
    }
    Ok(())
}

pub(super) fn cpu_blob(f: &NativeFormat, blob: &[u8], x: &[f32], seed: u32) -> Fail<(Vec<f32>, usize)> {
    let mut failures = 0usize;
    let dn = name(f.down);
    let mut case = Case::new(f, blob, x)?;
    if cpu::iq_supported(f.gu) {
        failures += iq_gate_up(&mut case)?;
    }
    let got = case.down()?;
    failures += width_invariance(&case, &got)?;
    failures += kq_roles(f, blob, seed)?;
    failures += down_alternatives(&case, &got)?;
    // Keep the Original type name owner alive through all variadic calls.
    drop(dn);
    Ok((got, failures))
}

// ---- IQ gate/up rows against ggml, per ISA ----

fn iq_gate_up(c: &mut Case) -> Fail<usize> {
    let f = c.f;
    let mut gref = numerical(zeros::<f32>(NT * FF))?;
    numerical(ggml_rows(f.gu, &c.blob[..f.up_offset], H, &c.act, &mut gref))?;
    let usg = time_ggml_gu(c)?;
    let mut failures = 0;
    for is512 in [true, false] {
        if is512 && !cpu::cpu_avx512_ok() {
            continue;
        }
        failures += iq_isa(c, &gref, usg, is512)?;
    }
    Ok(failures)
}

fn time_ggml_gu(c: &Case) -> Fail<f64> {
    let (f, a) = (c.f, &c.act[0]);
    // Measurement timer, not decision logic (instant-now exception in architecture.json).
    let start = Instant::now();
    for _ in 0..50 {
        for r in 0..FF {
            let gate = &c.blob[r * f.gu_row..(r + 1) * f.gu_row];
            let up = &c.blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row];
            std::hint::black_box(numerical(dot(f.gu, gate, a, H))?);
            std::hint::black_box(numerical(dot(f.gu, up, a, H))?);
        }
    }
    Ok(elapsed(start, 50))
}

fn iq_isa(c: &mut Case, gref: &[f32], usg: f64, is512: bool) -> Fail<usize> {
    let tag = if is512 { c"avx512" } else { c"avx2" };
    let failures = iq_gate_check(c, gref, tag, is512)?;
    let (us1, usn) = time_iq_gu(c, is512)?;
    let up = c.f.up_offset;
    report!(
        "          gate+up one token one thread: %s %.0f us (%.2f GB/s), ggml %.0f us (%.2f GB/s)\n",
        tag.as_ptr(),
        us1,
        2.0 * up as f64 / us1 / 1e3,
        usg,
        2.0 * up as f64 / usg / 1e3
    );
    report!(
        "          gate+up %d tokens one thread: %s %.0f us vs ggml %d x %.0f us\n",
        NT as c_int,
        tag.as_ptr(),
        usn,
        NT as c_int,
        usg
    );
    Ok(failures)
}

fn iq_gate_check(c: &Case, gref: &[f32], tag: &CStr, is512: bool) -> Fail<usize> {
    let (f, gn) = (c.f, name(c.f.gu));
    let mut g = numerical(zeros::<f32>(NT * FF))?;
    let weights = &c.blob[..f.up_offset];
    let matrix = cpu::EncodedRows { kind: f.gu, weights, width: H };
    numerical(cpu::iq_rows(matrix, &refs(&c.act), &mut outputs(&mut g, FF), 0..FF, is512))?;
    let rg = rel(&g, gref)?;
    report!("          %s %s gate rows vs ggml vec_dot: rel %.2e\n", gn.as_ptr(), tag.as_ptr(), rg);
    if rg <= 1e-5 {
        return Ok(0);
    }
    report!("          %s %s gate rows MISMATCH (rel %.2e > 1e-5)\n", gn.as_ptr(), tag.as_ptr(), rg);
    Ok(1)
}

/// Microseconds per call of the one-token and of the three-token gate+up route.
fn time_iq_gu(c: &mut Case, is512: bool) -> Fail<(f64, f64)> {
    let (f, blob) = (c.f, c.blob);
    let a1 = [&c.act[0]];
    let mut f1 = [&mut c.ff[..FF]];
    let start = Instant::now();
    for _ in 0..50 {
        numerical(cpu::iq_gu_rows(cpu::GateUpBlob { format: f, bytes: blob }, &a1, &mut f1, 0..FF, is512))?;
    }
    let us1 = elapsed(start, 50);
    let aa = [&c.act[0], &c.act[1], &c.act[2]];
    let mut views = outputs(&mut c.ff, FF);
    let start = Instant::now();
    for _ in 0..50 {
        numerical(cpu::iq_gu_rows(cpu::GateUpBlob { format: f, bytes: blob }, &aa, &mut views, 0..FF, is512))?;
    }
    Ok((us1, elapsed(start, 50)))
}

// ---- width invariance ----

fn width_invariance(c: &Case, got: &[f32]) -> Fail<usize> {
    let (gu_diff, dn_diff) = width_diffs(c, got)?;
    report!(
        "          width invariance (1 vs %d tokens): gate/up %zu, down %zu rows differ\n",
        NT as c_int,
        gu_diff,
        dn_diff
    );
    Ok(usize::from(gu_diff != 0 || dn_diff != 0))
}

fn width_diffs(c: &Case, got: &[f32]) -> Fail<(usize, usize)> {
    let (f, blob) = (c.f, c.blob);
    let (mut gu_diff, mut dn_diff) = (0usize, 0usize);
    let mut one_ff = numerical(zeros::<f32>(FF))?;
    let mut one_out = numerical(zeros::<f32>(H))?;
    for k in 0..NT {
        numerical(cpu::native_gu_rows(f, blob, &[&c.act[k]], &mut [&mut one_ff], 0..FF))?;
        gu_diff += bits(&one_ff, &c.ff[k * FF..(k + 1) * FF])?;
        numerical(cpu::native_down_rows(f, blob, &[&c.hq[k]], &mut [&mut one_out], 0..H))?;
        dn_diff += bits(&one_out, &got[k * H..(k + 1) * H])?;
    }
    Ok((gu_diff, dn_diff))
}

// ---- multi-token K-quant rows against ggml ----

/// One K-quant tensor of the blob (gate/up or down) the multi-token route is compared on.
struct KqCase<'a> {
    kind: Kind,
    role_name: &'static CStr,
    w: &'a [u8],
    width: usize,
    rows: usize,
    stride: usize,
}

fn kq_roles(f: &NativeFormat, blob: &[u8], seed: u32) -> Fail<usize> {
    let mut failures = 0;
    for role in 0..2 {
        failures += kq_role(f, blob, seed, role)?;
    }
    Ok(failures)
}

fn kq_case<'a>(f: &NativeFormat, blob: &'a [u8], role: usize) -> Option<KqCase<'a>> {
    let kind = if role == 0 { f.gu } else { f.down };
    if !cpu::kq_supported(kind) || (role == 0 && kind != Kind::Q4K) {
        return None;
    }
    Some(if role == 0 {
        KqCase { kind, role_name: c"gate", w: &blob[..f.up_offset], width: H, rows: FF, stride: f.gu_row }
    } else {
        KqCase { kind, role_name: c"down", w: &blob[f.down_offset..], width: FF, rows: H, stride: f.down_row }
    })
}

fn kq_role(f: &NativeFormat, blob: &[u8], seed: u32, role: usize) -> Fail<usize> {
    let Some(case) = kq_case(f, blob, role) else { return Ok(0) };
    let acts = kq_acts(case.kind, case.width, seed)?;
    let mut reference = numerical(zeros::<f32>(8 * case.rows))?;
    let mut values = numerical(zeros::<f32>(8 * case.rows))?;
    numerical(ggml_rows(case.kind, case.w, case.width, &acts, &mut reference))?;
    let differ = kq_differ(&case, &acts, &reference, &mut values)?;
    let (usk, usg) = kq_times(&case, &acts, &mut values)?;
    let kn = name(case.kind);
    report!(
        "          %s %s rows, AVX2 multi-token vs ggml vec_dot: %zu of 36 token-sets differ in any bit; \
         4 tokens one thread %.0f us vs ggml %.0f us (%.2fx)\n",
        kn.as_ptr(),
        case.role_name.as_ptr(),
        differ,
        usk,
        usg,
        usg / usk
    );
    Ok(usize::from(differ != 0))
}

fn kq_acts(kind: Kind, width: usize, seed: u32) -> Fail<[NativeActivation; 8]> {
    let mut rng = bench::Mt19937::new(77u32.wrapping_add(seed));
    let mut normal = bench::NormalFloat::default();
    let mut xs = numerical(zeros::<f32>(width))?;
    let mut acts: [NativeActivation; 8] = std::array::from_fn(|_| NativeActivation::default());
    for a in &mut acts {
        for v in &mut xs {
            *v = normal.next(&mut rng);
        }
        numerical(a.quantize(kind, &xs))?;
    }
    Ok(acts)
}

/// Number of (1..=8 token) sets whose rows differ in any bit from the ggml reference.
fn kq_differ(k: &KqCase, acts: &[NativeActivation; 8], reference: &[f32], values: &mut [f32]) -> Fail<usize> {
    let rows = k.rows;
    let mut differ = 0usize;
    for nt in 1..=8 {
        let mut views = outputs(&mut values[..nt * rows], rows);
        let matrix = cpu::EncodedRows { kind: k.kind, weights: k.w, width: k.width };
        numerical(cpu::kq_rows(matrix, &refs(&acts[..nt]), &mut views, 0..rows))?;
        for t in 0..nt {
            let (got, want) = (&values[t * rows..(t + 1) * rows], &reference[t * rows..(t + 1) * rows]);
            differ += usize::from(bits(got, want)? != 0);
        }
    }
    Ok(differ)
}

/// Microseconds per call of the four-token route and of the same four tokens through ggml's dot.
fn kq_times(k: &KqCase, acts: &[NativeActivation; 8], values: &mut [f32]) -> Fail<(f64, f64)> {
    let rows = k.rows;
    let aa = [&acts[0], &acts[1], &acts[2], &acts[3]];
    let mut views = outputs(&mut values[..4 * rows], rows);
    let start = Instant::now();
    for _ in 0..30 {
        let matrix = cpu::EncodedRows { kind: k.kind, weights: k.w, width: k.width };
        numerical(cpu::kq_rows(matrix, &aa, &mut views, 0..rows))?;
    }
    let usk = elapsed(start, 30);
    drop(views);
    let start = Instant::now();
    for _ in 0..30 {
        for r in 0..rows {
            for t in 0..4 {
                let row = &k.w[r * k.stride..(r + 1) * k.stride];
                values[t * rows + r] = numerical(dot(k.kind, row, &acts[t], k.width))?;
            }
        }
    }
    Ok((usk, elapsed(start, 30)))
}

// ---- the Q2_0 and IQ4_NL down alternatives ----

fn down_alternatives(c: &Case, got: &[f32]) -> Fail<usize> {
    let mut failures = 0;
    if c.f.down == Kind::Q2Zero {
        q2_report(c, got)?;
    }
    if c.f.down == Kind::Iq4Nl {
        failures += iq4nl_report(c)?;
    }
    Ok(failures)
}

fn q2_report(c: &Case, got: &[f32]) -> Fail<()> {
    let mut a: [crate::rust_legacy::PlanarActivation; NT] =
        std::array::from_fn(|_| crate::rust_legacy::PlanarActivation::default());
    for k in 0..NT {
        numerical(a[k].quantize_native(&c.ff[k * FF..(k + 1) * FF]))?;
    }
    let mut alt = numerical(zeros::<f32>(NT * H))?;
    let aa: Vec<_> = a.iter().collect();
    numerical(cpu::q2_rows(&c.blob[c.f.down_offset..], FF, &aa, &mut outputs(&mut alt, H), 0..H))?;
    let tag = if cpu::cpu_avx512_ok() { c"AVX-512" } else { c"AVX-2" };
    report!("          q2_0 %s down vs ggml down: rel %.2e\n", tag.as_ptr(), rel(&alt, got)?);
    Ok(())
}

fn iq4nl_report(c: &Case) -> Fail<usize> {
    let (f, w) = (c.f, &c.blob[c.f.down_offset..]);
    let mut alt = numerical(zeros::<f32>(NT * H))?;
    let mut reference = numerical(zeros::<f32>(NT * H))?;
    numerical(iq4nl_hq(w, &c.hq, &mut alt))?;
    numerical(ggml_rows(f.down, w, FF, &c.hq, &mut reference))?;
    let rdn = rel(&alt, &reference)?;
    report!("          iq4_nl AVX-2 multi-token down vs ggml down: rel %.2e\n", rdn);
    let failures = usize::from(rdn > 1e-5);
    if failures != 0 {
        report!("          iq4_nl down MISMATCH (rel %.2e > 1e-5)\n", rdn);
    }
    let (usn, usg) = iq4nl_times(c, &mut alt, &mut reference)?;
    let bytes = (f.bytes - f.down_offset) as f64;
    report!(
        "          down %d tokens one thread: avx2 %.0f us (%.2f GB/s) vs ggml %.0f us (%.2f GB/s)\n",
        NT as c_int,
        usn,
        bytes / usn / 1e3,
        usg,
        bytes / usg / 1e3
    );
    Ok(failures)
}

fn iq4nl_times(c: &Case, alt: &mut [f32], reference: &mut [f32]) -> Fail<(f64, f64)> {
    let w = &c.blob[c.f.down_offset..];
    let start = Instant::now();
    for _ in 0..50 {
        numerical(iq4nl_hq(w, &c.hq, alt))?;
    }
    let usn = elapsed(start, 50);
    let start = Instant::now();
    for _ in 0..50 {
        numerical(ggml_rows(c.f.down, w, FF, &c.hq, reference))?;
    }
    Ok((usn, elapsed(start, 50)))
}
