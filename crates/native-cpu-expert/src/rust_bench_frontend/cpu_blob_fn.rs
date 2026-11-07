//! Moved out of the parent module by STRA-338: fn cpu_blob.

#[allow(unused_imports)]
use super::*;
use std::ffi::CStr;

/// The CPU side of one expert blob check: quantized activations, the running outputs and the failure count.
struct CpuRun<'a> {
    f: &'a NativeFormat,
    blob: &'a [u8],
    seed: u32,
    gn: CString,
    dn: CString,
    act: [NativeActivation; NT],
    hq: [NativeActivation<1024>; NT],
    ff: Vec<f32>,
    got: Vec<f32>,
    failures: usize,
}
impl<'a> CpuRun<'a> {
    /// Quantizes the three activation rows for the gate/up format and runs the gate/up rows once.
    fn start(f: &'a NativeFormat, blob: &'a [u8], x: &[f32], seed: u32) -> std::result::Result<Self, String> {
        let act: [NativeActivation; NT] = std::array::from_fn(|_| NativeActivation::default());
        let hq: [NativeActivation<1024>; NT] = std::array::from_fn(|_| NativeActivation::default());
        let ff = numerical(zeros::<f32>(NT * FF))?;
        let mut run =
            Self { f, blob, seed, gn: name(f.gu), dn: name(f.down), act, hq, ff, got: Vec::new(), failures: 0 };
        for k in 0..NT {
            numerical(run.act[k].quantize(f.gu, &x[k * H..(k + 1) * H]))?;
        }
        numerical(cpu::native_gu_rows(f, blob, &refs(&run.act), &mut outputs(&mut run.ff, FF), 0, FF))?;
        Ok(run)
    }
    /// Wall time of 50 passes of the ggml dot over all gate and up rows against token 0.
    fn time_ggml_gate_up(&self) -> std::result::Result<f64, String> {
        let (f, blob) = (self.f, self.blob);
        let start = Instant::now();
        for _ in 0..50 {
            for r in 0..FF {
                let gate = &blob[r * f.gu_row..(r + 1) * f.gu_row];
                std::hint::black_box(numerical(dot(f.gu, gate, &self.act[0], H))?);
                let up = &blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row];
                std::hint::black_box(numerical(dot(f.gu, up, &self.act[0], H))?);
            }
        }
        Ok(elapsed(start, 50))
    }
    /// Wall time per pass of the gate/up kernel for one token and for all three, on one thread.
    fn time_iq_gate_up(&mut self, is512: bool) -> std::result::Result<(f64, f64), String> {
        let (f, blob) = (self.f, self.blob);
        let a1 = [&self.act[0]];
        let mut f1 = [&mut self.ff[..FF]];
        let start = Instant::now();
        for _ in 0..50 {
            numerical(cpu::iq_gu_rows(f, blob, &a1, &mut f1, 0, FF, is512))?;
        }
        let us1 = elapsed(start, 50);
        let aa = [&self.act[0], &self.act[1], &self.act[2]];
        let mut views = outputs(&mut self.ff, FF);
        let start = Instant::now();
        for _ in 0..50 {
            numerical(cpu::iq_gu_rows(f, blob, &aa, &mut views, 0, FF, is512))?;
        }
        Ok((us1, elapsed(start, 50)))
    }
    /// One instruction-set variant of the IQ gate kernel against the ggml dot, with its throughput lines.
    fn check_iq_variant(&mut self, is512: bool, gref: &[f32], usg: f64) -> std::result::Result<(), String> {
        let f = self.f;
        let tag = if is512 { c"avx512" } else { c"avx2" };
        let mut g = numerical(zeros::<f32>(NT * FF))?;
        let gate = &self.blob[..f.up_offset];
        let rows = &mut outputs(&mut g, FF);
        numerical(cpu::iq_rows(f.gu, gate, H, &refs(&self.act), rows, 0, FF, is512))?;
        let rg = rel(&g, gref)?;
        report!("          %s %s gate rows vs ggml vec_dot: rel %.2e\n", self.gn.as_ptr(), tag.as_ptr(), rg);
        if rg > 1e-5 {
            report!("          %s %s gate rows MISMATCH (rel %.2e > 1e-5)\n", self.gn.as_ptr(), tag.as_ptr(), rg);
            self.failures += 1;
        }
        let (us1, usn) = self.time_iq_gate_up(is512)?;
        report_iq_throughput(f, tag, (us1, usn), usg);
        Ok(())
    }
    /// The IQ gate/up kernels (AVX-512 when present, then AVX2) against the ggml dot.
    fn check_iq_rows(&mut self) -> std::result::Result<(), String> {
        let f = self.f;
        if !cpu::iq_supported(f.gu) {
            return Ok(());
        }
        let mut gref = numerical(zeros::<f32>(NT * FF))?;
        numerical(ggml_rows(f.gu, &self.blob[..f.up_offset], H, &self.act, &mut gref))?;
        let usg = self.time_ggml_gate_up()?;
        for is512 in [true, false] {
            if is512 && !cpu::cpu_avx512_ok() {
                continue;
            }
            self.check_iq_variant(is512, &gref, usg)?;
        }
        Ok(())
    }
    /// Counts the tokens whose single-token gate/up and down rows differ in any bit from the batched ones.
    fn width_differences(&self) -> std::result::Result<(usize, usize), String> {
        let (f, blob) = (self.f, self.blob);
        let (mut gu_diff, mut dn_diff) = (0usize, 0usize);
        let mut one_ff = numerical(zeros::<f32>(FF))?;
        let mut one_out = numerical(zeros::<f32>(H))?;
        for k in 0..NT {
            numerical(cpu::native_gu_rows(f, blob, &[&self.act[k]], &mut [&mut one_ff], 0, FF))?;
            gu_diff += bits(&one_ff, &self.ff[k * FF..(k + 1) * FF])?;
            numerical(cpu::native_down_rows(f, blob, &[&self.hq[k]], &mut [&mut one_out], 0, H))?;
            dn_diff += bits(&one_out, &self.got[k * H..(k + 1) * H])?;
        }
        Ok((gu_diff, dn_diff))
    }
    /// The down rows on the activations of the ff left by the throughput loops, then the width-invariance check.
    fn check_down_rows(&mut self) -> std::result::Result<(), String> {
        let (f, blob) = (self.f, self.blob);
        // Original quantizes the ff left by the explicit throughput loops, BEFORE
        // re-running GU for width invariance. Do not quantize hq again afterwards.
        for k in 0..NT {
            numerical(self.hq[k].quantize(f.down, &self.ff[k * FF..(k + 1) * FF]))?;
        }
        self.got = numerical(zeros::<f32>(NT * H))?;
        numerical(cpu::native_down_rows(f, blob, &refs(&self.hq), &mut outputs(&mut self.got, H), 0, H))?;
        numerical(cpu::native_gu_rows(f, blob, &refs(&self.act), &mut outputs(&mut self.ff, FF), 0, FF))?;
        let (gu_diff, dn_diff) = self.width_differences()?;
        report!(
            "          width invariance (1 vs %d tokens): gate/up %zu, down %zu rows differ\n",
            NT as c_int,
            gu_diff,
            dn_diff
        );
        if gu_diff != 0 || dn_diff != 0 {
            self.failures += 1;
        }
        Ok(())
    }
    /// The matrix and geometry of one role: width, rows, row stride and the role's blob bytes.
    fn role_rows(&self, role: usize) -> (usize, usize, usize, &'a [u8]) {
        let f = self.f;
        if role == 0 {
            (H, FF, f.gu_row, &self.blob[..f.up_offset])
        } else {
            (FF, H, f.down_row, &self.blob[f.down_offset..])
        }
    }
    /// The Q4_K multi-token rows of one role against the ggml dot; nothing for other formats.
    fn check_kq_role(&mut self, role: usize) -> std::result::Result<(), String> {
        let kind = if role == 0 { self.f.gu } else { self.f.down };
        if !kq_role_applies(kind, role) {
            return Ok(());
        }
        let (width, rows, stride, w) = self.role_rows(role);
        let acts = kq_activations(kind, width, self.seed)?;
        let mut reference = numerical(zeros::<f32>(8 * rows))?;
        let mut values = numerical(zeros::<f32>(8 * rows))?;
        numerical(ggml_rows(kind, w, width, &acts, &mut reference))?;
        let differ = kq_differing_sets(kind, w, (width, rows), &acts, (&mut values, &reference))?;
        let times = kq_timings(kind, w, (width, rows, stride), &acts, &mut values)?;
        report_kq_role(kind, role, differ, times);
        if differ != 0 {
            self.failures += 1;
        }
        Ok(())
    }
    /// The Q2_0 down kernel against the down rows computed before.
    fn check_q2_down(&self) -> std::result::Result<(), String> {
        let (f, blob) = (self.f, self.blob);
        let mut a: [crate::rust_legacy::PlanarActivation; NT] =
            std::array::from_fn(|_| crate::rust_legacy::PlanarActivation::default());
        for (k, act) in a.iter_mut().enumerate() {
            numerical(act.quantize_native(&self.ff[k * FF..(k + 1) * FF]))?;
        }
        let mut alt = numerical(zeros::<f32>(NT * H))?;
        let aa: Vec<_> = a.iter().collect();
        numerical(cpu::q2_rows(&blob[f.down_offset..], FF, &aa, &mut outputs(&mut alt, H), 0, H))?;
        let tag = if cpu::cpu_avx512_ok() { c"AVX-512" } else { c"AVX-2" };
        report!("          q2_0 %s down vs ggml down: rel %.2e\n", tag.as_ptr(), rel(&alt, &self.got)?);
        Ok(())
    }
    /// Wall time per pass of the explicit IQ4_NL kernel and of the ggml rows over the same down rows.
    fn time_iq4nl_down(&self, alt: &mut [f32], reference: &mut [f32]) -> std::result::Result<(f64, f64), String> {
        let (f, down) = (self.f, &self.blob[self.f.down_offset..]);
        let start = Instant::now();
        for _ in 0..50 {
            numerical(iq4nl_hq(down, &self.hq, alt))?;
        }
        let usn = elapsed(start, 50);
        let start = Instant::now();
        for _ in 0..50 {
            numerical(ggml_rows(f.down, down, FF, &self.hq, reference))?;
        }
        Ok((usn, elapsed(start, 50)))
    }
    /// The explicit IQ4_NL multi-token down kernel against the ggml rows, with its throughput line.
    fn check_iq4nl_down(&mut self) -> std::result::Result<(), String> {
        let f = self.f;
        let down = &self.blob[f.down_offset..];
        let mut alt = numerical(zeros::<f32>(NT * H))?;
        let mut reference = numerical(zeros::<f32>(NT * H))?;
        numerical(iq4nl_hq(down, &self.hq, &mut alt))?;
        numerical(ggml_rows(f.down, down, FF, &self.hq, &mut reference))?;
        let rdn = rel(&alt, &reference)?;
        report!("          iq4_nl AVX-2 multi-token down vs ggml down: rel %.2e\n", rdn);
        if rdn > 1e-5 {
            report!("          iq4_nl down MISMATCH (rel %.2e > 1e-5)\n", rdn);
            self.failures += 1;
        }
        let (usn, usg) = self.time_iq4nl_down(&mut alt, &mut reference)?;
        report!(
            "          down %d tokens one thread: avx2 %.0f us (%.2f GB/s) vs ggml %.0f us (%.2f GB/s)\n",
            NT as c_int,
            usn,
            (f.bytes - f.down_offset) as f64 / usn / 1e3,
            usg,
            (f.bytes - f.down_offset) as f64 / usg / 1e3
        );
        Ok(())
    }
}
/// The two throughput lines of an IQ gate/up variant: one token and all tokens, against the ggml dot.
fn report_iq_throughput(f: &NativeFormat, tag: &CStr, (us1, usn): (f64, f64), usg: f64) {
    report!(
        "          gate+up one token one thread: %s %.0f us (%.2f GB/s), ggml %.0f us (%.2f GB/s)\n",
        tag.as_ptr(),
        us1,
        2.0 * f.up_offset as f64 / us1 / 1e3,
        usg,
        2.0 * f.up_offset as f64 / usg / 1e3
    );
    report!(
        "          gate+up %d tokens one thread: %s %.0f us vs ggml %d x %.0f us\n",
        NT as c_int,
        tag.as_ptr(),
        usn,
        NT as c_int,
        usg
    );
}
/// Whether the multi-token comparison exists for the role: Q4_K gate/up rows, or any down format with a kernel.
fn kq_role_applies(kind: Kind, role: usize) -> bool {
    cpu::kq_supported(kind) && !(role == 0 && kind != Kind::Q4K)
}
/// The summary line of one role's multi-token rows against the ggml dot.
fn report_kq_role(kind: Kind, role: usize, differ: usize, (usk, usg): (f64, f64)) {
    let kn = name(kind);
    let rn = if role == 0 { c"gate" } else { c"down" };
    report!(
        "          %s %s rows, AVX2 multi-token vs ggml vec_dot: %zu of 36 token-sets differ in any bit; \
         4 tokens one thread %.0f us vs ggml %.0f us (%.2fx)\n",
        kn.as_ptr(),
        rn.as_ptr(),
        differ,
        usk,
        usg,
        usg / usk
    );
}
/// Eight activations of `width` normal values, quantized for `kind`.
fn kq_activations(kind: Kind, width: usize, seed: u32) -> std::result::Result<[NativeActivation; 8], String> {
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
/// Over thread counts 1 to 8, the tokens whose multi-token rows differ in any bit from the ggml reference.
fn kq_differing_sets(
    kind: Kind,
    w: &[u8],
    (width, rows): (usize, usize),
    acts: &[NativeActivation; 8],
    (values, reference): (&mut [f32], &[f32]),
) -> std::result::Result<usize, String> {
    let mut differ = 0usize;
    for nt in 1..=8 {
        let views = &mut outputs(&mut values[..nt * rows], rows);
        numerical(cpu::kq_rows(kind, w, width, &refs(&acts[..nt]), views, 0, rows))?;
        for t in 0..nt {
            let got = &values[t * rows..(t + 1) * rows];
            differ += usize::from(bits(got, &reference[t * rows..(t + 1) * rows])? != 0);
        }
    }
    Ok(differ)
}
/// Wall time per pass of the four-token kernel and of the ggml dot over the same rows, on one thread.
fn kq_timings(
    kind: Kind,
    w: &[u8],
    (width, rows, stride): (usize, usize, usize),
    acts: &[NativeActivation; 8],
    values: &mut [f32],
) -> std::result::Result<(f64, f64), String> {
    let aa = [&acts[0], &acts[1], &acts[2], &acts[3]];
    let mut views = outputs(&mut values[..4 * rows], rows);
    let start = Instant::now();
    for _ in 0..30 {
        numerical(cpu::kq_rows(kind, w, width, &aa, &mut views, 0, rows))?;
    }
    let usk = elapsed(start, 30);
    drop(views);
    let start = Instant::now();
    for _ in 0..30 {
        for r in 0..rows {
            for t in 0..4 {
                values[t * rows + r] = numerical(dot(kind, &w[r * stride..(r + 1) * stride], &acts[t], width))?;
            }
        }
    }
    Ok((usk, elapsed(start, 30)))
}
pub(super) fn cpu_blob(
    f: &NativeFormat,
    blob: &[u8],
    x: &[f32],
    seed: u32,
) -> std::result::Result<(Vec<f32>, usize), String> {
    let mut run = CpuRun::start(f, blob, x, seed)?;
    run.check_iq_rows()?;
    run.check_down_rows()?;
    for role in 0..2 {
        run.check_kq_role(role)?;
    }
    if f.down == Kind::Q2Zero {
        run.check_q2_down()?;
    }
    if f.down == Kind::Iq4Nl {
        run.check_iq4nl_down()?;
    }
    // Keep the Original type name owner alive through all variadic calls.
    drop(run.dn);
    Ok((run.got, run.failures))
}
