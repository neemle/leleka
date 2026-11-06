//! Moved out of the parent module by STRA-338: fn float_reference, fn check_blob, fn check_q5_one, fn check_bf16.

#[allow(unused_imports)]
use super::*;

/// SiLU(gate row `r` . x) * (up row `r` . x), accumulated in f64.
fn hidden_unit(weights: &bench::DequantizedExpert, x: &[f32], r: usize) -> f32 {
    let (mut g, mut u) = (0.0f64, 0.0f64);
    for (i, &xi) in x.iter().enumerate() {
        g += weights.gate[r * H + i] as f64 * xi as f64;
        u += weights.up[r * H + i] as f64 * xi as f64;
    }
    (g / (1.0 + (-g).exp()) * u) as f32
}
/// Down row `r` . hidden, accumulated in f64.
fn output_unit(weights: &bench::DequantizedExpert, hidden: &[f32], r: usize) -> f32 {
    let mut value = 0.0f64;
    for i in 0..FF {
        value += weights.down[r * FF + i] as f64 * hidden[i] as f64;
    }
    value as f32
}
pub(super) fn float_reference(weights: &bench::DequantizedExpert, input: &[f32]) -> Result<Vec<f32>> {
    if input.len() != NT * H
        || weights.gate.len() != FF * H
        || weights.up.len() != FF * H
        || weights.down.len() != H * FF
    {
        return Err(Error::Shape);
    }
    let mut out = zeros::<f32>(NT * H)?;
    for t in 0..NT {
        let mut hidden = zeros::<f32>(FF)?;
        for r in 0..FF {
            hidden[r] = hidden_unit(weights, &input[t * H..(t + 1) * H], r);
        }
        for r in 0..H {
            out[t * H + r] = output_unit(weights, &hidden, r);
        }
    }
    Ok(out)
}
/// Runs the kernel once and downloads the product; its length must be the three tokens.
fn download_product<G: ParityGpu>(gpu: &mut G, expert: &mut G::Expert) -> std::result::Result<Vec<f32>, String> {
    gpu.enqueue_expert(expert)?;
    let got = gpu.download_expert(expert)?;
    if got.len() != NT * H {
        return Err("GPU expert output extent".into());
    }
    Ok(got)
}
/// Runs the other kernel generation and says whether its product is bitwise equal to `got`.
fn same_as_other_kernels<G: ParityGpu>(
    gpu: &mut G,
    expert: &mut G::Expert,
    got: &[f32],
) -> std::result::Result<bool, String> {
    let was = gpu.old_kernels();
    gpu.set_old_kernels(!was);
    let enqueue = gpu.enqueue_expert(expert);
    gpu.set_old_kernels(was);
    enqueue?;
    let old = gpu.download_expert(expert)?;
    let same = bits(&old, got)? == 0;
    report!(
        "          gpu decode-once vs per-entry kernels: %s\n",
        if same { c"bitwise equal" } else { c"MISMATCH" }.as_ptr()
    );
    Ok(same)
}
/// Differences of one role's GPU dequantization from the CPU one.
struct RoleStats {
    err: f64,
    differ: usize,
    hdiffer: usize,
}
/// Counts the half-float words that differ from the converted values.
fn half_mismatches(dq: &[f32], dh: Vec<u16>) -> std::result::Result<usize, String> {
    if !cpu::cpu_avx2_ok() {
        return Err("CPU FP16 conversion unsupported".into());
    }
    let mut hdiffer = 0usize;
    // SAFETY (to_half below): cpu_avx2_ok() (F16C) was checked just above.
    for (v, h) in dq.iter().zip(dh) {
        hdiffer += usize::from(h != unsafe { crate::rust_simd::to_half(*v) });
    }
    Ok(hdiffer)
}
fn role_stats<G: ParityGpu>(
    gpu: &mut G,
    expert: &G::Expert,
    role: usize,
    want: &[f32],
) -> std::result::Result<RoleStats, String> {
    let (dq, dh) = gpu.dequantize_expert_role(expert, role)?;
    if dq.len() != FF * H || dh.len() != FF * H {
        return Err("GPU dequant output extent".into());
    }
    let err = rel(&dq, want)?;
    let differ = bits(&dq, want)?;
    let hdiffer = half_mismatches(&dq, dh)?;
    Ok(RoleStats { err, differ, hdiffer })
}
/// The embedding rows (taken in reverse order) that differ from the CPU gate rows.
fn embedding_mismatches<G: ParityGpu>(
    gpu: &mut G,
    expert: &G::Expert,
    weights: &bench::DequantizedExpert,
) -> std::result::Result<usize, String> {
    let tk: Vec<i32> = (0..FF).map(|r| (FF - 1 - r) as i32).collect();
    let emb = gpu.embed_expert_gate(expert, &tk)?;
    if emb.len() != FF * H {
        return Err("GPU embedding output extent".into());
    }
    let mut embdiff = 0usize;
    for r in 0..FF {
        let want = &weights.gate[(FF - 1 - r) * H..(FF - r) * H];
        embdiff += usize::from(bits(&emb[r * H..(r + 1) * H], want)? != 0);
    }
    Ok(embdiff)
}
/// Whether the dequantization comparison counts as a failure.
fn dequant_failed(f: &NativeFormat, stats: &RoleStats, embdiff: usize) -> bool {
    let (dqerr, differ, hdiffer) = (stats.err, stats.differ, stats.hdiffer);
    !(dqerr < 1e-6) || hdiffer != 0 || (f.gu == Kind::Q8Zero && f.down == Kind::Q8Zero && (differ != 0 || embdiff != 0))
}
/// The GPU dequantization of the three roles and the embedding rows against the CPU weights; returns the failure count.
fn check_dequant<G: ParityGpu>(
    gpu: &mut G,
    expert: &G::Expert,
    f: &NativeFormat,
    weights: &bench::DequantizedExpert,
) -> std::result::Result<usize, String> {
    let mut total = RoleStats { err: 0.0, differ: 0, hdiffer: 0 };
    for (role, want) in [&weights.gate, &weights.up, &weights.down].iter().enumerate() {
        let one = role_stats(gpu, expert, role, want)?;
        // std::max(old, value) preserves old on NaN (not f64::max policy).
        if total.err < one.err {
            total.err = one.err;
        }
        total.differ += one.differ;
        total.hdiffer += one.hdiffer;
    }
    let embdiff = embedding_mismatches(gpu, expert, weights)?;
    report!(
        "          GPU dequant vs ggml to_float: rel %.2e, %zu of %lld values differ in any bit; fp16 of it: %zu \
         differ; embedding rows: %zu of %lld differ\n",
        total.err,
        total.differ,
        (3 * FF * H) as i64,
        total.hdiffer,
        embdiff,
        FF as i64
    );
    Ok(usize::from(dequant_failed(f, &total, embdiff)))
}
/// Everything checked on the GPU expert: the product, the kernel generations and the dequantization.
/// Returns the product and the failure count.
fn check_gpu_expert<G: ParityGpu>(
    gpu: &mut G,
    expert: &mut G::Expert,
    f: &NativeFormat,
    weights: &bench::DequantizedExpert,
) -> std::result::Result<(Vec<f32>, usize), String> {
    let got = download_product(gpu, expert)?;
    let mut failures = 0;
    if !same_as_other_kernels(gpu, expert, &got)? {
        failures += 1;
    }
    failures += check_dequant(gpu, expert, f, weights)?;
    Ok((got, failures))
}
/// The summary line of a blob: CPU and GPU relative errors against the float reference, and between each other.
fn report_blob_line(f: &NativeFormat, label: &str, errs: (f64, f64, f64), ok: bool) -> std::result::Result<(), String> {
    let label = CString::new(label).map_err(|_| "benchmark label contains NUL")?;
    let gn = name(f.gu);
    let dn = name(f.down);
    report!(
        "%-9s %-8s/%-7s blob %8zu  cpu rel %.2e  gpu rel %.2e  cpu-gpu %.2e  %s\n",
        label.as_ptr(),
        gn.as_ptr(),
        dn.as_ptr(),
        f.bytes,
        errs.0,
        errs.1,
        errs.2,
        if ok { c"ok" } else { c"FAIL" }.as_ptr()
    );
    Ok(())
}
/// The CPU float reference of a blob: the dequantized weights, the inputs and the three-token product.
fn float_reference_of(
    f: &NativeFormat,
    blob: &[u8],
    seed: u32,
) -> std::result::Result<(bench::DequantizedExpert, Vec<f32>, Vec<f32>), String> {
    let weights = numerical(bench::dequantize_expert(f, blob))?;
    let x = numerical(bench::check_inputs(seed, NT, H))?;
    let reference = numerical(float_reference(&weights, &x))?;
    Ok((weights, x, reference))
}
/// Relative errors of the CPU and GPU products against the reference and against each other, and whether both pass.
fn product_errors(cpu: &[f32], got: &[f32], reference: &[f32]) -> std::result::Result<((f64, f64, f64), bool), String> {
    let (ec, eg, ecg) = (rel(cpu, reference)?, rel(got, reference)?, rel(cpu, got)?);
    let ok = ec < 3e-2 && eg < 3e-2 && ec.is_finite() && eg.is_finite();
    Ok(((ec, eg, ecg), ok))
}
pub(super) fn check_blob<G: ParityGpu>(
    f: &NativeFormat,
    blob: &[u8],
    seed: u32,
    label: &str,
    gpu: &mut G,
) -> std::result::Result<usize, String> {
    let (weights, x, reference) = float_reference_of(f, blob, seed)?;
    let (cpu, mut failures) = cpu_blob(f, blob, &x, seed)?;
    let mut expert = gpu.prepare_expert(f, blob, &x)?;
    let candidate = check_gpu_expert(gpu, &mut expert, f, &weights);
    let close = gpu.release_expert(expert);
    let (got, gpu_failures) = match (candidate, close) {
        (Err(e), _) => return Err(e),
        (Ok(_), Err(e)) => return Err(e),
        (Ok(v), Ok(())) => v,
    };
    failures += gpu_failures;
    let (errs, ok) = product_errors(&cpu, &got, &reference)?;
    report_blob_line(f, label, errs, ok)?;
    Ok(failures + usize::from(!ok))
}
/// The Q8_1 blocks with the stored half-float sum replaced by `d * sum(q)`, and the largest per-block sum shift.
fn sum_corrected(stored: &Q81Owner) -> (Q81Owner, f64) {
    let mut summed = Q81Owner(stored.0);
    let mut shift = 0.0f64;
    // SAFETY (the half/to_half calls in this loop): the caller checked cpu_avx2_ok() (F16C).
    for b in summed.0.chunks_exact_mut(36) {
        let d = u16::from_le_bytes([b[0], b[1]]);
        let s = u16::from_le_bytes([b[2], b[3]]);
        let sum = b[4..].iter().map(|v| *v as i8 as i32).sum::<i32>();
        let dd = unsafe { crate::rust_simd::half(d) };
        let ss = unsafe { crate::rust_simd::half(s) };
        let e = (ss - dd * sum as f32).abs() as f64;
        if shift < e {
            shift = e;
        }
        b[2..4].copy_from_slice(&unsafe { crate::rust_simd::to_half(dd * sum as f32) }.to_le_bytes());
    }
    (summed, shift)
}
/// The ggml dot of every Q5_1 row against the corrected-sum activation and against the stored-sum one.
fn q5_cpu_products(
    case: &bench::Q5OneMinCase,
    stored: &Q81Owner,
    summed: &Q81Owner,
) -> std::result::Result<(Vec<f32>, Vec<f32>), String> {
    let mut want = numerical(zeros::<f32>(64))?;
    let mut original = numerical(zeros::<f32>(64))?;
    let stride = numerical(Kind::Q5One.row_bytes(640))?;
    // SAFETY (dot_raw): `row` is one Q5_1 row (stride = row_bytes(640)); `summed.0`/`stored.0` are 720-byte, 64-aligned
    // Q81Owner = 20 Q8One blocks.
    for r in 0..64 {
        let row = &case.weights[r * stride..(r + 1) * stride];
        unsafe {
            want[r] = crate::rust_ggml::dot_raw(Kind::Q5One, row, 640, &summed.0);
            original[r] = crate::rust_ggml::dot_raw(Kind::Q5One, row, 640, &stored.0);
        }
    }
    Ok((want, original))
}
/// The two summary lines of the Q5_1 minimum check.
fn report_q5_one(got: &[f32], (want, original): (&[f32], &[f32]), (eq, es, shift): (f64, f64, f64), ok: bool) {
    report!(
        "q5_1 min   row 0: GPU %.6g, ggml-cpu (quantized sum) %.6g, (stored sum) %.6g\n",
        got[0] as f64,
        want[0] as f64,
        original[0] as f64
    );
    report!(
        "q5_1 min   GPU vs ggml-cpu with s = d*sum(q): rel %.2e; vs s = sum(x) (llama.cpp CUDA's): rel %.2e \
         (largest per-block sum shift %.3g)  %s\n",
        eq,
        es,
        shift,
        if ok { c"ok" } else { c"FAIL" }.as_ptr()
    );
}
/// The Q5_1 minimum check passes when the GPU matches the corrected-sum dot and clearly not the stored-sum one.
fn q5_passes(eq: f64, es: f64, shift: f64) -> bool {
    eq < 1e-3 && es > 10.0 * eq && shift > 0.0
}
pub(super) fn check_q5_one<G: ParityGpu>(gpu: &mut G) -> std::result::Result<usize, String> {
    let case = numerical(bench::q5_one_min_case())?;
    let (got, raw) = gpu.q5_one_min(&case.weights, &case.input)?;
    if got.len() != 64 || raw.len() != 720 {
        return Err("Q5_1 GPU product extent".into());
    }
    if !cpu::cpu_avx2_ok() {
        return Err("Q5_1 CPU unsupported".into());
    }
    let mut stored = Q81Owner([0; 720]);
    stored.0.copy_from_slice(&raw);
    let (summed, shift) = sum_corrected(&stored);
    let (want, original) = q5_cpu_products(&case, &stored, &summed)?;
    let (eq, es) = (rel(&got, &want)?, rel(&got, &original)?);
    let ok = q5_passes(eq, es, shift);
    report_q5_one(&got, (&want, &original), (eq, es, shift), ok);
    Ok(usize::from(!ok))
}
/// A random BF16 bit pattern that is not a NaN (infinities are valid).
fn random_bf16(rng: &mut bench::Mt19937) -> u16 {
    loop {
        let v = (rng.next_u32() & 0xffff) as u16;
        if !(v & 0x7f80 == 0x7f80 && v & 0x7f != 0) {
            return v;
        }
    }
}
/// The gathered rows that differ in any value from the table row they should copy.
fn gathered_row_mismatches(gathered: &[f32], table: &[u16], ids: &[i32]) -> usize {
    let mut rows = 0usize;
    for (r, &id) in ids.iter().enumerate() {
        for d in 0..H {
            if gathered[r * H + d].to_bits() != (table[id as usize * H + d] as u32) << 16 {
                rows += 1;
                break;
            }
        }
    }
    rows
}
pub(super) fn check_bf16<G: ParityGpu>(gpu: &mut G) -> std::result::Result<usize, String> {
    if !gpu.embed_type_supported(30) || gpu.iq_supported(30) || gpu.row_bytes(30, H) != H * 2 {
        report!("bf16 embedding: type support / row bytes wrong\n");
        return Ok(1);
    }
    let mut rng = bench::Mt19937::new(290);
    let mut table = numerical(zeros::<u16>(61 * H))?;
    for v in &mut table {
        *v = random_bf16(&mut rng);
    }
    let ids: Vec<i32> = (0..97).map(|_| (rng.next_u32() % 61) as i32).collect();
    let (gathered, dequant) = gpu.bf16_embedding(&table, &ids)?;
    if gathered.len() != 97 * H || dequant.len() != table.len() {
        return Err("BF16 GPU products extent".into());
    }
    let rows = gathered_row_mismatches(&gathered, &table, &ids);
    let values = dequant.iter().zip(&table).filter(|(f, b)| f.to_bits() != (**b as u32) << 16).count();
    report!(
        "bf16 embedding: %lld gathered rows, %zu differ; dequant of %lld values, %zu differ in any bit\n",
        97i64,
        rows,
        (61 * H) as i64,
        values
    );
    Ok(usize::from(rows != 0 || values != 0))
}
