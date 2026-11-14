//! Reference and parity checks of the expert benchmark: an f64 float reference of one expert, the CPU-vs-GPU checks
//! of a blob (dequantizers, old kernels, embedding rows), plus the Q5_1 stored-sum case and the BF16 gather case.

use super::{
    CString, Error, FF, H, Kind, NT, NativeFormat, ParityGpu, Q81Owner, Result, bench, bits, cpu, cpu_blob, name,
    numerical, printf, rel, zeros,
};

type Fail<T> = std::result::Result<T, String>;

pub(super) fn float_reference(weights: &bench::DequantizedExpert, input: &[f32]) -> Result<Vec<f32>> {
    if !reference_shapes_ok(weights, input) {
        return Err(Error::Shape);
    }
    let mut out = zeros::<f32>(NT * H)?;
    for t in 0..NT {
        let hidden = swiglu_hidden(weights, &input[t * H..(t + 1) * H])?;
        project_down(weights, &hidden, &mut out[t * H..(t + 1) * H]);
    }
    Ok(out)
}

fn reference_shapes_ok(weights: &bench::DequantizedExpert, input: &[f32]) -> bool {
    input.len() == NT * H && weights.gate.len() == FF * H && weights.up.len() == FF * H && weights.down.len() == H * FF
}

/// silu(gate . x) * (up . x) per hidden row, accumulated in f64.
fn swiglu_hidden(weights: &bench::DequantizedExpert, x: &[f32]) -> Result<Vec<f32>> {
    let mut hidden = zeros::<f32>(FF)?;
    for r in 0..FF {
        let (mut g, mut u) = (0.0f64, 0.0f64);
        for i in 0..H {
            g += weights.gate[r * H + i] as f64 * x[i] as f64;
            u += weights.up[r * H + i] as f64 * x[i] as f64;
        }
        hidden[r] = (g / (1.0 + (-g).exp()) * u) as f32;
    }
    Ok(hidden)
}

fn project_down(weights: &bench::DequantizedExpert, hidden: &[f32], out: &mut [f32]) {
    for r in 0..H {
        let mut value = 0.0f64;
        for i in 0..FF {
            value += weights.down[r * FF + i] as f64 * hidden[i] as f64;
        }
        out[r] = value as f32;
    }
}

pub(super) fn check_blob<G: ParityGpu>(
    f: &NativeFormat,
    blob: &[u8],
    seed: u32,
    label: &str,
    gpu: &mut G,
) -> Fail<usize> {
    let (weights, x, reference) = blob_inputs(f, blob, seed)?;
    let (cpu, failures) = cpu_blob(f, blob, &x, seed)?;
    let mut expert = gpu.prepare_expert(f, blob, &x)?;
    let candidate = gpu_expert_checks(f, gpu, &mut expert, &weights);
    let close = gpu.release_expert(expert);
    let (got, gpu_failures) = candidate.and_then(|v| close.map(|()| v))?;
    let (errors, ok) = cpu_gpu_errors(&cpu, &got, &reference)?;
    report_blob(f, label, errors, ok)?;
    Ok(failures + gpu_failures + usize::from(!ok))
}

/// ([cpu, gpu, cpu-vs-gpu] relative errors, whether the cpu and gpu ones are finite and within 3e-2).
fn cpu_gpu_errors(cpu: &[f32], got: &[f32], reference: &[f32]) -> Fail<([f64; 3], bool)> {
    let (ec, eg, ecg) = (rel(cpu, reference)?, rel(got, reference)?, rel(cpu, got)?);
    Ok(([ec, eg, ecg], ec < 3e-2 && eg < 3e-2 && ec.is_finite() && eg.is_finite()))
}

fn blob_inputs(f: &NativeFormat, blob: &[u8], seed: u32) -> Fail<(bench::DequantizedExpert, Vec<f32>, Vec<f32>)> {
    let weights = numerical(bench::dequantize_expert(f, blob))?;
    let x = numerical(bench::check_inputs(seed, NT, H))?;
    let reference = numerical(float_reference(&weights, &x))?;
    Ok((weights, x, reference))
}

fn report_blob(f: &NativeFormat, label: &str, errors: [f64; 3], ok: bool) -> Fail<()> {
    let label = CString::new(label).map_err(|_| "benchmark label contains NUL")?;
    let gn = name(f.gu);
    let dn = name(f.down);
    report!(
        "%-9s %-8s/%-7s blob %8zu  cpu rel %.2e  gpu rel %.2e  cpu-gpu %.2e  %s\n",
        label.as_ptr(),
        gn.as_ptr(),
        dn.as_ptr(),
        f.bytes,
        errors[0],
        errors[1],
        errors[2],
        if ok { c"ok" } else { c"FAIL" }.as_ptr()
    );
    Ok(())
}

/// Runs the GPU expert and compares it with the old kernels, the dequantizers and the embedding; the failure count
/// of those comparisons comes with the GPU output.
fn gpu_expert_checks<G: ParityGpu>(
    f: &NativeFormat,
    gpu: &mut G,
    expert: &mut G::Expert,
    weights: &bench::DequantizedExpert,
) -> Fail<(Vec<f32>, usize)> {
    gpu.enqueue_expert(expert)?;
    let got = gpu.download_expert(expert)?;
    if got.len() != NT * H {
        return Err("GPU expert output extent".into());
    }
    let mut failures = old_kernels_check(gpu, expert, &got)?;
    let (dqerr, differ, hdiffer) = dequant_checks(gpu, expert, weights)?;
    let embdiff = embedding_check(gpu, expert, weights)?;
    report!(
        "          GPU dequant vs ggml to_float: rel %.2e, %zu of %lld values differ in any bit; \
         fp16 of it: %zu differ; embedding rows: %zu of %lld differ\n",
        dqerr,
        differ,
        (3 * FF * H) as i64,
        hdiffer,
        embdiff,
        FF as i64
    );
    failures += usize::from(dequant_failed(f, dqerr, differ, hdiffer, embdiff));
    Ok((got, failures))
}

fn dequant_failed(f: &NativeFormat, dqerr: f64, differ: usize, hdiffer: usize, embdiff: usize) -> bool {
    let q8 = f.gu == Kind::Q8Zero && f.down == Kind::Q8Zero;
    !(dqerr < 1e-6) || hdiffer != 0 || (q8 && (differ != 0 || embdiff != 0))
}

/// Runs the other generation of kernels on the same expert; 1 when its output differs from `got` in any bit.
fn old_kernels_check<G: ParityGpu>(gpu: &mut G, expert: &mut G::Expert, got: &[f32]) -> Fail<usize> {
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
    Ok(usize::from(!same))
}

/// (largest relative error, values differing in any bit, fp16 values differing) over gate, up and down.
fn dequant_checks<G: ParityGpu>(
    gpu: &mut G,
    expert: &G::Expert,
    weights: &bench::DequantizedExpert,
) -> Fail<(f64, usize, usize)> {
    let (mut dqerr, mut differ, mut hdiffer) = (0.0f64, 0usize, 0usize);
    for (role, want) in [&weights.gate, &weights.up, &weights.down].iter().enumerate() {
        let (dq, dh) = dequant_role(gpu, expert, role)?;
        // std::max(old, value) preserves old on NaN (not f64::max policy).
        let e = rel(&dq, want)?;
        if dqerr < e {
            dqerr = e;
        }
        differ += bits(&dq, want)?;
        hdiffer += half_differences(&dq, &dh)?;
    }
    Ok((dqerr, differ, hdiffer))
}

fn dequant_role<G: ParityGpu>(gpu: &mut G, expert: &G::Expert, role: usize) -> Fail<(Vec<f32>, Vec<u16>)> {
    let (dq, dh) = gpu.dequantize_expert_role(expert, role)?;
    if dq.len() != FF * H || dh.len() != FF * H {
        return Err("GPU dequant output extent".into());
    }
    Ok((dq, dh))
}

fn half_differences(dq: &[f32], dh: &[u16]) -> Fail<usize> {
    if !cpu::cpu_avx2_ok() {
        return Err("CPU FP16 conversion unsupported".into());
    }
    // SAFETY (to_half below): cpu_avx2_ok() (F16C) checked above.
    Ok(dq.iter().zip(dh).filter(|(v, h)| **h != unsafe { crate::rust_simd::to_half(**v) }).count())
}

/// Embedding rows of the gate tensor in reverse order; the number of rows differing in any bit.
fn embedding_check<G: ParityGpu>(gpu: &mut G, expert: &G::Expert, weights: &bench::DequantizedExpert) -> Fail<usize> {
    let tk: Vec<i32> = (0..FF).map(|r| (FF - 1 - r) as i32).collect();
    let emb = gpu.embed_expert_gate(expert, &tk)?;
    if emb.len() != FF * H {
        return Err("GPU embedding output extent".into());
    }
    let mut embdiff = 0usize;
    for r in 0..FF {
        embdiff += usize::from(bits(&emb[r * H..(r + 1) * H], &weights.gate[(FF - 1 - r) * H..(FF - r) * H])? != 0);
    }
    Ok(embdiff)
}

pub(super) fn check_q5_one<G: ParityGpu>(gpu: &mut G) -> Fail<usize> {
    let case = numerical(bench::q5_one_min_case())?;
    let (got, raw) = gpu.q5_one_min(&case.weights, &case.input)?;
    if got.len() != 64 || raw.len() != 720 {
        return Err("Q5_1 GPU product extent".into());
    }
    let (stored, summed, shift) = q5_sums(&raw)?;
    let (want, original) = q5_dots(&case.weights, &summed, &stored)?;
    let (eq, es, ok) = q5_verdict(&got, &want, &original, shift)?;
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
    Ok(usize::from(!ok))
}

/// Relative errors against the quantized-sum and the stored-sum reference, and whether the first is the small one.
fn q5_verdict(got: &[f32], want: &[f32], original: &[f32], shift: f64) -> Fail<(f64, f64, bool)> {
    let (eq, es) = (rel(got, want)?, rel(got, original)?);
    Ok((eq, es, eq < 1e-3 && es > 10.0 * eq && shift > 0.0))
}

/// The stored Q8_1 blocks, the same with the sum recomputed as d*sum(q), and the largest shift of a block's sum.
fn q5_sums(raw: &[u8]) -> Fail<(Q81Owner, Q81Owner, f64)> {
    if !cpu::cpu_avx2_ok() {
        return Err("Q5_1 CPU unsupported".into());
    }
    let mut stored = Q81Owner([0; 720]);
    stored.0.copy_from_slice(raw);
    let mut summed = Q81Owner(stored.0);
    let mut shift = 0.0f64;
    for b in summed.0.chunks_exact_mut(36) {
        // SAFETY: cpu_avx2_ok() (F16C) was checked at the top of this function.
        let e = unsafe { requantize_block_sum(b) };
        if shift < e {
            shift = e;
        }
    }
    Ok((stored, summed, shift))
}

/// Rewrites the sum `s` of one 36-byte Q8_1 block as d*sum(q) in fp16 and returns how far it moved.
///
/// # Safety
/// F16C must be available (`cpu_avx2_ok()`).
unsafe fn requantize_block_sum(b: &mut [u8]) -> f64 {
    let d = u16::from_le_bytes([b[0], b[1]]);
    let s = u16::from_le_bytes([b[2], b[3]]);
    let sum = b[4..].iter().map(|v| *v as i8 as i32).sum::<i32>();
    // SAFETY: F16C per this function's contract.
    let (dd, ss) = unsafe { (crate::rust_simd::half(d), crate::rust_simd::half(s)) };
    let e = (ss - dd * sum as f32).abs() as f64;
    // SAFETY: F16C per this function's contract.
    b[2..4].copy_from_slice(&unsafe { crate::rust_simd::to_half(dd * sum as f32) }.to_le_bytes());
    e
}

/// The 64 row dots of the Q5_1 weights against the quantized-sum and the stored-sum activation.
fn q5_dots(weights: &[u8], summed: &Q81Owner, stored: &Q81Owner) -> Fail<(Vec<f32>, Vec<f32>)> {
    let mut want = numerical(zeros::<f32>(64))?;
    let mut original = numerical(zeros::<f32>(64))?;
    let stride = numerical(Kind::Q5One.row_bytes(640))?;
    // SAFETY (dot_raw): `row` is one Q5_1 row (stride = row_bytes(640)); `summed.0`/`stored.0` are 720-byte,
    // 64-aligned Q81Owner = 20 Q8One blocks.
    for r in 0..64 {
        let row = &weights[r * stride..(r + 1) * stride];
        unsafe {
            want[r] = crate::rust_ggml::dot_raw(Kind::Q5One, row, 640, &summed.0);
            original[r] = crate::rust_ggml::dot_raw(Kind::Q5One, row, 640, &stored.0);
        }
    }
    Ok((want, original))
}

pub(super) fn check_bf16<G: ParityGpu>(gpu: &mut G) -> Fail<usize> {
    if !bf16_supported(gpu) {
        report!("bf16 embedding: type support / row bytes wrong\n");
        return Ok(1);
    }
    let mut rng = bench::Mt19937::new(290);
    let table = bf16_table(&mut rng)?;
    let ids: Vec<i32> = (0..97).map(|_| (rng.next_u32() % 61) as i32).collect();
    let (gathered, dequant) = bf16_products(gpu, &table, &ids)?;
    let rows = ids.iter().enumerate().filter(|(r, id)| bf16_row_differs(&gathered, &table, *r, **id as usize)).count();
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

fn bf16_supported<G: ParityGpu>(gpu: &G) -> bool {
    gpu.embed_type_supported(30) && !gpu.iq_supported(30) && gpu.row_bytes(30, H) == H * 2
}

/// 61 rows of random bf16 values with every NaN pattern redrawn.
fn bf16_table(rng: &mut bench::Mt19937) -> Fail<Vec<u16>> {
    let mut table = numerical(zeros::<u16>(61 * H))?;
    for v in &mut table {
        loop {
            *v = (rng.next_u32() & 0xffff) as u16;
            if !(*v & 0x7f80 == 0x7f80 && *v & 0x7f != 0) {
                break;
            }
        }
    }
    Ok(table)
}

fn bf16_products<G: ParityGpu>(gpu: &mut G, table: &[u16], ids: &[i32]) -> Fail<(Vec<f32>, Vec<f32>)> {
    let (gathered, dequant) = gpu.bf16_embedding(table, ids)?;
    if gathered.len() != 97 * H || dequant.len() != table.len() {
        return Err("BF16 GPU products extent".into());
    }
    Ok((gathered, dequant))
}

fn bf16_row_differs(gathered: &[f32], table: &[u16], r: usize, id: usize) -> bool {
    (0..H).any(|d| gathered[r * H + d].to_bits() != (table[id * H + d] as u32) << 16)
}
