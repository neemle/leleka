//! Moved out of the parent module by STRA-338: fn float_reference, fn check_blob, fn check_q5_one, fn check_bf16.

#[allow(unused_imports)]
use super::*;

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
            let (mut g, mut u) = (0.0f64, 0.0f64);
            for i in 0..H {
                g += weights.gate[r * H + i] as f64 * input[t * H + i] as f64;
                u += weights.up[r * H + i] as f64 * input[t * H + i] as f64;
            }
            hidden[r] = (g / (1.0 + (-g).exp()) * u) as f32;
        }
        for r in 0..H {
            let mut value = 0.0f64;
            for i in 0..FF {
                value += weights.down[r * FF + i] as f64 * hidden[i] as f64;
            }
            out[t * H + r] = value as f32;
        }
    }
    Ok(out)
}

pub(super) fn check_blob<G: ParityGpu>(
    f: &NativeFormat,
    blob: &[u8],
    seed: u32,
    label: &str,
    gpu: &mut G,
) -> std::result::Result<usize, String> {
    let weights = numerical(bench::dequantize_expert(f, blob))?;
    let x = numerical(bench::check_inputs(seed, NT, H))?;
    let reference = numerical(float_reference(&weights, &x))?;
    let (cpu, mut failures) = cpu_blob(f, blob, &x, seed)?;
    let mut expert = gpu.prepare_expert(f, blob, &x)?;
    let candidate = (|| {
        gpu.enqueue_expert(&mut expert)?;
        let got = gpu.download_expert(&mut expert)?;
        if got.len() != NT * H {
            return Err("GPU expert output extent".into());
        }
        let was = gpu.old_kernels();
        gpu.set_old_kernels(!was);
        let enqueue = gpu.enqueue_expert(&mut expert);
        gpu.set_old_kernels(was);
        enqueue?;
        let old = gpu.download_expert(&mut expert)?;
        let same = bits(&old, &got)? == 0;
        report!(
            "          gpu decode-once vs per-entry kernels: %s\n",
            if same { c"bitwise equal" } else { c"MISMATCH" }.as_ptr()
        );
        if !same {
            failures += 1;
        }
        let (mut dqerr, mut differ, mut hdiffer) = (0.0f64, 0usize, 0usize);
        for (role, want) in [&weights.gate, &weights.up, &weights.down].iter().enumerate() {
            let (dq, dh) = gpu.dequantize_expert_role(&expert, role)?;
            if dq.len() != FF * H || dh.len() != FF * H {
                return Err("GPU dequant output extent".into());
            }
            // std::max(old, value) preserves old on NaN (not f64::max policy).
            let e = rel(&dq, want)?;
            if dqerr < e {
                dqerr = e;
            }
            differ += bits(&dq, want)?;
            if !cpu::cpu_avx2_ok() {
                return Err("CPU FP16 conversion unsupported".into());
            }
            // SAFETY (to_half below): cpu_avx2_ok() (F16C) checked on the previous line.
            for (v, h) in dq.iter().zip(dh) {
                hdiffer += usize::from(h != unsafe { crate::rust_simd::to_half(*v) });
            }
        }
        let tk: Vec<i32> = (0..FF).map(|r| (FF - 1 - r) as i32).collect();
        let emb = gpu.embed_expert_gate(&expert, &tk)?;
        if emb.len() != FF * H {
            return Err("GPU embedding output extent".into());
        }
        let mut embdiff = 0usize;
        for r in 0..FF {
            embdiff += usize::from(bits(&emb[r * H..(r + 1) * H], &weights.gate[(FF - 1 - r) * H..(FF - r) * H])? != 0);
        }
        report!(
            "          GPU dequant vs ggml to_float: rel %.2e, %zu of %lld values differ in any bit; fp16 of it: %zu differ; embedding rows: %zu of %lld differ\n",
            dqerr,
            differ,
            (3 * FF * H) as i64,
            hdiffer,
            embdiff,
            FF as i64
        );
        if !(dqerr < 1e-6)
            || hdiffer != 0
            || (f.gu == Kind::Q8Zero && f.down == Kind::Q8Zero && (differ != 0 || embdiff != 0))
        {
            failures += 1;
        }
        Ok(got)
    })();
    let close = gpu.release_expert(expert);
    let got = match (candidate, close) {
        (Err(e), _) => return Err(e),
        (Ok(_), Err(e)) => return Err(e),
        (Ok(v), Ok(())) => v,
    };
    let (ec, eg, ecg) = (rel(&cpu, &reference)?, rel(&got, &reference)?, rel(&cpu, &got)?);
    let ok = ec < 3e-2 && eg < 3e-2 && ec.is_finite() && eg.is_finite();
    let label = CString::new(label).map_err(|_| "benchmark label contains NUL")?;
    let gn = name(f.gu);
    let dn = name(f.down);
    report!(
        "%-9s %-8s/%-7s blob %8zu  cpu rel %.2e  gpu rel %.2e  cpu-gpu %.2e  %s\n",
        label.as_ptr(),
        gn.as_ptr(),
        dn.as_ptr(),
        f.bytes,
        ec,
        eg,
        ecg,
        if ok { c"ok" } else { c"FAIL" }.as_ptr()
    );
    Ok(failures + usize::from(!ok))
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
    let mut summed = Q81Owner(stored.0);
    let mut shift = 0.0f64;
    // SAFETY (the half/to_half calls in this loop): cpu_avx2_ok() (F16C) was checked at the top of this function.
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
    let mut want = numerical(zeros::<f32>(64))?;
    let mut original = numerical(zeros::<f32>(64))?;
    let stride = numerical(Kind::Q5One.row_bytes(640))?;
    // SAFETY (dot_raw): `row` is one Q5_1 row (stride = row_bytes(640)); `summed.0`/`stored.0` are 720-byte, 64-aligned Q81Owner = 20 Q8One blocks.
    for r in 0..64 {
        let row = &case.weights[r * stride..(r + 1) * stride];
        unsafe {
            want[r] = crate::rust_ggml::dot_raw(Kind::Q5One, row, 640, &summed.0);
            original[r] = crate::rust_ggml::dot_raw(Kind::Q5One, row, 640, &stored.0);
        }
    }
    let (eq, es) = (rel(&got, &want)?, rel(&got, &original)?);
    let ok = eq < 1e-3 && es > 10.0 * eq && shift > 0.0;
    report!(
        "q5_1 min   row 0: GPU %.6g, ggml-cpu (quantized sum) %.6g, (stored sum) %.6g\n",
        got[0] as f64,
        want[0] as f64,
        original[0] as f64
    );
    report!(
        "q5_1 min   GPU vs ggml-cpu with s = d*sum(q): rel %.2e; vs s = sum(x) (llama.cpp CUDA's): rel %.2e (largest per-block sum shift %.3g)  %s\n",
        eq,
        es,
        shift,
        if ok { c"ok" } else { c"FAIL" }.as_ptr()
    );
    Ok(usize::from(!ok))
}
pub(super) fn check_bf16<G: ParityGpu>(gpu: &mut G) -> std::result::Result<usize, String> {
    if !gpu.embed_type_supported(30) || gpu.iq_supported(30) || gpu.row_bytes(30, H) != H * 2 {
        report!("bf16 embedding: type support / row bytes wrong\n");
        return Ok(1);
    }
    let mut rng = bench::Mt19937::new(290);
    let mut table = numerical(zeros::<u16>(61 * H))?;
    for v in &mut table {
        loop {
            *v = (rng.next_u32() & 0xffff) as u16;
            if !(*v & 0x7f80 == 0x7f80 && *v & 0x7f != 0) {
                break;
            }
        }
    }
    let ids: Vec<i32> = (0..97).map(|_| (rng.next_u32() % 61) as i32).collect();
    let (gathered, dequant) = gpu.bf16_embedding(&table, &ids)?;
    if gathered.len() != 97 * H || dequant.len() != table.len() {
        return Err("BF16 GPU products extent".into());
    }
    let mut rows = 0usize;
    for (r, &id) in ids.iter().enumerate() {
        for d in 0..H {
            if gathered[r * H + d].to_bits() != (table[id as usize * H + d] as u32) << 16 {
                rows += 1;
                break;
            }
        }
    }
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
