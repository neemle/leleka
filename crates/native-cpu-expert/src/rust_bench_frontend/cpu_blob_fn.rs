//! Moved out of the parent module by STRA-338: fn cpu_blob.

#[allow(unused_imports)]
use super::*;

pub(super) fn cpu_blob(
    f: &NativeFormat,
    blob: &[u8],
    x: &[f32],
    seed: u32,
) -> std::result::Result<(Vec<f32>, usize), String> {
    let mut failures = 0usize;
    let gn = name(f.gu);
    let dn = name(f.down);
    let mut act: [NativeActivation; NT] = std::array::from_fn(|_| NativeActivation::default());
    let mut hq: [NativeActivation<1024>; NT] = std::array::from_fn(|_| NativeActivation::default());
    let mut ff = numerical(zeros::<f32>(NT * FF))?;
    for k in 0..NT {
        numerical(act[k].quantize(f.gu, &x[k * H..(k + 1) * H]))?;
    }
    numerical(cpu::native_gu_rows(f, blob, &refs(&act), &mut outputs(&mut ff, FF), 0, FF))?;
    if cpu::iq_supported(f.gu) {
        let mut gref = numerical(zeros::<f32>(NT * FF))?;
        numerical(ggml_rows(f.gu, &blob[..f.up_offset], H, &act, &mut gref))?;
        let start = Instant::now();
        for _ in 0..50 {
            for r in 0..FF {
                std::hint::black_box(numerical(dot(f.gu, &blob[r * f.gu_row..(r + 1) * f.gu_row], &act[0], H))?);
                std::hint::black_box(numerical(dot(
                    f.gu,
                    &blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row],
                    &act[0],
                    H,
                ))?);
            }
        }
        let usg = elapsed(start, 50);
        for is512 in [true, false] {
            if is512 && !cpu::cpu_avx512_ok() {
                continue;
            }
            let tag = if is512 { c"avx512" } else { c"avx2" };
            let mut g = numerical(zeros::<f32>(NT * FF))?;
            numerical(cpu::iq_rows(
                f.gu,
                &blob[..f.up_offset],
                H,
                &refs(&act),
                &mut outputs(&mut g, FF),
                0,
                FF,
                is512,
            ))?;
            let rg = rel(&g, &gref)?;
            report!("          %s %s gate rows vs ggml vec_dot: rel %.2e\n", gn.as_ptr(), tag.as_ptr(), rg);
            if rg > 1e-5 {
                report!("          %s %s gate rows MISMATCH (rel %.2e > 1e-5)\n", gn.as_ptr(), tag.as_ptr(), rg);
                failures += 1;
            }
            let a1 = [&act[0]];
            let mut f1 = [&mut ff[..FF]];
            let start = Instant::now();
            for _ in 0..50 {
                numerical(cpu::iq_gu_rows(f, blob, &a1, &mut f1, 0, FF, is512))?;
            }
            let us1 = elapsed(start, 50);
            let aa = [&act[0], &act[1], &act[2]];
            let mut views = outputs(&mut ff, FF);
            let start = Instant::now();
            for _ in 0..50 {
                numerical(cpu::iq_gu_rows(f, blob, &aa, &mut views, 0, FF, is512))?;
            }
            let usn = elapsed(start, 50);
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
    }
    // Original quantizes the ff left by the explicit throughput loops, BEFORE
    // re-running GU for width invariance. Do not quantize hq again afterwards.
    for k in 0..NT {
        numerical(hq[k].quantize(f.down, &ff[k * FF..(k + 1) * FF]))?;
    }
    let mut got = numerical(zeros::<f32>(NT * H))?;
    numerical(cpu::native_down_rows(f, blob, &refs(&hq), &mut outputs(&mut got, H), 0, H))?;
    numerical(cpu::native_gu_rows(f, blob, &refs(&act), &mut outputs(&mut ff, FF), 0, FF))?;
    let (mut gu_diff, mut dn_diff) = (0usize, 0usize);
    let mut one_ff = numerical(zeros::<f32>(FF))?;
    let mut one_out = numerical(zeros::<f32>(H))?;
    for k in 0..NT {
        numerical(cpu::native_gu_rows(f, blob, &[&act[k]], &mut [&mut one_ff], 0, FF))?;
        gu_diff += bits(&one_ff, &ff[k * FF..(k + 1) * FF])?;
        numerical(cpu::native_down_rows(f, blob, &[&hq[k]], &mut [&mut one_out], 0, H))?;
        dn_diff += bits(&one_out, &got[k * H..(k + 1) * H])?;
    }
    report!(
        "          width invariance (1 vs %d tokens): gate/up %zu, down %zu rows differ\n",
        NT as c_int,
        gu_diff,
        dn_diff
    );
    if gu_diff != 0 || dn_diff != 0 {
        failures += 1;
    }
    for role in 0..2 {
        let kind = if role == 0 { f.gu } else { f.down };
        if !cpu::kq_supported(kind) || (role == 0 && kind != Kind::Q4K) {
            continue;
        }
        let (width, rows, stride, w) = if role == 0 {
            (H, FF, f.gu_row, &blob[..f.up_offset])
        } else {
            (FF, H, f.down_row, &blob[f.down_offset..])
        };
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
        let mut reference = numerical(zeros::<f32>(8 * rows))?;
        let mut values = numerical(zeros::<f32>(8 * rows))?;
        numerical(ggml_rows(kind, w, width, &acts, &mut reference))?;
        let mut differ = 0usize;
        for nt in 1..=8 {
            numerical(cpu::kq_rows(
                kind,
                w,
                width,
                &refs(&acts[..nt]),
                &mut outputs(&mut values[..nt * rows], rows),
                0,
                rows,
            ))?;
            for t in 0..nt {
                differ +=
                    usize::from(bits(&values[t * rows..(t + 1) * rows], &reference[t * rows..(t + 1) * rows])? != 0);
            }
        }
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
        let usg = elapsed(start, 30);
        let kn = name(kind);
        let rn = if role == 0 { c"gate" } else { c"down" };
        report!(
            "          %s %s rows, AVX2 multi-token vs ggml vec_dot: %zu of 36 token-sets differ in any bit; 4 tokens one thread %.0f us vs ggml %.0f us (%.2fx)\n",
            kn.as_ptr(),
            rn.as_ptr(),
            differ,
            usk,
            usg,
            usg / usk
        );
        if differ != 0 {
            failures += 1;
        }
    }
    if f.down == Kind::Q2Zero {
        let mut a: [crate::rust_legacy::PlanarActivation; NT] =
            std::array::from_fn(|_| crate::rust_legacy::PlanarActivation::default());
        for k in 0..NT {
            numerical(a[k].quantize_native(&ff[k * FF..(k + 1) * FF]))?;
        }
        let mut alt = numerical(zeros::<f32>(NT * H))?;
        let aa: Vec<_> = a.iter().collect();
        numerical(cpu::q2_rows(&blob[f.down_offset..], FF, &aa, &mut outputs(&mut alt, H), 0, H))?;
        let tag = if cpu::cpu_avx512_ok() { c"AVX-512" } else { c"AVX-2" };
        report!("          q2_0 %s down vs ggml down: rel %.2e\n", tag.as_ptr(), rel(&alt, &got)?);
    }
    if f.down == Kind::Iq4Nl {
        let mut alt = numerical(zeros::<f32>(NT * H))?;
        let mut reference = numerical(zeros::<f32>(NT * H))?;
        numerical(iq4nl_hq(&blob[f.down_offset..], &hq, &mut alt))?;
        numerical(ggml_rows(f.down, &blob[f.down_offset..], FF, &hq, &mut reference))?;
        let rdn = rel(&alt, &reference)?;
        report!("          iq4_nl AVX-2 multi-token down vs ggml down: rel %.2e\n", rdn);
        if rdn > 1e-5 {
            report!("          iq4_nl down MISMATCH (rel %.2e > 1e-5)\n", rdn);
            failures += 1;
        }
        let start = Instant::now();
        for _ in 0..50 {
            numerical(iq4nl_hq(&blob[f.down_offset..], &hq, &mut alt))?;
        }
        let usn = elapsed(start, 50);
        let start = Instant::now();
        for _ in 0..50 {
            numerical(ggml_rows(f.down, &blob[f.down_offset..], FF, &hq, &mut reference))?;
        }
        let usg = elapsed(start, 50);
        report!(
            "          down %d tokens one thread: avx2 %.0f us (%.2f GB/s) vs ggml %.0f us (%.2f GB/s)\n",
            NT as c_int,
            usn,
            (f.bytes - f.down_offset) as f64 / usn / 1e3,
            usg,
            (f.bytes - f.down_offset) as f64 / usg / 1e3
        );
    }
    // Keep the Original type name owner alive through all variadic calls.
    drop(dn);
    Ok((got, failures))
}
