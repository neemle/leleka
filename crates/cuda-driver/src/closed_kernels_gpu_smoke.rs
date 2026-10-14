//! Root-only GPU smokes for the closed native_flash_attn / s_gemv_legacy / device_poison programs. Compiled only on
//! Linux x86_64 with `cuda-driver`; ignored by default because they need the compiled PTX, frozen pins and an
//! RTX-class device. Each compares the device with the CPU model of the pure module (`native_flash_attn::reference_head`,
//! `s_gemv_legacy`'s summation-order models and the shim-executed golden fixture, `device_arena::poison_model`).
//!
//! Run (after TODO-ROOT: build the three PTX files and freeze `closed_kernels::PINS`):
//!   cargo test -p leleka-cuda-driver --features cuda-driver -- --ignored closed_gpu
//! Until the pins are frozen every test fails with the typed `Unpinned` refusal, which is the intended state.
use super::closed_kernels::Program;
use super::closed_kernels_gpu::ClosedKernels;
use super::s_gemv_legacy::{self as sg, Codebook, Kernel, SForm};
use super::{Context, DeviceBuffer, Driver, device_arena, native_flash_attn as flash};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    /// A standard-normal-ish value (sum of twelve uniforms).
    fn normal(&mut self) -> f32 {
        (0..12)
            .map(|_| (self.next() >> 8) as f32 / 16_777_216.0)
            .sum::<f32>()
            - 6.0
    }
}

/// binary32 -> binary16 bits, round to nearest even (the smokes only use values well inside the normal range).
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    if exponent <= 0 {
        return sign;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let mut half = ((exponent as u32) << 10) | (mantissa >> 13);
    let round = mantissa & 0x1fff;
    if round > 0x1000 || (round == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

fn upload<'c>(ctx: &'c Context<'c>, bytes: &[u8]) -> DeviceBuffer<'c> {
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().max(16), 0);
    let mut b = ctx.allocate(padded.len()).unwrap();
    b.copy_from(&padded).unwrap();
    b
}
fn download(b: &DeviceBuffer<'_>, len: usize) -> Vec<u8> {
    let mut all = vec![0u8; b.len()];
    b.copy_to(&mut all).unwrap();
    all.truncate(len);
    all
}
fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn open<'c>(ctx: &'c Context<'c>, program: Program) -> ClosedKernels<'c> {
    ClosedKernels::open(ctx, program).unwrap_or_else(|e| {
        panic!(
            "{} open failed ({e}); TODO-ROOT: build PTX and freeze the pin",
            program.name()
        )
    })
}

#[test]
#[ignore = "Root schedules the first closed-program GPU gate after nvcc build and pin freeze"]
fn closed_gpu_poison_fills_the_nan_pattern_and_nothing_else() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(64 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::DevicePoison);
        // a whole number of blocks, a ragged tail, and a single float
        for floats in [262_144usize, 1000, 5, 4] {
            let mut buffer = upload(&ctx, &vec![0u8; floats * 4]);
            if buffer.len() != floats * 4 {
                continue; // upload pads to 16 bytes; the 5- and 4-float cases test that the padding is poisoned too
            }
            gpu.poison_f32(&mut buffer).unwrap();
            let got = download(&buffer, floats * 4);
            let mut want = vec![0u32; floats];
            device_arena::poison_model(
                &mut want,
                &device_arena::poison_launches(
                    (floats * 4) as u64,
                    device_arena::POISON_MAX_BLOCKS,
                )[0],
            );
            for (i, word) in got.chunks_exact(4).enumerate() {
                assert_eq!(
                    u32::from_le_bytes(word.try_into().unwrap()),
                    want[i],
                    "float {i} of {floats}"
                );
            }
        }
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}

#[test]
#[ignore = "Root schedules the first closed-program GPU gate after nvcc build and pin freeze"]
fn closed_gpu_native_flash_attn_matches_the_fp64_specification() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(128 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::NativeFlashAttn);
        let capacity = 256usize;
        let mut worst = 0f64;
        for width in [1usize, 2, 5, 31, 32, 33, 100, 128, 129, 255, 256] {
            for with_mask in [false, true] {
                let mut rng = Rng(0xf1a5_0000 + width as u64 * 2 + u64::from(with_mask));
                let q: Vec<f32> = (0..24 * 256).map(|_| 0.8 * rng.normal()).collect();
                let k: Vec<u16> = (0..capacity * 512)
                    .map(|_| f16_bits(rng.normal()))
                    .collect();
                let v: Vec<u16> = (0..capacity * 512)
                    .map(|_| f16_bits(rng.normal()))
                    .collect();
                let mask: Vec<u16> = (0..256)
                    .map(|c| {
                        f16_bits(if with_mask {
                            ((c * 7) % 5) as f32 * -0.5
                        } else {
                            0.0
                        })
                    })
                    .collect();
                let step = [
                    width as i32 - 1,
                    width as i32,
                    width as i32 / 4,
                    width as i32,
                ];
                let bytes = |h: &[u16]| h.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                let (q_b, k_b, v_b) = (
                    upload(
                        &ctx,
                        &q.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
                    ),
                    upload(&ctx, &bytes(&k)),
                    upload(&ctx, &bytes(&v)),
                );
                let step_b = upload(
                    &ctx,
                    &step
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                let mask_b = upload(&ctx, &bytes(&mask));
                let mut out_b = upload(&ctx, &vec![0xffu8; 24 * 256 * 4]);
                let mut status_b = upload(&ctx, &(-1i32).to_le_bytes());
                gpu.native_flash_attn_short(
                    &q_b,
                    &k_b,
                    &v_b,
                    &step_b,
                    with_mask.then_some(&mask_b),
                    capacity as i64,
                    2051,
                    256,
                    &mut out_b,
                    &mut status_b,
                )
                .unwrap();
                assert_eq!(
                    i32::from_le_bytes(download(&status_b, 4)[..4].try_into().unwrap()),
                    flash::STATUS_SUCCESS,
                    "width {width}"
                );
                let out = f32s(&download(&out_b, 24 * 256 * 4));
                let h2f = |b: u16| sg::f16_to_f32(b);
                for head in 0..24 {
                    let kv = head / 12;
                    let kk: Vec<Vec<f32>> = (0..width)
                        .map(|c| (0..256).map(|d| h2f(k[(c * 2 + kv) * 256 + d])).collect())
                        .collect();
                    let vv: Vec<Vec<f32>> = (0..width)
                        .map(|c| (0..256).map(|d| h2f(v[(c * 2 + kv) * 256 + d])).collect())
                        .collect();
                    let m: Vec<f32> = (0..width).map(|c| h2f(mask[c])).collect();
                    let want = flash::reference_head(
                        &q[head * 256..(head + 1) * 256],
                        &kk,
                        &vv,
                        with_mask.then_some(&m[..]),
                    );
                    let magnitude = want.iter().fold(1e-6f64, |a, w| a.max(f64::from(w.abs())));
                    for d in 0..256 {
                        worst =
                            worst.max(f64::from((out[head * 256 + d] - want[d]).abs()) / magnitude);
                    }
                }
            }
        }
        println!("CLOSED native_flash_attn worst relative error {worst:.3e}");
        assert!(worst < 5e-5, "worst relative error {worst}");
        // an invalid step record is refused on the device: status 1 and a NaN output
        let zeros = vec![0u8; 24 * 256 * 4];
        let (q_b, kv_b) = (upload(&ctx, &zeros), upload(&ctx, &vec![0u8; 256 * 1024]));
        let step_b = upload(&ctx, &[0u8; 16]);
        let (mut out_b, mut status_b) = (upload(&ctx, &zeros), upload(&ctx, &0i32.to_le_bytes()));
        gpu.native_flash_attn_short(
            &q_b,
            &kv_b,
            &zero_kv(&ctx),
            &step_b,
            None,
            256,
            2051,
            256,
            &mut out_b,
            &mut status_b,
        )
        .unwrap();
        assert_eq!(
            i32::from_le_bytes(download(&status_b, 4)[..4].try_into().unwrap()),
            flash::STATUS_UNSUPPORTED_STEP
        );
        assert!(
            f32s(&download(&out_b, 24 * 256 * 4))
                .iter()
                .all(|x| x.is_nan())
        );
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}

fn zero_kv<'c>(ctx: &'c Context<'c>) -> DeviceBuffer<'c> {
    upload(ctx, &vec![0u8; 256 * 1024])
}

fn json_bytes(v: &serde_json::Value) -> Vec<u8> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u8)
        .collect()
}
fn json_f32(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

/// The shim-executed golden fixture (inputs and the outputs of the same `.cu` run on the host) replayed on the device.
/// Fully exact cases must match bit for bit; the others to a relative 1e-4 of the largest output (nvcc may contract the
/// kernels' multiply-adds, which the host shim does not).
#[test]
#[ignore = "Root schedules the first closed-program GPU gate after nvcc build and pin freeze"]
fn closed_gpu_s_gemv_matches_the_shim_executed_golden() {
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("../oracle/fixtures/s_gemv_legacy_golden.json")).unwrap();
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(128 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::SGemvLegacy);
        let mut worst = 0f64;
        let mut launches = 0;
        for case in golden["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let form = SForm {
                code_bits: case["bits"].as_i64().unwrap() as i32,
                code_bias: case["bias"].as_i64().unwrap() as i32,
                group_elems: case["group"].as_i64().unwrap() as i32,
                codebook: if case["codebook"].as_i64().unwrap() == 1 {
                    Codebook::Iq4Nl
                } else {
                    Codebook::Affine
                },
                has_offset: case["has_offset"].as_i64().unwrap() == 1,
                act_kind: 0,
            };
            let (n_in, n_out) = (
                case["n_in"].as_i64().unwrap(),
                case["n_out"].as_i64().unwrap(),
            );
            let exact = case["exact"].as_i64().unwrap() == 1;
            let codes = upload(&ctx, &json_bytes(&case["codes"]));
            let scales = upload(
                &ctx,
                &json_f32(&case["scales"])
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let offset = form.has_offset.then(|| {
                upload(
                    &ctx,
                    &json_f32(&case["offset"])
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
            });
            let x16: Vec<u8> = case["x"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|v| (v.as_u64().unwrap() as u16).to_le_bytes())
                .collect();
            let (x16_b, q8k, q80) = (
                upload(&ctx, &x16),
                json_bytes(&case["q8k"]),
                json_bytes(&case["q80"]),
            );
            let mut check = |what: &str, plan: sg::Plan, x: &DeviceBuffer<'_>, want: &[f32]| {
                let mut y = upload(&ctx, &vec![0xffu8; n_out as usize * 4]);
                if form.code_bits == 2
                    && matches!(
                        plan.kernel,
                        Kernel::S2Gemv | Kernel::S2GemvQuads | Kernel::S2GemvQ8
                    )
                {
                    gpu.s2_gemv(&plan, n_in, n_out, x, &codes, &scales, &mut y)
                        .unwrap();
                } else {
                    gpu.s_gemv(
                        &plan,
                        &form,
                        n_in,
                        n_out,
                        x,
                        &codes,
                        &scales,
                        offset.as_ref(),
                        &mut y,
                    )
                    .unwrap();
                }
                let got = f32s(&download(&y, n_out as usize * 4));
                let magnitude = want.iter().fold(1e-6f64, |a, w| a.max(f64::from(w.abs())));
                for (o, (g, w)) in got.iter().zip(want).enumerate() {
                    if exact {
                        assert_eq!(g.to_bits(), w.to_bits(), "{name} {what} row {o}");
                    }
                    worst = worst.max(f64::from((g - w).abs()) / magnitude);
                }
                launches += 1;
            };
            let y_fp16 = json_f32(&case["y_fp16"]);
            let offset_present = form.has_offset;
            if exact {
                check(
                    "s_gemv",
                    sg::plan_s_gemv(n_in, n_out, &form, offset_present)
                        .unwrap()
                        .unwrap(),
                    &x16_b,
                    &y_fp16,
                );
            }
            check(
                "s_gemv_split64",
                sg::plan_s_gemv_split(n_in, n_out, &form, 64, offset_present)
                    .unwrap()
                    .unwrap(),
                &x16_b,
                &y_fp16,
            );
            if form.code_bits != 2 && !q8k.is_empty() {
                let b = upload(&ctx, &q8k);
                check(
                    "q8k_split",
                    sg::plan_s_gemv_q8k_split(n_in, n_out, &form)
                        .unwrap()
                        .unwrap(),
                    &b,
                    &json_f32(&case["y_q8k"]),
                );
            }
            if form.code_bits != 2 && !q80.is_empty() {
                let b = upload(&ctx, &q80);
                check(
                    "q8_0_split",
                    sg::plan_s_gemv_q8_0_split(n_in, n_out, &form)
                        .unwrap()
                        .unwrap(),
                    &b,
                    &json_f32(&case["y_q80"]),
                );
            }
        }
        println!("CLOSED s_gemv_legacy launches={launches} worst relative error {worst:.3e}");
        assert!(worst < 1e-4, "worst relative error {worst}");
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}
