//! Root-only GPU smokes for the closed native_flash_attn / s_gemv_legacy / device_poison programs. Compiled only on
//! Linux x86_64 with `cuda-driver`; ignored by default because they need the compiled PTX, frozen pins and an
//! RTX-class device. Each compares the device with the CPU model of the pure module
//! (`native_flash_attn::reference_head`, `s_gemv_legacy`'s summation-order models and the shim-executed golden
//! fixture, `device_arena::poison_model`).
//!
//! Run (after TODO-ROOT: build the three PTX files and freeze `closed_kernels::PINS`):
//!   cargo test -p leleka-cuda-driver --features cuda-driver -- --ignored closed_gpu
//! Until the pins are frozen every test fails with the typed `Unpinned` refusal, which is the intended state.
use super::closed_kernels::Program;
use super::closed_kernels_gpu::{ClosedKernels, FlashStepBuffers, SGemvBuffers, SGemvDims};
use super::s_gemv_legacy::{self as sg, Codebook, Kernel, SForm};
use super::{Context, DeviceBuffer, Driver, device_arena, native_flash_attn as flash};

struct Rng(u64);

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
                &device_arena::poison_launches((floats * 4) as u64, device_arena::POISON_MAX_BLOCKS)[0],
            );
            for (i, word) in got.chunks_exact(4).enumerate() {
                assert_eq!(u32::from_le_bytes(word.try_into().unwrap()), want[i], "float {i} of {floats}");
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
        let mut worst = 0f64;
        for width in [1usize, 2, 5, 31, 32, 33, 100, 128, 129, 255, 256] {
            for with_mask in [false, true] {
                let case = cases::FlashCase::random(width, with_mask);
                let (status, out) = case.run(&ctx, &gpu);
                assert_eq!(status, flash::STATUS_SUCCESS, "width {width}");
                worst = worst.max(case.worst_error(&out));
            }
        }
        println!("CLOSED native_flash_attn worst relative error {worst:.3e}");
        assert!(worst < 5e-5, "worst relative error {worst}");
        cases::assert_invalid_step_refused(&ctx, &gpu);
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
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
            let mut replay = cases::Replay::new(&ctx, &gpu, case);
            replay.run(case);
            worst = worst.max(replay.worst);
            launches += replay.launches;
        }
        println!("CLOSED s_gemv_legacy launches={launches} worst relative error {worst:.3e}");
        assert!(worst < 1e-4, "worst relative error {worst}");
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}

#[path = "closed_kernels_gpu_smoke/cases.rs"]
mod cases;
#[path = "closed_kernels_gpu_smoke/impl_rng.rs"]
mod impl_rng;
#[allow(unused_imports)]
use impl_rng::download;
#[allow(unused_imports)]
use impl_rng::f16_bits;
#[allow(unused_imports)]
use impl_rng::f32s;
#[allow(unused_imports)]
use impl_rng::json_bytes;
#[allow(unused_imports)]
use impl_rng::json_f32;
#[allow(unused_imports)]
use impl_rng::open;
#[allow(unused_imports)]
use impl_rng::upload;
#[allow(unused_imports)]
use impl_rng::zero_kv;
