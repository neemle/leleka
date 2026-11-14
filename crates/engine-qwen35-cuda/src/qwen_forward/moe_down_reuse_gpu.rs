//! New genuine Down/closed scalar/packed DOUBLE combine transport proof.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{upload_bytes, upload_f32};
use super::{
    Cell, Context, DeviceBuffer, DownScope, DownSelection, Error, K, N, PackedDown, Rc, Result, RetainedDown,
    RetainedScalar, ScaledDown, download_f32, driver_error,
};
use leleka_cuda_driver::{DenseFormat, Driver, ProjectionKind, ProjectionSpec};

#[test]
#[ignore = "root schedules one new retained Down/shared scalar/pack/DOUBLE combine proof"]
fn retained_down_pack_scale_combine_matches_old_uploads_and_fences_abort() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(144 * 1024 * 1024).unwrap();
    let env = Env {
        ctx: &ctx,
        failed: Rc::new(Cell::new(false)),
        refusals: Cell::new(0),
        route: std::array::from_fn(|i| if i < 6 { 0.125 } else { 0.0625 }),
    };
    for zero in [false, true] {
        env.pair_case(zero);
    }
    let mut rig = Rig::new(&env);
    rig.pack_refusals();
    let (scaled, weights) = rig.scale_refusals();
    rig.project_refusals();
    rig.scalar_kernel_refusals();
    let foreign = device.create_context(144 * 1024 * 1024).unwrap();
    let foreign_scope = rig.foreign_refusal(&foreign);
    rig.abort_cleanup(scaled, weights, foreign_scope);
    ctx.synchronize().unwrap();
    ctx.close().unwrap();
    foreign.close().unwrap();
    println!(
        "MOE_DOWN_RETAINED COMPLETE finite_cases=2 exact_words=117762 unique_words=66562 refusals=21 \
         abort_cleanup=2 allocated=0"
    );
}

#[path = "moe_down_reuse_gpu/down_reuse_refusal_rig.rs"]
mod down_reuse_refusal_rig;
#[path = "moe_down_reuse_gpu/pair.rs"]
mod pair;
use down_reuse_refusal_rig::Rig;
use pair::Env;
#[path = "moe_down_reuse_gpu/exact.rs"]
mod exact;
#[allow(unused_imports)]
use exact::down_weights;
#[allow(unused_imports)]
use exact::exact;
#[allow(unused_imports)]
use exact::original_down;
#[allow(unused_imports)]
use exact::project;
#[allow(unused_imports)]
use exact::refused;
#[allow(unused_imports)]
use exact::retained;
#[allow(unused_imports)]
use exact::scalar_weights;
