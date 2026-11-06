//! New lossless MTP expert transport proof, not an S2 arithmetic requalification.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::super::qsa_index::{allocate, download_bytes, release, upload};
use super::*;
use leleka_cuda_driver::Driver;

const BANK_BYTES: usize = 707_788_800;
const BLOB_BYTES: usize = 1_382_400;
const IDS: [u32; K] = [511, 0, 257, 31, 7, 9, 255, 256, 3, 4];
const ROUTE: [f32; K] = [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625];
struct Original {
    routed_gu: Vec<Box<[f32]>>,
    routed_hidden: Vec<Box<[f32]>>,
    routed: Vec<Box<[f32]>>,
    gate: Box<[f32]>,
    up: Box<[f32]>,
    hidden: Box<[f32]>,
    down: Box<[f32]>,
    scalar: Box<[f32]>,
    scaled: Box<[f32]>,
    combined: Box<[f32]>,
}

#[test]
#[ignore = "root schedules one new original scaled-S2 MTP expert retained transport proof"]
fn retained_mtp_experts_match_original_s2_shared_and_combine_and_clean_abort() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(1024 * 1024 * 1024).unwrap();
    let mut fixture = Fixture::new(&ctx);
    let w = fixture.shared_buffers.each_ref();
    let env = Env { ctx: &ctx, failed: Rc::new(Cell::new(false)), refusals: Cell::new(0), charge: fixture.charge };
    env.pair_cases(&fixture.bank, w);
    let mixed = vec![0.125 / 64.; N];
    env.input_refusals(&fixture.bank, w, &mixed);
    env.malformed_refusals(&fixture.bank, w, &mixed);
    env.corrupt_last_scale((&mut fixture.bank, &mut fixture.bank_bytes), w, &mixed);
    env.corrupt_shared(&fixture.bank, (w, 2), (&mixed, fixture.shared_bytes[2].clone()), (34, 0x7c00u16.to_le_bytes()));
    env.corrupt_shared(&fixture.bank, (w, 3), (&mixed, fixture.shared_bytes[3].clone()), (2, 0x7fc0u16.to_le_bytes()));
    assert!(!env.failed.get());
    private_owner_guards(&ctx, &fixture.bank, w, &mixed, env.failed.clone(), &env.refusals);
    assert_eq!(ctx.allocated_bytes(), fixture.charge);
    env.foreign_and_low(&device, &fixture.bank, w, &mixed);
    let refusals = env.conclude(fixture, &mixed);
    ctx.synchronize().unwrap();
    ctx.close().unwrap();
    println!(
        "MTP_EXPERT_RETAINED COMPLETE finite_cases=2 exact_words=165122 unique_words=108802 refusals={} \
         abort_cleanup=2 allocated=0",
        refusals
    );
}

/// The resident bank and the four shared weights with the host bytes they were uploaded from.
pub(super) struct Fixture<'c> {
    bank_bytes: Vec<u8>,
    bank: DeviceBuffer<'c>,
    shared_bytes: [Vec<u8>; 4],
    shared_buffers: [DeviceBuffer<'c>; 4],
    charge: usize,
}
impl<'c> Fixture<'c> {
    fn new(ctx: &'c Context<'c>) -> Self {
        let bank_bytes = bank_fixture();
        let bank = bytes(ctx, &bank_bytes);
        let shared_bytes =
            [matrix(FF, N, 0x0c00, 0), matrix(FF, N, 0x0c00, 1), matrix(N, FF, 0x1c00, 2), scalar_matrix()];
        let shared_buffers = shared_bytes.each_ref().map(|b| bytes(ctx, b));
        let charge = ctx.allocated_bytes();
        assert_eq!(charge, 713_016_320);
        Self { bank_bytes, bank, shared_bytes, shared_buffers, charge }
    }
}
#[path = "mtp_expert_transport_gpu/phases_fn.rs"]
mod phases_fn;
use phases_fn::Env;
#[path = "mtp_expert_transport_gpu/exact_fn.rs"]
mod exact_fn;
#[allow(unused_imports)]
use exact_fn::bank_fixture;
#[allow(unused_imports)]
use exact_fn::bytes;
#[allow(unused_imports)]
use exact_fn::compare_observed;
#[allow(unused_imports)]
use exact_fn::exact;
#[allow(unused_imports)]
use exact_fn::matrix;
#[allow(unused_imports)]
use exact_fn::original;
#[allow(unused_imports)]
use exact_fn::original_project;
#[allow(unused_imports)]
use exact_fn::refusal;
#[allow(unused_imports)]
use exact_fn::scalar_matrix;
#[allow(unused_imports)]
use exact_fn::unchanged;
#[path = "mtp_expert_transport_gpu/private_owner_guards_fn.rs"]
mod private_owner_guards_fn;
#[allow(unused_imports)]
use private_owner_guards_fn::private_owner_guards;
