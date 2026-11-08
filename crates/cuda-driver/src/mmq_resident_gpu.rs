//! New resident/dual-owner transport proof, reusing genuine original-first pins.
use super::*;
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

const SOURCE_SHA: &str = "a0134e0ac281d743089c54b09a3c221e645cc09a0a7a19041822230c3951ed7d";
const UPSTREAM: &str = "3cf03257f219afbe7334045ff7c6a06ac68c627d";
const CASE_FILES: [&str; 7] = [
    "weights.bin",
    "input.f32",
    "reference_q8.bin",
    "reference_streamk.f32",
    "reference_fixed_j64_streamk.f32",
    "reference_tiling.f32",
    "metadata.json",
];
const BUDGET: usize = 32 * 1024 * 1024;
struct Pin {
    bytes: usize,
    sha: String,
}
struct Receipt {
    root: PathBuf,
    files: BTreeMap<String, Pin>,
}

const ROOT_REFERENCE_SHA: &str = "752d9c2c2c77df57455384dedbfb191b524c6c1c5155d7cacf354fa51297e404";
#[test]
#[ignore = "ROOT-only new resident memory transport; actual CUDA"]
fn original_references_resident_chain_gather_dual_native_and_guards_exact() {
    let receipt = reference_receipt();
    let driver = Driver::load().unwrap();
    let c = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let mut w = c.mmq_workspace().unwrap();
    let sms = w.experiment.as_ref().unwrap().sms;
    assert!((1..=256).contains(&sms));
    assert_eq!(w.allocated_bytes(), 2272516 + sms as usize * 32768);
    let baseline = c.allocated_bytes();
    let (owners, words, packed) = prove_owner_formats(&receipt, &c, &mut w, PROOF_FORMATS);
    assert_eq!((words, packed), (217600, 311040));
    prove_gather_chain_abandon(&receipt, &mut w, &owners);
    prove_guards(&receipt, &driver, &c, &mut w);
    close_owners(&receipt, PROOF_FORMATS, owners);
    assert_eq!(c.allocated_bytes(), baseline);
    w.close().unwrap();
    assert_eq!(c.allocated_bytes(), 0);
    assert!(!c.is_poisoned());
    c.close().unwrap();
    prove_small_budget(&driver, sms);
    println!(
        "Resident new transport exact:220160direct+304640chainF32+51200packetwords+14080nativewords,\
         331776direct+269568gatherQ8bytes,21finitechecks,allocated0"
    );
}

// Admission-only alias of two REAL live allocations; never launched or minted.
// Drop restores the second allocation handle even if the tested call panics.
struct LivePacketAlias<'borrow, 'ctx> {
    buffer: &'borrow mut DeviceBuffer<'ctx>,
    original: Option<crate::ffi::BufferHandle>,
}

#[test]
#[ignore = "ROOT-only changed queued finite boundary and bulk Down copy; actual CUDA"]
fn queued_finite_chain_and_bulk_down_packets_exact() {
    let receipt = reference_receipt();
    let data = file(&receipt, 18, 4, "input.f32");
    let gu_raw = file(&receipt, 18, 4, "weights.bin");
    let down_raw = file(&receipt, 20, 4, "weights.bin");
    finite(&data);
    let driver = Driver::load().unwrap();
    let c = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let foreign = driver.device(0).unwrap().create_context(102400).unwrap();
    let gu = c.mmq_weights(MmqFormat::Iq3XxsGateUp, &gu_raw).unwrap();
    let down = c.mmq_weights(MmqFormat::Iq4NlDown, &down_raw).unwrap();
    let (weight_before, down_weight_before) = (owner_bytes(&gu), owner_bytes(&down));
    let mut w = c.mmq_workspace().unwrap();
    check_sms(&w, &receipt);
    let persistent_charge = c.allocated_bytes();
    let base = queued_baseline(&receipt, &c, (&gu, &down), &data);
    assert_eq!(c.allocated_bytes(), persistent_charge);
    queued_chain(&mut w, &base, &data, (&gu, &down), Packets::new(&c, &foreign));
    // End exclusive actual lease before observing next immutable source/weights.
    assert_eq!(c.allocated_bytes(), persistent_charge);
    same(&owner_bytes(&gu), &weight_before, "GU full weight owner unchanged");
    same(&owner_bytes(&down), &down_weight_before, "Down full weight owner unchanged");
    queued_close(&c, foreign, w, (gu, down));
    c.close().unwrap();
    println!(
        "Queued changed seam exact:7680GUhidden+10240Down+153600packetwords;fullQ8;10bulkguards;\
         lateNaNstatus;allocated0"
    );
}

#[path = "mmq_resident_gpu/owner_proof_fn.rs"]
mod owner_proof_fn;
#[allow(unused_imports)]
use owner_proof_fn::*;
#[path = "mmq_resident_gpu/queued_proof_fn.rs"]
mod queued_proof_fn;
#[allow(unused_imports)]
use queued_proof_fn::*;
#[path = "mmq_resident_gpu/digest_fn.rs"]
mod digest_fn;
#[allow(unused_imports)]
use digest_fn::compare;
#[allow(unused_imports)]
use digest_fn::digest;
#[allow(unused_imports)]
use digest_fn::download;
#[allow(unused_imports)]
use digest_fn::encoded;
#[allow(unused_imports)]
use digest_fn::field;
#[allow(unused_imports)]
use digest_fn::file;
#[allow(unused_imports)]
use digest_fn::finite;
#[allow(unused_imports)]
use digest_fn::floats;
#[allow(unused_imports)]
use digest_fn::hex;
#[allow(unused_imports)]
use digest_fn::integer;
#[allow(unused_imports)]
use digest_fn::raw_format;
#[allow(unused_imports)]
use digest_fn::read_regular;
#[allow(unused_imports)]
use digest_fn::same;
#[allow(unused_imports)]
use digest_fn::upload;
#[path = "mmq_resident_gpu/native_owner_fn.rs"]
mod native_owner_fn;
#[allow(unused_imports)]
use native_owner_fn::direct;
#[allow(unused_imports)]
use native_owner_fn::gather;
#[allow(unused_imports)]
use native_owner_fn::native_owner;
#[path = "mmq_resident_gpu/resident_chain.rs"]
mod resident_chain;
#[allow(unused_imports)]
use resident_chain::chain;
#[allow(unused_imports)]
use resident_chain::witness;
#[path = "mmq_resident_gpu/impl_drop_for_livepacketalias.rs"]
mod impl_drop_for_livepacketalias;
