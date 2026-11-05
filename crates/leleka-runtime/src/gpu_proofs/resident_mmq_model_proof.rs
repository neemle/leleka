//! Private sole new changed-path model gate; actual source identity/load preserved.
use super::*;
use std::{
    env,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};
const DEVICE_BUDGET: usize = 28 * 1024 * 1024 * 1024;
fn required_path(name: &str) -> PathBuf {
    env::var_os(name)
        .map(PathBuf::from)
        .expect("missing operator-owned MMQ proof path")
}
// New root-only phase: fresh real target owner; no repeated capture/prefix phases.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_resident_mmq_model_numeric() {
    assert!(
        env::var("LELEKA_STRA169_RUN_RESIDENT_MMQ_MODEL").is_ok_and(|value| value == "yes"),
        "explicit prefix GPU proof opt-in required"
    );
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid inherited sealed archive descriptor");
    assert!((3..=1048576).contains(&fd));
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned prefix shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned prefix shard1 verification failed");
    let artifact =
        Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned prefix artifact binding failed");
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("pinned inherited sealed KAR admission failed");
    let binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    let driver = Driver::load().expect("prefix CUDA driver load failed");
    let device = driver.device(0).expect("prefix CUDA device0 unavailable");
    let context = Rc::new(
        device
            .create_context(DEVICE_BUDGET)
            .expect("bounded prefix Context unavailable"),
    );
    let output = OutputStage::load(&binding, context.as_ref())
        .expect("resident prefix output head unavailable");
    let mut kar = KarPleCache::new(
        context.as_ref(),
        binding
            .kar_ple_binding()
            .expect("actual KAR binding absent"),
    )
    .expect("actual KAR device cache unavailable");
    let mut moe = MoeWeightCache::new_mmq(&binding, context.as_ref())
        .expect("actual MoE/MTP device cache unavailable");
    let dense = DenseWeightCache::new(&binding, context.as_ref())
        .expect("actual dense device cache unavailable");
    let numerical = catch_unwind(AssertUnwindSafe(|| {
        let mut chunk = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        QwenForward::test_mmq_on_loaded(&binding, &mut chunk, &output, &mut kar, &mut moe, &dense);
        drop(chunk);
    }));
    // Attempt teardown even after a numerical assertion: no new device work,
    // no poison reset, no current live runtime/process is involved.
    let observation_disabled = crate::qwen_forward::oracle_capture::disable(&output);
    let moe_closed = moe.close();
    let dense_closed = dense.close();
    drop(kar);
    drop(output);
    let synchronized = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(context) => Some(context.close()),
        Err(context) => {
            drop(context);
            None
        }
    };
    drop(binding);
    drop(inherited);
    if let Err(primary) = numerical {
        resume_unwind(primary);
    }
    assert!(
        observation_disabled.is_ok(),
        "final capture observation cleanup failed"
    );
    assert!(moe_closed.is_ok(), "prefix MoE/MTP teardown failed");
    assert!(dense_closed.is_ok(), "prefix dense teardown failed");
    assert!(synchronized.is_ok(), "prefix final synchronization failed");
    assert_eq!(allocated, 0, "prefix proof retained owned device buffers");
    assert!(
        matches!(closed, Some(Ok(()))),
        "prefix Context teardown failed"
    );
    eprintln!("resident MMQ model proof teardown PASS allocated_bytes=0 context_closed=true");
}
