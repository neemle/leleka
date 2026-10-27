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
fn pinned_single_load_layer0_and_window_boundaries() {
    assert!(
        env::var("LELEKA_STRA169_RUN_COMBINED_BOUNDARIES").is_ok_and(|value| value == "yes"),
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
    let execution = EvaluationExecution::ExperimentalNativeResidentMmq;
    let mut moe = match execution {
        EvaluationExecution::ExperimentalNativeResidentMmq => {
            MoeWeightCache::new_native_mmq(&binding, context.as_ref())
        }
        _ => panic!("native-certified activation policy required"),
    }
    .expect("actual native-certified MoE/MTP device cache unavailable");
    let dense = DenseWeightCache::new(&binding, context.as_ref())
        .expect("actual dense device cache unavailable");
    let numerical_layer0 = catch_unwind(AssertUnwindSafe(|| {
        let mut chunk = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        let report = QwenForward::test_layer0_pair_on_loaded(
            &binding, &mut chunk, &output, &mut kar, &mut moe, &dense,
        );
        drop(chunk);
        report
    }));
    // Both helpers use genuine fresh target owners on the one admitted
    // binding/context/cache. No second source load or CUDA context is created.
    let numerical_window = if matches!(&numerical_layer0, Ok(Ok(_))) {
        Some(catch_unwind(AssertUnwindSafe(|| {
            let mut chunk =
                QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
            let report = QwenForward::test_window_boundaries_on_loaded(
                &binding, &mut chunk, &output, &mut kar, &mut moe, &dense,
            );
            drop(chunk);
            report
        })))
    } else {
        None
    };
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
    // Preserve the phase failure after every teardown attempt; a later
    // cleanup assertion must not obscure its original diagnostic cause.
    let report = match numerical_layer0 {
        Ok(report) => report.expect("same-source layer0 diagnostic refused"),
        Err(primary) => resume_unwind(primary),
    };
    let window = match numerical_window.expect("window proof was not admitted") {
        Ok(report) => report.expect("changed window proof refused"),
        Err(primary) => resume_unwind(primary),
    };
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
    report
        .write_after_cleanup(&required_path("LELEKA_STRA169_LAYER0_DIR"))
        .expect("exclusive bounded layer0 diagnostic write failed");
    window.assert_success_and_print();
    eprintln!(
        "layer0 diagnostic COMPLETE native-first same-four-rows actual-origins checked packed_down shared_scaled final_products raw_words=256080 allocated_bytes=0 unpublished=true mtp=false head=false quality_pass=false speed_claim=false"
    );
}
