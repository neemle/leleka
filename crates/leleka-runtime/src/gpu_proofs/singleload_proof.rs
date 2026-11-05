//! One root-scheduled loaded owner: actual capture2 then original-reference-FIRST
//! combined prefix/QSA/headfree and chunk numeric equivalence, one verification/load.
//! This never proves Stop-only actor publication or long-context performance.
use super::*;
use std::{
    env,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};

const DEVICE_BUDGET: usize = 28 * 1024 * 1024 * 1024;

fn required_path(name: &str) -> PathBuf {
    env::var_os(name)
        .map(PathBuf::from)
        .expect("missing operator-owned prefix test path")
}

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_capture_two_combined_reuse_and_chunk_numeric() {
    assert!(
        env::var("LELEKA_STRA169_RUN_SINGLELOAD_PROOF").is_ok_and(|value| value == "yes"),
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
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .expect("verified prefix tokenizer construction failed");
    let eos = *metadata
        .special_ids
        .get("tokenizer.ggml.eos_token_id")
        .expect("verified prefix EOS absent");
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
    let mut moe = MoeWeightCache::new(&binding, context.as_ref())
        .expect("actual MoE/MTP device cache unavailable");
    let dense = DenseWeightCache::new(&binding, context.as_ref())
        .expect("actual dense device cache unavailable");
    let numerical = catch_unwind(AssertUnwindSafe(|| {
        let mut captured = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        let capture = crate::qwen_forward::oracle_capture::check_on_loaded(
            &binding,
            &mut captured,
            &output,
            &mut kar,
            &mut moe,
            &dense,
            required_path("LELEKA_STRA169_CAPTURE_DIR"),
        );
        let disabled = crate::qwen_forward::oracle_capture::disable(&output);
        capture.expect("actual two-token capture failed");
        disabled.expect("capture observation cleanup failed");
        // Capture's complete target state must not coexist with two full numeric
        // snapshots. Drop this owner before starting reference-FIRST comparison.
        drop(captured);
        let mut resumed = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        let mut fresh = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        super::combined_prefix_numeric::check_on_loaded(
            &binding,
            &output,
            &mut kar,
            &mut moe,
            &dense,
            &tokenizer,
            eos,
            &mut resumed,
            &mut fresh,
        );
        drop(resumed);
        drop(fresh);
        let mut chunk = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        QwenForward::test_chunk_on_loaded(
            &binding, &mut chunk, &output, &mut kar, &mut moe, &dense,
        );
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
    eprintln!("singleload proof teardown PASS allocated_bytes=0 context_closed=true");
}

// New root-only phase: fresh real target owner; no repeated capture/prefix phases.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_grouped_certified_chunk_numeric() {
    assert!(
        env::var("LELEKA_STRA169_RUN_GROUPED_CHUNK_PROOF").is_ok_and(|value| value == "yes"),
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
    let mut moe = MoeWeightCache::new(&binding, context.as_ref())
        .expect("actual MoE/MTP device cache unavailable");
    let dense = DenseWeightCache::new(&binding, context.as_ref())
        .expect("actual dense device cache unavailable");
    let numerical = catch_unwind(AssertUnwindSafe(|| {
        let mut chunk = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        QwenForward::test_chunk_on_loaded(
            &binding, &mut chunk, &output, &mut kar, &mut moe, &dense,
        );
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
    eprintln!("grouped certified chunk proof teardown PASS allocated_bytes=0 context_closed=true");
}
