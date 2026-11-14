//! One root-scheduled loaded owner: actual capture2 then original-reference-FIRST
//! combined prefix/QSA/headfree and chunk numeric equivalence, one verification/load.
//! This never proves Stop-only actor publication or long-context performance.
use super::combined_changed_boundary_proof::rig::{
    DEVICE_BUDGET, MOE_REFUSAL, Owners, PinnedTokenizer, bind_pinned, bind_pinned_with_tokenizer, require_opt_in,
};
use super::{Driver, ModelBinding, PathBuf, Rc, Tokenizer};
#[cfg(feature = "preview-path")]
use super::{MoeWeightCache, QwenForward, QwenSession};
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners;
use std::{
    env,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};

use crate::qwen_forward::oracle_capture::Caches;

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).expect("missing operator-owned prefix test path")
}

/// Capture of two tokens on a fresh owner, then the observation cleanup.
fn capture_two<'d>(binding: &ModelBinding, context: &Rc<leleka_cuda_driver::Context<'d>>, owners: &mut Owners<'d>) {
    let mut captured = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
    let caches = Caches { cache: &mut owners.kar, moe: &mut owners.moe, dense: &owners.dense };
    let capture = crate::qwen_forward::oracle_capture::check_on_loaded(
        binding,
        &mut captured,
        &owners.output,
        caches,
        required_path("LELEKA_STRA169_CAPTURE_DIR"),
    );
    let disabled = crate::qwen_forward::oracle_capture::disable(&owners.output);
    capture.expect("actual two-token capture failed");
    disabled.expect("capture observation cleanup failed");
    // Capture's complete target state must not coexist with two full numeric
    // snapshots. Drop this owner before starting reference-FIRST comparison.
    drop(captured);
}

/// The combined prefix comparison on two fresh sessions, dropped before the next phase.
fn combined_prefix<'d>(
    binding: &ModelBinding,
    context: &Rc<leleka_cuda_driver::Context<'d>>,
    owners: &mut Owners<'d>,
    (tokenizer, eos): (&Tokenizer, u32),
) {
    let mut resumed = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
    let mut fresh = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
    let sessions = super::combined_prefix_numeric::PrefixSessions { resumed: &mut resumed, fresh: &mut fresh };
    super::combined_prefix_numeric::check_on_loaded(binding, owners, tokenizer, eos, sessions);
    drop(resumed);
    drop(fresh);
}

/// The three phases of the first proof: capture of two tokens, the combined prefix comparison, the chunk numeric.
fn capture_prefix_and_chunk<'d>(
    binding: &ModelBinding,
    context: &Rc<leleka_cuda_driver::Context<'d>>,
    owners: &mut Owners<'d>,
    tokenizer: (&Tokenizer, u32),
) {
    capture_two(binding, context, owners);
    combined_prefix(binding, context, owners, tokenizer);
    let mut chunk = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
    let o = owners;
    QwenForward::test_chunk_on_loaded(LoadedTargetOwners {
        binding,
        session: &mut chunk,
        output: &o.output,
        kar: &mut o.kar,
        moe: &mut o.moe,
        dense: &o.dense,
    });
    drop(chunk);
}

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_capture_two_combined_reuse_and_chunk_numeric() {
    require_opt_in("LELEKA_STRA169_RUN_SINGLELOAD_PROOF");
    let PinnedTokenizer { binding, inherited, tokenizer, eos } = bind_pinned_with_tokenizer(required_path);
    let driver = Driver::load().expect("prefix CUDA driver load failed");
    let device = driver.device(0).expect("prefix CUDA device0 unavailable");
    let context = Rc::new(device.create_context(DEVICE_BUDGET).expect("bounded prefix Context unavailable"));
    let mut owners = Owners::load(&binding, context.as_ref(), (MoeWeightCache::new, MOE_REFUSAL));
    let numerical = catch_unwind(AssertUnwindSafe(|| {
        capture_prefix_and_chunk(&binding, &context, &mut owners, (&tokenizer, eos));
    }));
    let mut teardown = owners.close(true);
    teardown.close_context(context);
    drop((binding, inherited));
    if let Err(primary) = numerical {
        resume_unwind(primary);
    }
    teardown.assert_clean();
    eprintln!("singleload proof teardown PASS allocated_bytes=0 context_closed=true");
}

// New root-only phase: fresh real target owner; no repeated capture/prefix phases.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_grouped_certified_chunk_numeric() {
    require_opt_in("LELEKA_STRA169_RUN_GROUPED_CHUNK_PROOF");
    let (binding, inherited) = bind_pinned(required_path);
    let driver = Driver::load().expect("prefix CUDA driver load failed");
    let device = driver.device(0).expect("prefix CUDA device0 unavailable");
    let context = Rc::new(device.create_context(DEVICE_BUDGET).expect("bounded prefix Context unavailable"));
    let mut owners = Owners::load(&binding, context.as_ref(), (MoeWeightCache::new, MOE_REFUSAL));
    let numerical = owners.run(&binding, &context, |binding, session, output, kar, moe, dense| {
        QwenForward::test_chunk_on_loaded(LoadedTargetOwners { binding, session, output, kar, moe, dense })
    });
    let mut teardown = owners.close(true);
    teardown.close_context(context);
    drop((binding, inherited));
    if let Err(primary) = numerical {
        resume_unwind(primary);
    }
    teardown.assert_clean();
    eprintln!("grouped certified chunk proof teardown PASS allocated_bytes=0 context_closed=true");
}
