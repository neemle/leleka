//! One root-scheduled real-owner prefix equivalence gate in a disposable copy.
//! This never proves Stop-only actor publication or long-context performance.
use super::combined_changed_boundary_proof::rig::{
    DEVICE_BUDGET, MOE_REFUSAL, Owners, PinnedTokenizer, bind_pinned_with_tokenizer, require_opt_in,
};
use super::{Driver, ModelBinding, PathBuf, Rc, Tokenizer};
#[cfg(feature = "preview-path")]
use super::{MoeWeightCache, QwenSession};
use std::{
    env,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).expect("missing operator-owned prefix test path")
}

/// The combined prefix comparison on the loaded owners and two fresh sessions.
fn check_prefix<'d>(
    binding: &ModelBinding,
    owners: &mut Owners<'d>,
    (tokenizer, eos): (&Tokenizer, u32),
    (resumed, fresh): (&mut QwenSession<'d>, &mut QwenSession<'d>),
) {
    let sessions = super::combined_prefix_numeric::PrefixSessions { resumed, fresh };
    super::combined_prefix_numeric::check_on_loaded(binding, owners, tokenizer, eos, sessions);
}

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_combined_kar_mtp_retained_three_plus_two_matches_full_reference_five() {
    require_opt_in("LELEKA_STRA169_RUN_COMBINED_REUSE");
    let PinnedTokenizer { binding, inherited, tokenizer, eos } = bind_pinned_with_tokenizer(required_path);
    let driver = Driver::load().expect("prefix CUDA driver load failed");
    let device = driver.device(0).expect("prefix CUDA device0 unavailable");
    let context = Rc::new(device.create_context(DEVICE_BUDGET).expect("bounded prefix Context unavailable"));
    let mut owners = Owners::load(&binding, context.as_ref(), (MoeWeightCache::new, MOE_REFUSAL));
    let mut resumed = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
    let mut fresh = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
    let numerical = catch_unwind(AssertUnwindSafe(|| {
        check_prefix(&binding, &mut owners, (&tokenizer, eos), (&mut resumed, &mut fresh));
    }));
    // Attempt teardown even after a numerical assertion: no new device work,
    // no poison reset, no current live runtime/process is involved.
    drop((resumed, fresh));
    let mut teardown = owners.close(false);
    teardown.close_context(context);
    drop((binding, inherited));
    if let Err(primary) = numerical {
        resume_unwind(primary);
    }
    teardown.assert_clean();
    eprintln!("prefix proof teardown PASS allocated_bytes=0 context_closed=true");
}
