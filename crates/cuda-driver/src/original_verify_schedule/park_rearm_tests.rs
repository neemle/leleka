//! Unit tests of `park` and `rearm` on a verifier that holds no device state (`unopened`): the preconditions, the
//! order of refusals and the counters a re-arm restores. What touches the device (the bank, the images) is checked by
//! the identity job.
use super::*;
use crate::original_gpu_schedule::resources;

/// Resources that are never used: `unopened` verifiers hold no graph.
struct NoResources;
impl resources::Sealed for NoResources {}
impl OriginalGraphResources for NoResources {
    fn validate_context(&self, _: &Context<'_>) -> Result<()> {
        Err(Error::ContextPoisoned)
    }
}
impl<'ctx> OriginalVerifyGraphResources<'ctx> for NoResources {
    fn verifier_qsa(&self) -> &crate::OriginalVerifyQsaJournal<'ctx> {
        unreachable!("an unopened verifier holds no graph")
    }
    fn verifier_journal(&self) -> &OriginalVerifyGdnJournal<'ctx> {
        unreachable!("an unopened verifier holds no graph")
    }
}
impl<'ctx> OriginalNativeHeadGraphResources<'ctx> for NoResources {
    fn native_head_rows(&self) -> Result<&crate::OriginalNativeHeadRows<'ctx>> {
        Err(Error::ContextPoisoned)
    }
    fn native_head_rows_mut(&mut self) -> Result<&mut crate::OriginalNativeHeadRows<'ctx>> {
        Err(Error::ContextPoisoned)
    }
}

type Bare = OriginalVerifier<'static, NoResources>;
/// A name and the change that makes a verifier unfit to be re-armed.
type Refusal = (&'static str, fn(&mut Bare));

const STATE_WORDS: usize = 128 * 48 * 128;
const HISTORY_WORDS: usize = 10240 * 3;

/// A verifier mid-way through a request: counters up, a completed window remembered.
fn busy() -> Bare {
    let mut verifier = Bare::unopened();
    verifier.windows = 7;
    verifier.commits = 6;
    verifier.completed_generation = Some(12);
    verifier.completed_ids = [3; 8];
    verifier
}

fn counters(v: &Bare) -> (u64, u64, Option<u64>, [i32; 8]) {
    (v.windows, v.commits, v.completed_generation, v.completed_ids)
}

fn seeded<R>(use_seed: impl FnOnce(OriginalVerifyRearm<'_>) -> R) -> R {
    let (state, history, ple) = (vec![0.0f32; STATE_WORDS], vec![0.0f32; HISTORY_WORDS], vec![0.0f32; 9 * 10240]);
    let (states, histories) = ([state.as_slice(); 36], [history.as_slice(); 36]);
    use_seed(OriginalVerifyRearm { gdn_states: &states, gdn_histories: &histories, ple_history: &ple })
}

#[test]
fn the_counters_of_a_fresh_verifier_come_back() {
    let mut verifier = busy();
    verifier.profile.add_window(&vec![1u64; profile_stamp_words(48)], 48, |layer| layer % 4 == 3);
    assert_eq!(verifier.profile.windows(), 1);
    verifier.reset_run_counters();
    let fresh = Bare::unopened();
    assert_eq!(counters(&verifier), counters(&fresh));
    assert_eq!(counters(&verifier), (0, 0, None, [0; 8]));
    assert_eq!(verifier.profile.windows(), 0);
    assert!(verifier.profile_report().is_empty());
}

#[test]
fn a_verifier_that_is_not_parked_or_is_unusable_refuses_to_rearm_and_keeps_its_counters() {
    let flags: [Refusal; 5] = [
        ("failed", |v| v.failed = true),
        ("released", |v| v.released = true),
        ("window outstanding", |v| v.active = true),
        ("completed window not settled", |v| v.window_ready = true),
        ("commit pending", |v| v.commit_pending = true),
    ];
    for (what, set) in flags {
        let mut verifier = busy();
        set(&mut verifier);
        let failed_before = verifier.failed;
        assert_eq!(seeded(|seed| verifier.rearm(seed)), Err(Error::InvalidQwenShape), "{what}");
        assert_eq!(counters(&verifier), counters(&busy()), "{what}: nothing was reset");
        assert_eq!(verifier.failed, failed_before, "{what}: a refused precondition does not fail the verifier");
        // a failed or active verifier is dropped through its abort path, which needs no device here
        verifier.failed = true;
    }
}

#[test]
fn a_verifier_without_a_recording_cannot_be_rearmed_and_is_not_marked_failed() {
    let mut verifier = busy();
    assert_eq!(seeded(|seed| verifier.rearm(seed)), Err(Error::ContextPoisoned));
    assert!(!verifier.failed);
    assert_eq!(counters(&verifier), counters(&busy()));
}

#[test]
fn a_seed_of_the_wrong_shape_is_refused_before_anything_else() {
    let mut verifier = busy();
    let (state, history) = (vec![0.0f32; STATE_WORDS], vec![0.0f32; HISTORY_WORDS]);
    let short_ple = vec![0.0f32; 9 * 10240 - 1];
    let (states, histories) = ([state.as_slice(); 36], [history.as_slice(); 36]);
    let seed = OriginalVerifyRearm { gdn_states: &states, gdn_histories: &histories, ple_history: &short_ple };
    // even a failed verifier answers the shape first: the seed is checked before the state of the verifier
    verifier.failed = true;
    assert_eq!(verifier.rearm(seed), Err(Error::InvalidQwenShape));
    assert_eq!(counters(&verifier), counters(&busy()));
}

#[test]
fn park_refuses_a_verifier_with_a_window_outstanding_or_one_that_failed() {
    let flags: [fn(&mut Bare); 4] =
        [|v| v.failed = true, |v| v.released = true, |v| v.active = true, |v| v.window_ready = true];
    for set in flags {
        let mut verifier = Bare::unopened();
        set(&mut verifier);
        assert_eq!(verifier.park(), Err(Error::InvalidQwenShape));
        verifier.failed = true;
    }
}

#[test]
fn parking_an_idle_verifier_with_nothing_pending_is_a_no_op() {
    let mut verifier = Bare::unopened();
    assert_eq!(verifier.park(), Ok(()));
    assert!(!verifier.failed);
}
