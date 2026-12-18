//! How a request ends other than by completing: client cancel, deadline, device error (STRA-338 S15).
use super::{Ended, ErrorCode, HOUR_MS, NO_EOS, Ordering, Rig, Script, expect, failed, prompt};

const SERVE_FAILED: &str = "Original serve request failed";
const DEADLINE: &str = "generation deadline exceeded";

#[test]
fn a_client_cancel_in_the_middle_of_the_decode_ends_cancelled_and_the_next_request_is_served() {
    let mut rig = Rig::new(Script { cancel_in_round: Some(1), ..Script::default() }, false);
    let p = prompt(300);
    let run = rig.run(&p, 40, NO_EOS);
    assert_eq!(run.ended, Ended::Cancelled);
    assert!(run.usage_events.is_empty(), "a cancelled request reports no usage");
    assert!(expect(&p, 40).starts_with(&run.text));
    assert_eq!(rig.log("run t=").len(), 2, "the round that saw the flag was the last");
    assert_eq!(rig.last_line(), "finish completed=true");
    rig.cancel.store(false, Ordering::Release);
    assert_eq!(rig.run(&p, 6, NO_EOS).text, expect(&p, 6));
    assert_eq!(rig.log("reset").len(), 1, "the second request resets what the first left behind");
}

#[test]
fn the_deadline_expiring_between_rounds_fails_the_request_as_unavailable() {
    let mut rig = Rig::new(Script { round_ms: 13 * HOUR_MS, ..Script::default() }, false);
    let p = prompt(300);
    let run = rig.run(&p, 40, NO_EOS);
    assert_eq!(run.ended, failed(ErrorCode::BackendUnavailable, DEADLINE));
    assert!(expect(&p, 40).starts_with(&run.text));
    assert!(run.usage_events.is_empty());
    assert_eq!(rig.log("run t=").len(), 2, "13 h is inside the 24 h limit, 26 h is not");
}

#[test]
fn the_deadline_expiring_between_prompt_chunks_stops_the_prefill_before_the_next_chunk() {
    let mut rig = Rig::new(Script { chunk_ms: 25 * HOUR_MS, ..Script::default() }, false);
    let run = rig.run(&prompt(1500), 10, NO_EOS);
    assert_eq!(run.ended, failed(ErrorCode::BackendUnavailable, DEADLINE));
    assert_eq!(rig.log("chunk").len(), 1);
    assert!(rig.log("run t=").is_empty(), "no decode after a prefill that timed out");
    assert_eq!(rig.last_line(), "finish completed=true");
}

#[test]
fn a_device_error_in_the_prefill_fails_the_request_and_the_next_one_starts_from_a_reset() {
    let mut rig = Rig::new(Script { fail_chunk: Some(1), ..Script::default() }, false);
    let p = prompt(1500);
    let run = rig.run(&p, 10, NO_EOS);
    assert_eq!(run.ended, failed(ErrorCode::BackendUnavailable, SERVE_FAILED));
    assert_eq!(rig.log("chunk").len(), 2, "the first chunk read, the second failed");
    assert!(rig.log("run t=").is_empty());
    assert_eq!(rig.last_line(), "finish completed=false");
    assert_eq!(rig.run(&p, 10, NO_EOS).text, expect(&p, 10));
    assert_eq!(rig.log("reset").len(), 1, "the half-read session was reset");
}

#[test]
fn a_device_error_in_a_round_restores_both_checkpoints_and_the_next_request_is_served() {
    let mut rig = Rig::new(Script { fail_round: Some(1), ..Script::default() }, false);
    let p = prompt(300);
    let run = rig.run(&p, 40, NO_EOS);
    assert_eq!(run.ended, failed(ErrorCode::BackendUnavailable, SERVE_FAILED));
    assert_eq!((rig.log("restore-target").len(), rig.log("restore-draft").len()), (1, 1));
    assert!(expect(&p, 40).starts_with(&run.text));
    assert_eq!(rig.run(&p, 6, NO_EOS).text, expect(&p, 6));
}

// STRA-507: the cancelled round's window had run on the device and nothing was committed for it. Left outstanding,
// the teardown of the device owners closed the verifier by abandoning its graphs, and the bounded drain of that
// abandon poisoned the CUDA context: every later call refused and the worker restarted.
#[test]
fn a_cancelled_round_takes_its_window_back_before_the_request_ends() {
    let mut rig = Rig::new(Script { cancel_in_round: Some(1), ..Script::default() }, false);
    let p = prompt(300);
    let run = rig.run(&p, 40, NO_EOS);
    assert_eq!(run.ended, Ended::Cancelled);
    // drain the round's receipt, restore both checkpoints, take the window back, and only then end the request
    rig.assert_in_order(&[
        "drain-window",
        "restore-target",
        "restore-draft",
        "discard-window",
        "finish completed=true",
    ]);
    assert_eq!(rig.log("discard-window").len(), 1, "the cancelled round is the only one with a window to take back");
    assert_eq!(rig.last_line(), "finish completed=true", "the take-back is not the last thing the request does");
}

// The other half of STRA-507: the fix must not touch a request that was never cancelled. The whole port call
// sequence of one clean request is pinned here, line for line.
#[test]
fn an_uncancelled_request_takes_nothing_back_and_its_port_calls_are_the_same_ones_in_the_same_order() {
    let mut rig = Rig::new(Script::default(), false);
    let p = prompt(300);
    let run = rig.run(&p, 6, NO_EOS);
    assert_eq!(run.text, expect(&p, 6));
    let logged = rig.log("");
    let calls: Vec<&str> = logged.iter().map(String::as_str).collect();
    assert_eq!(
        calls,
        [
            "resume",
            "prefill resume=0",
            "chunk first=0 count=299",
            "graphs recorded: Disabled",
            "run t=1",
            "commit keep=1",
            "draft a=0",
            "wait-commit",
            "drain-window",
            "run t=4",
            "commit keep=4",
            "draft a=3",
            "wait-commit",
            "drain-window",
            "run t=4",
            "commit keep=4",
            "wait-commit",
            "drain-window",
            "finish completed=true",
        ]
    );
    assert!(rig.log("discard-window").is_empty(), "a committed round leaves nothing to take back");
    assert!(rig.log("restore-").is_empty(), "a clean request restores nothing");
}
