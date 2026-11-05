//! How a request ends other than by completing: client cancel, deadline, device error (STRA-338 S15).
use super::*;

const SERVE_FAILED: &str = "Original serve request failed";
const DEADLINE: &str = "generation deadline exceeded";

#[test]
fn a_client_cancel_in_the_middle_of_the_decode_ends_cancelled_and_the_next_request_is_served() {
    let mut rig = Rig::new(
        Script {
            cancel_in_round: Some(1),
            ..Script::default()
        },
        false,
    );
    let p = prompt(300);
    let run = rig.run(&p, 40, NO_EOS);
    assert_eq!(run.ended, Ended::Cancelled);
    assert!(
        run.usage_events.is_empty(),
        "a cancelled request reports no usage"
    );
    assert!(expect(&p, 40).starts_with(&run.text));
    assert_eq!(
        rig.log("run t=").len(),
        2,
        "the round that saw the flag was the last"
    );
    assert_eq!(rig.last_line(), "finish completed=true");
    rig.cancel.store(false, Ordering::Release);
    assert_eq!(rig.run(&p, 6, NO_EOS).text, expect(&p, 6));
    assert_eq!(
        rig.log("reset").len(),
        1,
        "the second request resets what the first left behind"
    );
}

#[test]
fn the_deadline_expiring_between_rounds_fails_the_request_as_unavailable() {
    let mut rig = Rig::new(
        Script {
            round_ms: 13 * HOUR_MS,
            ..Script::default()
        },
        false,
    );
    let p = prompt(300);
    let run = rig.run(&p, 40, NO_EOS);
    assert_eq!(run.ended, failed(ErrorCode::BackendUnavailable, DEADLINE));
    assert!(expect(&p, 40).starts_with(&run.text));
    assert!(run.usage_events.is_empty());
    assert_eq!(
        rig.log("run t=").len(),
        2,
        "13 h is inside the 24 h limit, 26 h is not"
    );
}

#[test]
fn the_deadline_expiring_between_prompt_chunks_stops_the_prefill_before_the_next_chunk() {
    let mut rig = Rig::new(
        Script {
            chunk_ms: 25 * HOUR_MS,
            ..Script::default()
        },
        false,
    );
    let run = rig.run(&prompt(1500), 10, NO_EOS);
    assert_eq!(run.ended, failed(ErrorCode::BackendUnavailable, DEADLINE));
    assert_eq!(rig.log("chunk").len(), 1);
    assert!(
        rig.log("run t=").is_empty(),
        "no decode after a prefill that timed out"
    );
    assert_eq!(rig.last_line(), "finish completed=true");
}

#[test]
fn a_device_error_in_the_prefill_fails_the_request_and_the_next_one_starts_from_a_reset() {
    let mut rig = Rig::new(
        Script {
            fail_chunk: Some(1),
            ..Script::default()
        },
        false,
    );
    let p = prompt(1500);
    let run = rig.run(&p, 10, NO_EOS);
    assert_eq!(
        run.ended,
        failed(ErrorCode::BackendUnavailable, SERVE_FAILED)
    );
    assert_eq!(
        rig.log("chunk").len(),
        2,
        "the first chunk read, the second failed"
    );
    assert!(rig.log("run t=").is_empty());
    assert_eq!(rig.last_line(), "finish completed=false");
    assert_eq!(rig.run(&p, 10, NO_EOS).text, expect(&p, 10));
    assert_eq!(rig.log("reset").len(), 1, "the half-read session was reset");
}

#[test]
fn a_device_error_in_a_round_restores_both_checkpoints_and_the_next_request_is_served() {
    let mut rig = Rig::new(
        Script {
            fail_round: Some(1),
            ..Script::default()
        },
        false,
    );
    let p = prompt(300);
    let run = rig.run(&p, 40, NO_EOS);
    assert_eq!(
        run.ended,
        failed(ErrorCode::BackendUnavailable, SERVE_FAILED)
    );
    assert_eq!(
        (
            rig.log("restore-target").len(),
            rig.log("restore-draft").len()
        ),
        (1, 1)
    );
    assert!(expect(&p, 40).starts_with(&run.text));
    assert_eq!(rig.run(&p, 6, NO_EOS).text, expect(&p, 6));
}
