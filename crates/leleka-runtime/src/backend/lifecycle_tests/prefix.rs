//! The cross-session prefix cache under the lifecycle: reuse, write-back of another session's cells, and what a
//! failed or a cancelled request does to the checkpoints (STRA-338 S15).
use super::*;

/// A cache that holds one session (700 tokens), then another: the buffer no longer holds the first one.
fn rig_after_two_sessions() -> Rig {
    let mut rig = Rig::new(
        Script {
            chunk_ms: 5,
            ..Script::default()
        },
        true,
    );
    assert_eq!(
        done(&rig.run(&prompt(700), 4, NO_EOS))
            .1
            .reused_input_tokens,
        0
    );
    rig.run(&prompt_of(700, 1), 4, NO_EOS);
    rig
}

#[test]
fn a_prefix_hit_resumes_from_the_deepest_grid_point_and_reports_the_reuse() {
    let mut rig = rig_after_two_sessions();
    let (second, chunks_before) = (prompt(800), rig.log("chunk").len());
    let run = rig.run(&second, 8, NO_EOS);
    let (_, usage) = done(&run);
    assert_eq!(
        usage.reused_input_tokens, 512,
        "the deepest checkpoint below the 799 tokens that are read"
    );
    assert_eq!(rig.stack.prefix_hits(), 1);
    assert_eq!(
        rig.log("chunk")[chunks_before..],
        ["chunk first=512 count=256", "chunk first=768 count=31"]
    );
    assert_eq!(run.text, expect(&second, 8));
}

#[test]
fn a_hit_after_another_session_writes_the_cells_back_and_ends_in_the_full_reads_state() {
    let mut rig = rig_after_two_sessions();
    let second = prompt(800);
    rig.run(&second, 8, NO_EOS);
    assert_eq!(
        rig.log("import"),
        ["import 512 blocks=2"],
        "the buffer held the other session's cells"
    );
    let mut fresh = Rig::new(Script::default(), false);
    fresh.run(&second, 8, NO_EOS);
    assert_eq!(
        rig.dev.digest(),
        fresh.dev.digest(),
        "the resumed read ends in exactly the full read's state"
    );
}

#[test]
fn a_cancelled_request_keeps_the_prefix_checkpoints_and_a_failed_one_drops_them() {
    let mut rig = Rig::new(Script::default(), true);
    rig.run(&prompt(700), 4, NO_EOS);
    let kept = rig.stack.prefix_nodes();
    assert!(kept > 0);
    rig.dev.state().script.cancel_in_round = Some(0);
    assert_eq!(
        rig.run(&prompt_of(700, 2), 4, NO_EOS).ended,
        Ended::Cancelled
    );
    assert!(
        rig.stack.prefix_nodes() >= kept,
        "a cancelled request is completed: its checkpoints stay"
    );
    rig.cancel.store(false, Ordering::Release);
    rig.dev.state().script.fail_chunk = Some(1);
    let run = rig.run(&prompt_of(1500, 1), 4, NO_EOS);
    assert_eq!(
        run.ended,
        failed(
            ErrorCode::BackendUnavailable,
            "Original serve request failed"
        )
    );
    assert_eq!(
        rig.stack.prefix_nodes(),
        0,
        "owners in an unknown state: nothing the cache holds can be trusted"
    );
}
