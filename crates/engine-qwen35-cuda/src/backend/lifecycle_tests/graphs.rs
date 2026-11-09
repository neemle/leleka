//! The decode graphs under the lifecycle (ledger row Q7, `LELEKA_DECODE_GRAPH_REUSE`): a kept graph set gives the same
//! text as re-recording, costs no recording, and is replaced - never replayed - when anything it was recorded over
//! changed.
use super::*;
use crate::qwen_forward::original_serve_stack::decode_graph_reuse::{Armed, DecodeGraphKey, Why};

/// What recording the graph set costs on the manual clock.
const RECORD_MS: u64 = 90;

impl Rig {
    fn with_graphs(self, enabled: bool) -> Self {
        Self { stack: self.stack.with_graph_reuse(enabled, RECORD_MS), ..self }
    }

    /// Runs `count` requests with different prompts: the text of each, and the decode milliseconds of each.
    fn requests(&mut self, count: usize) -> (Vec<String>, Vec<f64>) {
        let (mut texts, mut decode_ms) = (Vec::new(), Vec::new());
        for i in 0..count {
            let p = prompt_of(300 + 10 * i, i);
            let run = self.run(&p, 12, NO_EOS);
            assert_eq!(run.text, expect(&p, 12), "request {i}");
            texts.push(run.text);
            decode_ms.push(self.stack.last_timing().1);
        }
        (texts, decode_ms)
    }
}

fn rig(enabled: bool) -> Rig {
    Rig::new(Script::default(), false).with_graphs(enabled)
}

#[test]
fn with_the_switch_off_every_request_records_its_graphs() {
    let mut rig = rig(false);
    let (_, decode_ms) = rig.requests(3);
    assert_eq!((rig.stack.graphs().recordings, rig.stack.graphs().reuses), (3, 0));
    assert_eq!(decode_ms, [90.0; 3]);
    assert_eq!(rig.stack.graphs().last, Some(Armed::Recorded(Why::Disabled)));
    assert!(!rig.stack.graphs().is_held());
}

#[test]
fn a_kept_graph_set_gives_the_text_of_re_recording_and_costs_no_recording() {
    let (mut kept, mut fresh) = (rig(true), rig(false));
    let (kept_text, kept_ms) = kept.requests(4);
    let (fresh_text, _) = fresh.requests(4);
    assert_eq!(kept_text, fresh_text, "the same text per request");
    assert_eq!((kept.stack.graphs().recordings, kept.stack.graphs().reuses), (1, 3));
    assert_eq!(kept_ms, [90.0, 0.0, 0.0, 0.0], "only the first request records");
    assert_eq!(kept.dev.digest(), fresh.dev.digest(), "the device ends in the same state");
    assert_eq!(kept.log("graphs"), ["graphs recorded: NothingHeld", "graphs reused", "graphs reused", "graphs reused"]);
}

/// The inputs of the key, by the name `first_difference` gives them.
const INPUTS: [&str; 7] =
    ["max_t", "max_cells", "pcie_mode", "expert tier", "cluster top-k", "weights epoch", "owners epoch"];

/// Changes the named input of the key.
fn change(name: &str, k: &mut DecodeGraphKey) {
    match name {
        "max_t" => k.max_t -= 1,
        "max_cells" => k.max_cells *= 2,
        "pcie_mode" => k.pcie_mode = 2,
        "expert tier" => k.tier = true,
        "cluster top-k" => k.cluster_topk = false,
        "weights epoch" => k.weights_epoch += 1,
        _ => k.owners_epoch += 1,
    }
}

#[test]
fn a_changed_input_of_the_key_forces_a_re_record_and_the_new_set_is_kept_again() {
    for name in INPUTS {
        let mut rig = rig(true);
        rig.requests(1);
        change(name, rig.stack.graph_key());
        let p = prompt_of(333, 7);
        assert_eq!(rig.run(&p, 12, NO_EOS).text, expect(&p, 12), "{name}");
        assert_eq!(rig.stack.graphs().recordings, 2, "{name}");
        assert_eq!(rig.stack.graphs().last, Some(Armed::Recorded(Why::KeyChanged(name))), "{name}");
        rig.run(&prompt_of(344, 8), 12, NO_EOS);
        assert_eq!((rig.stack.graphs().recordings, rig.stack.graphs().reuses), (2, 1), "{name}: kept for the new key");
    }
}

#[test]
fn a_set_that_refuses_to_be_re_armed_is_recorded_again_not_replayed() {
    let mut rig = rig(true);
    rig.stack.graphs().refuse_rearm = true;
    rig.requests(1);
    rig.stack.graphs().refuse_rearm = false;
    let (texts, _) = rig.requests(2);
    assert_eq!(texts.len(), 2);
    assert_eq!(rig.stack.graphs().recordings, 2, "the second request records; the third replays that recording");
    assert_eq!(rig.stack.graphs().reuses, 1);
    assert_eq!(rig.log("graphs")[1], "graphs recorded: RearmRefused");
}

#[test]
fn a_request_that_fails_or_is_cancelled_does_not_keep_its_graphs() {
    let mut rig = Rig::new(Script { fail_round: Some(0), ..Script::default() }, false).with_graphs(true);
    let p = prompt(300);
    assert!(matches!(rig.run(&p, 12, NO_EOS).ended, Ended::Failed(..)));
    assert!(!rig.stack.graphs().is_held());
    let run = rig.run(&p, 12, NO_EOS);
    assert_eq!(run.text, expect(&p, 12));
    assert_eq!(rig.stack.graphs().last, Some(Armed::Recorded(Why::NothingHeld)));
    assert_eq!((rig.stack.graphs().recordings, rig.stack.graphs().reuses), (2, 0));
    assert!(rig.stack.graphs().is_held(), "the clean request keeps its set");
    rig.stack.graphs().invalidate();
    assert!(!rig.stack.graphs().is_held());
}
