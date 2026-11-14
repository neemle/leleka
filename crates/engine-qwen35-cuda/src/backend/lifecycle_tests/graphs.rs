//! The decode graphs under the lifecycle (ledger row Q7, `LELEKA_DECODE_GRAPH_REUSE`): a kept graph set gives the same
//! text as re-recording, costs no recording, and is replaced - never replayed - when anything it was recorded over
//! changed. These scenarios are the ones the real verify bank (`park` / `rearm`) and the journal's owner loan
//! (`lend` / `take_back`) must pass; docs/experiments/decode-graph-reuse.md lists them.
use super::{Ended, NO_EOS, Rig, Script, ServeDevice, expect, prompt, prompt_of};
use crate::qwen_forward::original_serve_stack::decode_graph_reuse::{Armed, DecodeGraphKey, Why};

/// What recording the graph set costs on the manual clock.
const RECORD_MS: u64 = 90;

impl Rig {
    fn with_graphs(self, enabled: bool) -> Self {
        Self { stack: self.stack.with_graph_reuse(enabled, RECORD_MS), ..self }
    }

    /// One request with its own prompt: its text (checked against the model) and its decode milliseconds.
    fn request(&mut self, i: usize) -> (String, f64) {
        let p = prompt_of(300 + 10 * i, i);
        let run = self.run(&p, 12, NO_EOS);
        assert_eq!(run.text, expect(&p, 12), "request {i}");
        (run.text, self.stack.last_timing().1)
    }

    /// Runs `count` requests with different prompts: the text of each, and the decode milliseconds of each.
    fn requests(&mut self, count: usize) -> (Vec<String>, Vec<f64>) {
        (0..count).map(|i| self.request(i)).unzip()
    }
}

fn rig(enabled: bool) -> Rig {
    Rig::new(Script::default(), false).with_graphs(enabled)
}

#[test]
fn with_the_switch_off_every_request_records_and_releases_like_before() {
    let mut rig = rig(false);
    let (_, decode_ms) = rig.requests(3);
    let graphs = rig.stack.graphs();
    assert_eq!((graphs.recordings, graphs.reuses, graphs.drafter_releases), (3, 0, 3));
    assert_eq!(decode_ms, [90.0; 3]);
    assert_eq!(graphs.last, Some(Armed::Recorded(Why::Disabled)));
    assert!(!graphs.is_held());
}

#[test]
fn a_kept_graph_set_gives_the_text_of_re_recording_and_costs_no_recording() {
    let (mut kept, mut fresh) = (rig(true), rig(false));
    let (kept_text, kept_ms) = kept.requests(4);
    let (fresh_text, _) = fresh.requests(4);
    assert_eq!(kept_text, fresh_text, "the same text per request");
    let graphs = kept.stack.graphs();
    assert_eq!((graphs.recordings, graphs.reuses, graphs.drafter_releases), (1, 3, 0));
    assert_eq!(kept_ms, [90.0, 0.0, 0.0, 0.0], "only the first request records");
    assert_eq!(kept.dev.digest(), fresh.dev.digest(), "the device ends in the same state");
    assert_eq!(kept.log("graphs"), ["graphs recorded: NothingHeld", "graphs reused", "graphs reused", "graphs reused"]);
}

#[test]
fn the_full_cycle_parks_re_arms_and_refuses_the_windows_of_the_request_before() {
    let mut rig = rig(true);
    rig.request(0);
    let first = rig.stack.last_window().expect("request 1 ran windows");
    let parked = rig.stack.graphs().held_bank().expect("request 1 kept its set");
    assert!(parked.parked, "parked at the end of the request");
    assert_eq!((parked.generation, parked.windows > 0), (1, true));
    assert_eq!(rig.stack.kept_accepts(first), Some(true), "its own windows are accepted until the re-arm");
    rig.request(1);
    let rearmed = rig.stack.graphs().held_bank().expect("request 2 kept the set");
    assert_eq!(rearmed.generation, 2, "the re-arm advanced the generation");
    assert_eq!(rig.stack.kept_accepts(first), Some(false), "a window of request 1 is refused");
    let second = rig.stack.last_window().expect("request 2 ran windows");
    assert_eq!(rig.stack.kept_accepts(second), Some(true));
    assert_eq!((rearmed.windows, rearmed.commits, rearmed.flags), (4, 4, 4), "request 2's four rounds, not 4 + 4");
    assert_eq!(parked.windows, 4);
    assert_eq!(rearmed.canonical, rig.dev.digest(), "the canonical image holds request 2's seed");
    assert_ne!(rearmed.canonical, parked.canonical, "and not the image of request 1");
    assert!(rearmed.parked);
    assert_eq!(rig.stack.graphs().recordings, 1);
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
        rig.request(1);
        let graphs = rig.stack.graphs();
        assert_eq!(graphs.recordings, 2, "{name}");
        assert_eq!(graphs.last, Some(Armed::Recorded(Why::KeyChanged(name))), "{name}");
        assert_eq!(graphs.drafter_releases, 1, "{name}: the drafter let go of the retired bank");
        rig.request(2);
        let graphs = rig.stack.graphs();
        assert_eq!((graphs.recordings, graphs.reuses), (2, 1), "{name}: kept for the new key");
    }
}

#[test]
fn owners_that_moved_between_the_requests_retire_the_set_and_none_is_lost() {
    let mut rig = rig(true);
    rig.request(0);
    rig.stack.move_owners();
    rig.request(1);
    let graphs = rig.stack.graphs();
    assert_eq!(graphs.last, Some(Armed::Recorded(Why::OwnersChanged)));
    assert_eq!((graphs.recordings, graphs.drafter_releases), (2, 1));
    rig.request(2);
    assert_eq!(rig.stack.graphs().reuses, 1, "the set recorded over the moved owners is kept");
}

#[test]
fn a_set_that_refuses_to_be_re_armed_is_retired_and_recorded_again_not_replayed() {
    let mut rig = rig(true);
    rig.stack.graphs().refusals.rearm = true;
    rig.request(0);
    rig.stack.graphs().refusals.rearm = false;
    rig.request(1);
    let graphs = rig.stack.graphs();
    assert_eq!(graphs.last, Some(Armed::Recorded(Why::RearmRefused)));
    assert_eq!((graphs.recordings, graphs.reuses, graphs.drafter_releases), (2, 0, 1));
    rig.request(2);
    assert_eq!(rig.stack.graphs().reuses, 1, "the next set re-arms: the owners were not lost by the refusal");
}

#[test]
fn a_set_that_cannot_park_is_not_kept_and_the_owners_go_home() {
    let mut rig = rig(true);
    rig.stack.graphs().refusals.park = true;
    rig.requests(2);
    let graphs = rig.stack.graphs();
    assert_eq!((graphs.recordings, graphs.reuses, graphs.drafter_releases), (2, 0, 2));
    assert_eq!(graphs.last, Some(Armed::Recorded(Why::NothingHeld)));
    assert!(!graphs.is_held());
}

#[test]
fn a_request_that_fails_or_is_cancelled_does_not_keep_its_graphs() {
    let mut rig = Rig::new(Script { fail_round: Some(0), ..Script::default() }, false).with_graphs(true);
    let p = prompt(300);
    assert!(matches!(rig.run(&p, 12, NO_EOS).ended, Ended::Failed(..)));
    assert!(!rig.stack.graphs().is_held());
    assert_eq!(rig.stack.graphs().drafter_releases, 1);
    let run = rig.run(&p, 12, NO_EOS);
    assert_eq!(run.text, expect(&p, 12), "the owners came home from the failed request");
    assert_eq!(rig.stack.graphs().last, Some(Armed::Recorded(Why::NothingHeld)));
    assert_eq!((rig.stack.graphs().recordings, rig.stack.graphs().reuses), (2, 0));
    assert!(rig.stack.graphs().is_held(), "the clean request keeps its set");
    rig.stack.graphs().invalidate();
    assert!(!rig.stack.graphs().is_held());
    assert_eq!(rig.stack.graphs().drafter_releases, 2, "retiring the kept set releases the drafter once");
}
