//! Round-by-round transcripts of the speculative controller driven through the fake device (STRA-338 S2).
//!
//! Each scenario runs whole requests against `Fake` and compares the operations the controller issued, the draft
//! plans it asked for and the tokens it emitted with a golden file in `golden/`. The goldens were recorded on the
//! code before the engine extraction (S19..S22) and give those steps a GPU-free identity check: a refactor that
//! changes the order, the number or the arguments of the port calls fails here before it reaches the 5090.
//! Re-record after an intended change with `LELEKA_UPDATE_GOLDEN=1 cargo test -p leleka-engine-qwen35-cuda --lib
//! golden` and review the diff.

use super::super::super::original_spec_adaptive::AdaptiveConfig;
use super::{Fake, OriginalSpecController, SpecConfig, SpecWindow, VOCAB, drive, next, prompt};
use crate::qwen_forward::original_spec_controller::SpecContext;
use std::path::PathBuf;

fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/qwen_forward/original_spec_controller/golden")
        .join(format!("{name}.txt"))
}

/// One operation per line, then the draft plans (window rows, min_p) and the emitted tokens.
fn transcript(e: &Fake, out: &[i32]) -> String {
    let mut text = String::new();
    for op in &e.log {
        text.push_str(op);
        text.push('\n');
    }
    for (rows, min_p) in &e.plans {
        text.push_str(&format!("plan rows={rows} min_p={min_p}\n"));
    }
    text.push_str(&format!("max_end={}\n", e.max_end));
    text.push_str(&format!("output={out:?}\n"));
    text
}

fn check(name: &str, actual: &str) {
    let path = golden_path(name);
    if std::env::var_os("LELEKA_UPDATE_GOLDEN").is_some() {
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("golden {} missing: {e}", path.display()));
    assert_eq!(actual, expected.replace("\r\n", "\n"), "transcript {name} differs from {}", path.display());
}

struct Scenario {
    prompt_len: usize,
    max_new: usize,
    max_t: usize,
    mtp: usize,
    min_p: f32,
    adaptive: bool,
    eos: Vec<i32>,
    max_context: i64,
    bad_draft: Option<usize>,
}

impl Scenario {
    fn new(max_new: usize, max_t: usize, mtp: usize) -> Self {
        Self {
            prompt_len: 8,
            max_new,
            max_t,
            mtp,
            min_p: 0.0,
            adaptive: false,
            eos: vec![],
            max_context: 4096,
            bad_draft: None,
        }
    }

    fn run(&self) -> String {
        let p = prompt(self.prompt_len);
        let mut e = Fake::new(&p[..self.prompt_len - 1]);
        e.bad_draft = self.bad_draft;
        let mut cfg = SpecConfig::new(
            SpecWindow { max_t: self.max_t, mtp_max_t: self.mtp },
            SpecContext::trained(64),
            VOCAB,
            0,
            false,
        )
        .unwrap();
        cfg.max_context = self.max_context;
        if self.adaptive {
            cfg = cfg.with_adaptive(Some(AdaptiveConfig::new(self.max_t, self.max_t - 1)));
        }
        let mut c = OriginalSpecController::new(cfg).unwrap();
        c.begin_request(&p, self.max_new, self.min_p, &self.eos).unwrap();
        let out = drive(&mut c, &mut e, &mut || false).unwrap();
        c.finish_request(&mut e).unwrap();
        transcript(&e, &out)
    }
}

#[test]
fn golden_a_fixed_window_with_a_perfect_drafter() {
    check("fixed_perfect", &Scenario::new(20, 4, 3).run());
}

#[test]
fn golden_a_rejected_draft_commits_only_the_accepted_prefix() {
    let mut s = Scenario::new(20, 4, 3);
    s.bad_draft = Some(1);
    check("fixed_rejected", &s.run());
}

#[test]
fn golden_the_adaptive_window() {
    let mut s = Scenario::new(40, 6, 5);
    s.adaptive = true;
    check("adaptive", &s.run());
}

#[test]
fn golden_an_end_of_sequence_token_stops_the_request() {
    let p = prompt(8);
    let mut x = *p.last().unwrap();
    for _ in 0..6 {
        x = next(x);
    }
    let mut s = Scenario::new(40, 4, 3);
    s.eos = vec![x];
    check("eos", &s.run());
}

#[test]
fn golden_a_window_near_the_end_of_the_context() {
    let mut s = Scenario::new(30, 4, 3);
    s.max_context = 14;
    check("context_end", &s.run());
}
