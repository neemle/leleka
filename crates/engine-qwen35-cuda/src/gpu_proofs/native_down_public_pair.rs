//! One-load private PUBLIC generation pair; actual owner timings, never HTTP timings.
use super::*;
use serde_json::{Value, json};
use std::{
    env,
    fs::OpenOptions,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};
// EXACT existing daemon pure renderer, Effort::None. No hand-built ChatML.
#[path = "long_public_preflight/long_public_request.rs"]
mod long_public_preflight;
#[path = "../../../../crates/gateway-text/src/prompt.rs"]
#[allow(dead_code)]
mod public_renderer;
// Files, request framing and counters shared with the candidate-only proofs (native_down_candidate_only.rs).
#[path = "native_down_pair_io.rs"]
mod pair_io;
use pair_io::*;
// One actual owner generation, and the run of the pair on the one loaded owner.
#[path = "native_down_public_pair_arm.rs"]
mod pair_arm;
use pair_arm::*;
#[path = "native_down_public_pair_run.rs"]
mod pair_run;

#[test]
#[ignore = "ROOT one-load public paired owner generation; no serving overlap"]
fn pinned_single_load_public_native_vs_native_down_outer256_pair() {
    pair_run::run();
}
