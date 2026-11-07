//! Moved out of the parent module by STRA-338: TimeArgs, TIME_FLAGS, Arena, Timed, Slice, Numbered ....

#[allow(unused_imports)]
use super::*;

#[derive(Debug)]
pub(super) struct TimeArgs {
    pub(super) dir: PathBuf,
    pub(super) case: String,
    pub(super) slices: usize,
    pub(super) pin: usize,
    pub(super) out: PathBuf,
    pub(super) slice_ms: f64,
    pub(super) regime: RegimeSel,
    pub(super) llc_bytes: Option<u64>,
}

pub(super) const TIME_FLAGS: [&str; 8] = ["run-dir", "case", "slices", "pin", "out", "slice-ms", "regime", "llc-bytes"];

/// A buffer whose usable part starts on a 4096-byte boundary.
pub(super) struct Arena<T> {
    pub(super) buf: Vec<T>,
    pub(super) off: usize,
}

/// The timed call: one group of one expert through the crate's public pool, exactly as `compute_case` does it.
pub(super) struct Timed<'a> {
    pub(super) pool: DirectCpuPool,
    pub(super) gu: GateUpFormat,
    pub(super) down: DownFormat,
    pub(super) header: InHeader,
    pub(super) pairs: Vec<(usize, usize)>,
    pub(super) tokens: &'a [f32],
    pub(super) out: Vec<f32>,
}

pub(super) struct Slice {
    pub(super) calls: u64,
    pub(super) wall_ns: u64,
    pub(super) ns_per_call: f64,
    pub(super) ghz_before: f64,
    pub(super) ghz_after: f64,
    pub(super) cycles_per_call: f64,
    pub(super) moved: bool,
}

/// Slices with their index within the regime.
pub(super) type Numbered = Vec<(usize, Slice)>;

pub(super) struct RegimeRun {
    pub(super) json: String,
    pub(super) kept: usize,
    pub(super) ok: bool,
}

pub(super) struct RegimeSpec<'a> {
    pub(super) label: &'a str,
    pub(super) copies: Vec<&'a [u8]>,
    pub(super) expert_bytes: usize,
    pub(super) stride: usize,
    pub(super) llc: &'a Llc,
    pub(super) slices: usize,
    pub(super) slice_ms: f64,
    pub(super) pin: usize,
    pub(super) selfcheck: bool,
}

// ------------------------------------------------------------------------------------------------ alternate: cells,
// environment, schedule

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Impl {
    Cpp,
    Rust,
}

/// One process of a round: an implementation, a tree and a replicate (`a` is the A/B process, `b` the A/A twin).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) struct Proc {
    pub(super) imp: Impl,
    pub(super) tree: &'static str,
    pub(super) rep: char,
}

pub(super) const SCHEDULE_MAGIC: &str = "# KAB1-alt schedule v1";

// ------------------------------------------------------------------------------------------------ alternate: reading a
// process's JSON

#[derive(Debug, Clone)]
pub(super) struct RegimeStat {
    pub(super) copies_k: usize,
    pub(super) expert_bytes: usize,
    pub(super) llc_bytes: u64,
    pub(super) requested: usize,
    pub(super) dropped: usize,
    pub(super) median_ns: f64,
    pub(super) median_cycles: f64,
    pub(super) ns: Vec<f64>,
    pub(super) cycles: Vec<f64>,
    pub(super) max_drift: f64,
    pub(super) selfcheck: bool,
}

#[derive(Debug, Clone)]
pub(super) struct ProcOut {
    pub(super) proc: Proc,
    pub(super) regimes: BTreeMap<String, RegimeStat>,
    pub(super) ghz_start: f64,
    pub(super) ghz_end: f64,
    /// None: unknown; Some(true): the sibling was idle (or there is none) under the 5 percent rule.
    pub(super) sibling_idle: Option<bool>,
    pub(super) final_unchanged: bool,
    pub(super) output_sha: Option<String>,
    pub(super) tree_text: String,
    pub(super) cpu_model: Option<String>,
}

/// What a process's JSON must say about the run that produced it.
pub(super) struct Expect<'a> {
    pub(super) manifest_sha: &'a str,
    pub(super) input_sha: &'a str,
    pub(super) case: &'a str,
    pub(super) pin: usize,
}

// ------------------------------------------------------------------------------------------------ alternate: round
// records

#[derive(Clone)]
pub(super) struct Tool {
    pub(super) compiler: String,
    pub(super) version: String,
    pub(super) triple: String,
    pub(super) flags: String,
}

pub(super) struct SideStat {
    pub(super) median: f64,
    pub(super) p05: f64,
    pub(super) p95: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Ab,
    AaCpp,
    AaRust,
}

/// Everything a round record needs that does not change within a batch.
pub(super) struct BatchCtx<'a> {
    pub(super) verified: &'a Verified,
    pub(super) case: &'a CaseEntry,
    pub(super) pin: usize,
    pub(super) machine_role: String,
    pub(super) os: String,
    pub(super) cpu_model: String,
    pub(super) started_utc: String,
    pub(super) rust_tool: Tool,
    pub(super) batch: u32,
    /// Equality of our tree against the C++ reference per tree, from the equality phase.
    pub(super) equality: &'a BTreeMap<&'static str, Outcome>,
}

// ------------------------------------------------------------------------------------------------ alternate: the
// runner

pub(super) const ALT_FLAGS: [&str; 13] = [
    "run-dir",
    "case",
    "rounds",
    "batch",
    "pin",
    "schedule",
    "seed",
    "out",
    "slices",
    "slice-ms",
    "llc-bytes",
    "machine-role",
    "kab",
];

#[derive(Debug)]
pub(super) struct AltArgs {
    pub(super) dir: PathBuf,
    pub(super) case: String,
    pub(super) rounds: u32,
    pub(super) batch: u32,
    pub(super) pin: usize,
    pub(super) schedule: PathBuf,
    pub(super) seed: u64,
    pub(super) out: Option<PathBuf>,
    pub(super) slices: usize,
    pub(super) slice_ms: Option<f64>,
    pub(super) llc_bytes: Option<u64>,
    pub(super) machine_role: Option<String>,
    pub(super) kab: Option<PathBuf>,
}
