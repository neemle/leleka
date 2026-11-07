//! Moved out of the parent module by STRA-338: IN_MAGIC, OUT_MAGIC, IN_HEADER, OUT_HEADER, H, FF ....

#[allow(unused_imports)]
use super::*;

pub(super) const IN_MAGIC: u32 = 0x4942_414B;
pub(super) const OUT_MAGIC: u32 = 0x4F42_414B;
pub(super) const IN_HEADER: usize = 64;
pub(super) const OUT_HEADER: usize = 20;
pub(super) const H: usize = 2560;
pub(super) const FF: usize = 640;
pub(super) const MAX_ROWS: usize = 8;
/// Largest legitimate file of the format is about 2.7 MB; anything above this is refused before any buffer is taken.
pub(super) const MAX_FILE_BYTES: u64 = 16 << 20;
pub(super) const MAX_MANIFEST_BYTES: u64 = 8 << 20;
pub(super) const MAX_CASES: usize = 1024;
pub(super) const TOLERANCE_METRIC: &str = "max_abs_error_over_max_abs_reference";
/// Marker of every schema-required timing field this part does not measure (STRA-318 fills them): a text marker where
/// the schema takes
/// text, the smallest positive double (`5e-324`) where it takes a positive number, 1 where it takes a positive count.
pub(super) const NOT_MEASURED: &str = "NOT_MEASURED (filled by STRA-318, the alternation runner)";
pub(super) const TREES: [&str; 2] = ["avx512", "avx2"];

// ------------------------------------------------------------------------------------------------ formats

/// (ggml id, format, block elements, block bytes, name) as `lib.rs kind()/block()`.
pub(super) const GATE_UP: [(i32, GateUpFormat, usize, usize, &str); 7] = [
    (18, GateUpFormat::Iq3Xxs, 256, 98, "IQ3_XXS"),
    (21, GateUpFormat::Iq3S, 256, 110, "IQ3_S"),
    (22, GateUpFormat::Iq2S, 256, 82, "IQ2_S"),
    (23, GateUpFormat::Iq4Xs, 256, 136, "IQ4_XS"),
    (42, GateUpFormat::Q2_0, 64, 18, "Q2_0"),
    (16, GateUpFormat::Iq2Xxs, 256, 66, "IQ2_XXS"),
    (17, GateUpFormat::Iq2Xs, 256, 74, "IQ2_XS"),
];
pub(super) const DOWN: [(i32, DownFormat, usize, usize, &str); 2] =
    [(20, DownFormat::Iq4Nl, 32, 18, "IQ4_NL"), (42, DownFormat::Q2_0, 64, 18, "Q2_0")];

// ------------------------------------------------------------------------------------------------ errors

/// A refusal of the whole directory: names the file and says why. `incomplete` is the missing-manifest case.
#[derive(Debug)]
pub(super) struct Refusal {
    pub(super) file: String,
    pub(super) reason: String,
    pub(super) incomplete: bool,
}

// ------------------------------------------------------------------------------------------------ JSON (read)

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Json {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

pub(super) struct Parser<'a> {
    pub(super) b: &'a [u8],
    pub(super) at: usize,
}

// ------------------------------------------------------------------------------------------------ KAB1 headers

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct InHeader {
    pub(super) gu: i32,
    pub(super) down: i32,
    pub(super) rows: usize,
    pub(super) gate: usize,
    pub(super) up: usize,
    pub(super) down_bytes: usize,
}

// ------------------------------------------------------------------------------------------------ manifest

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Tolerance {
    pub(super) value: f64,
    pub(super) basis: String,
    pub(super) basis_written_utc: String,
}

#[derive(Debug, Clone)]
pub(super) struct OutRef {
    pub(super) tree: &'static str,
    pub(super) name: String,
    pub(super) sha256: String,
    pub(super) bytes: u64,
}

#[derive(Debug, Clone)]
pub(super) struct CaseEntry {
    pub(super) id: String,
    pub(super) gu: i32,
    pub(super) down: i32,
    pub(super) rows: usize,
    pub(super) in_name: String,
    pub(super) in_sha256: String,
    pub(super) in_bytes: u64,
    pub(super) outs: Vec<OutRef>,
    pub(super) tolerance: Option<Tolerance>,
}

#[derive(Debug, Clone)]
pub(super) struct Provenance {
    pub(super) run_id: String,
    pub(super) engine_strata_pin: String,
    pub(super) compiler_id: String,
    pub(super) compiler_version: String,
    pub(super) target_triple: String,
    pub(super) reference_flags: String,
    pub(super) avx512_ok: Option<bool>,
}

#[derive(Debug)]
pub(super) struct Verified {
    pub(super) dir: PathBuf,
    pub(super) manifest_sha256: String,
    pub(super) provenance: Provenance,
    pub(super) cases: Vec<CaseEntry>,
    pub(super) file_count: usize,
}

pub(super) type FileTable = Vec<(String, String, u64)>;

// ------------------------------------------------------------------------------------------------ file readers

#[derive(Debug)]
pub(super) struct CaseIn {
    pub(super) header: InHeader,
    pub(super) blob: Vec<u8>,
}

// ------------------------------------------------------------------------------------------------ compare

#[derive(Debug, PartialEq)]
pub(super) struct Outcome {
    pub(super) compared: usize,
    pub(super) mismatches: usize,
    pub(super) differing_bits: usize,
    pub(super) max_abs_error: f64,
    pub(super) first_mismatch: Option<(usize, u32, u32)>,
}

pub(super) struct RecordInput<'a> {
    pub(super) record_id: String,
    pub(super) created_utc: String,
    pub(super) run_started_utc: String,
    pub(super) machine_role: String,
    pub(super) cpu_model: String,
    pub(super) os: String,
    pub(super) ours_compiler: String,
    pub(super) ours_version: String,
    pub(super) ours_triple: String,
    pub(super) ours_flags: String,
    pub(super) tree: &'a str,
    pub(super) verified: &'a Verified,
    pub(super) case: &'a CaseEntry,
    pub(super) pin_cpu: usize,
    pub(super) sibling_idle: bool,
    pub(super) outcome: &'a Outcome,
}

pub(super) struct Options {
    pub(super) out: Option<PathBuf>,
    pub(super) pin: usize,
    pub(super) machine_role: Option<String>,
    pub(super) trees: Vec<String>,
    pub(super) tree: Option<String>,
    pub(super) case: Option<String>,
}

// ------------------------------------------------------------------------------------------------ flags (time,
// alternate)

pub(super) struct Flags(pub(super) Vec<(String, String)>);

// ------------------------------------------------------------------------------------------------ clocks and host
// facts

/// The 60 ms slice of `tq_cpu_parity.cpp:461` (`slice_ms = quick ? 40 : 60`), the same value `kab time` uses.
pub(super) const DEFAULT_SLICE_MS: f64 = 60.0;
/// `tq_cpu_parity.cpp:303`: a slice whose calibrated clock moved by more than this fraction is dropped. Copied, not
/// chosen here.
pub(super) const CLOCK_MOVED_FRACTION: f64 = 0.05;
/// An SMT sibling busier than this fraction is not idle (the 5 percent rule of `sibling_idle`).
pub(super) const SIBLING_BUSY_LIMIT: f64 = 0.05;
pub(super) const ALIGN: usize = 4096;
/// Cycles of one step of the calibration chain `x = (x * k) ^ (x >> 17)`: a 64-bit multiply (3 cycles on Intel Skylake
/// to Golden Cove
/// and AMD Zen 1 to 5) then an xor (1 cycle); the shift runs beside the multiply.
pub(super) const CHAIN_STEP_CYCLES: f64 = 4.0;
pub(super) const CLOCK_METHOD: &str =
    "chain of dependent steps x = (x * k) ^ (x >> 17), 4 cycles per step (3 multiply + 1 xor), 1000000 iterations of \
    4 steps, ghz = 4 * 4e6 / (elapsed ns); before and after every slice";

pub(super) struct Llc {
    pub(super) level: u32,
    pub(super) bytes: u64,
    pub(super) source: String,
}

// ------------------------------------------------------------------------------------------------ time (one fresh
// process)

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RegimeSel {
    Both,
    Resident,
    Streamed,
}
