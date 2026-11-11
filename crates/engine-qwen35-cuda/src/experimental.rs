//! Operator-side admission of the EXPERIMENTAL Strata modes (Q4_0 / K8V4 / rotated-INT8 KV, keyless V-only KV,
//! KV streaming, control vectors). Pure: validation, program selection, the execution-mode digest and the
//! control-vector file loader. The Linux-only device probe lives in `backend.rs`.
//!
//! Everything is OFF by default: [`ExperimentalConfig::default`] enables nothing and changes nothing (no digest
//! mixing, no probe, no refusal). A mode is only ever reached by naming it in `ExperimentalConfig::opt_in`.
//!
//! STATUS: the closed CUDA programs behind these modes are uncompiled and unpinned (every PTX pin is zero), and
//! the forward pass does not yet consume the experimental cell formats or the control-vector hook, so
//! [`ensure_consumed`] refuses any enabled mode at Load rather than let an opt-in silently do nothing.

use leleka_cuda_driver::experimental::{Mode, OptIn, Program};
use leleka_experimental_ref::{
    cvec::{CvecError, CvecOptions, CvecTables, load_control_vectors},
    layout::{KvFormat, KvRequest, KvSelectionError, QsaShapes, kv_pool_bytes, select_format},
};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// The operator's experimental switches. `Default` is all-off.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExperimentalConfig {
    pub opt_in: OptIn,
    /// `--kv-resident N` cells kept in VRAM; non-zero only with [`Mode::KvStreamed`].
    pub kv_resident: i64,
    /// `--control-vector` files and scales; non-empty only with [`Mode::ControlVectors`].
    pub control_vectors: Vec<(PathBuf, f32)>,
    pub control_vector_options: CvecOptions,
}

impl ExperimentalConfig {
    pub fn is_off(&self) -> bool {
        self.opt_in.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExperimentalError {
    /// The combination or value is wrong (an operator error).
    Invalid(&'static str),
    /// Valid in the Original but not available in this build / on this host.
    Unsupported(&'static str),
}

impl std::fmt::Display for ExperimentalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Invalid(m) | Self::Unsupported(m)) = self;
        f.write_str(m)
    }
}
impl std::error::Error for ExperimentalError {}

/// What an enabled configuration asks the engine to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The KV storage format, when any KV mode (or streaming) is enabled.
    pub format: Option<KvFormat>,
    /// Closed programs the modes need, in probe order.
    pub programs: Vec<Program>,
    pub streamed: bool,
    pub control_vectors: bool,
}

fn selection_error(e: KvSelectionError) -> ExperimentalError {
    ExperimentalError::Invalid(match e {
        KvSelectionError::UnknownFormat => "--kv must be fp16, int8, q4_0 or k8v4",
        KvSelectionError::KeylessRequiresPlainInt8 => {
            "keyless requires INT8, no Hadamard rotation, one GPU stage and no diagnostic dumps"
        }
        KvSelectionError::NegativeResident => "--kv-resident must be >= 0",
        KvSelectionError::K8V4NotStreamable => "--kv k8v4 does not support --kv-resident streaming (yet)",
    })
}

/// The experimental switches an enabled configuration names.
#[derive(Clone, Copy)]
struct Switches {
    q4: bool,
    k8: bool,
    rot: bool,
    keyless: bool,
    streamed: bool,
    cvec: bool,
}

impl Switches {
    fn of(config: &ExperimentalConfig) -> Self {
        let on = |m| config.opt_in.is_enabled(m);
        Self {
            q4: on(Mode::KvQ40),
            k8: on(Mode::KvK8V4),
            rot: on(Mode::KvRotatedInt8),
            keyless: on(Mode::KeylessVOnly),
            streamed: on(Mode::KvStreamed),
            cvec: on(Mode::ControlVectors),
        }
    }
}

/// The exclusions and companion values of the switches.
fn check_switches(sw: Switches, config: &ExperimentalConfig) -> Result<(), ExperimentalError> {
    if sw.q4 && sw.k8 {
        return Err(ExperimentalError::Invalid("kv-q4_0 and kv-k8v4 are exclusive"));
    }
    if sw.rot && (sw.q4 || sw.k8) {
        return Err(ExperimentalError::Invalid(
            "kv-int8-rotated is exclusive with kv-q4_0 and kv-k8v4 (those rotate by themselves)",
        ));
    }
    if sw.streamed != (config.kv_resident > 0) {
        return Err(ExperimentalError::Invalid(
            "kv-streamed needs --kv-resident > 0, and --kv-resident > 0 needs kv-streamed",
        ));
    }
    if sw.cvec == config.control_vectors.is_empty() {
        return Err(ExperimentalError::Invalid(
            "control-vectors needs at least one --control-vector file, and the files need the mode",
        ));
    }
    Ok(())
}

/// The KV format the switches select, `None` when no KV mode (or streaming) is enabled.
fn select_kv(sw: Switches, config: &ExperimentalConfig) -> Result<Option<KvFormat>, ExperimentalError> {
    if !(sw.q4 || sw.k8 || sw.rot || sw.keyless || sw.streamed) {
        return Ok(None);
    }
    let kv = if sw.q4 {
        "q4_0"
    } else if sw.k8 {
        "k8v4"
    } else {
        "int8"
    };
    Ok(Some(
        select_format(&KvRequest {
            kv,
            kv_rot: sw.rot,
            keyless_routing: sw.keyless,
            kv_resident: config.kv_resident,
            gpu_stages: false,
            diagnostic_dumps: false,
        })
        .map_err(selection_error)?,
    ))
}

/// The closed programs the format and switches need, in probe order.
fn needed_programs(format: Option<KvFormat>, sw: Switches) -> Vec<Program> {
    let mut programs = Vec::new();
    let extra = [sw.streamed.then_some(Program::KvStream), sw.cvec.then_some(Program::Cvec)];
    for p in format_programs(format).iter().copied().chain(extra.into_iter().flatten()) {
        if !programs.contains(&p) {
            programs.push(p);
        }
    }
    programs
}

/// The closed programs the KV format needs.
fn format_programs(format: Option<KvFormat>) -> &'static [Program] {
    match format {
        Some(KvFormat::Q4_0) => &[Program::KvQ4, Program::QsaAttn],
        Some(KvFormat::K8V4) => &[Program::KvQ4, Program::KvQ8, Program::QsaAttn],
        Some(KvFormat::Int8Rotated) => &[Program::KvQ4, Program::KvQ8],
        Some(KvFormat::Int8Keyless) => &[Program::Keyless, Program::KvQ8, Program::QsaAttn],
        _ => &[],
    }
}

/// Validate the combination with the Original's own selection rules and derive the plan. `Ok(None)` for the
/// all-off default (and the default must also carry no stray values).
pub fn plan(config: &ExperimentalConfig) -> Result<Option<Plan>, ExperimentalError> {
    if config.is_off() {
        if config.kv_resident != 0 || !config.control_vectors.is_empty() {
            return Err(ExperimentalError::Invalid(
                "--kv-resident / --control-vector need their experimental mode enabled explicitly",
            ));
        }
        return Ok(None);
    }
    let sw = Switches::of(config);
    check_switches(sw, config)?;
    let format = select_kv(sw, config)?;
    let programs = needed_programs(format, sw);
    Ok(Some(Plan { format, programs, streamed: sw.streamed, control_vectors: sw.cvec }))
}

/// Pool bytes of one QSA layer for `pages` pages in the plan's format (`kv_pool_bytes` of `layer.cpp`).
pub fn pool_bytes(plan: &Plan, pages: u64) -> Option<u64> {
    plan.format.map(|f| kv_pool_bytes(f, &QsaShapes::real(), pages))
}

/// The execution-mode digest with the experimental identity mixed in: an experimental mode changes model
/// outputs, so it changes the mode. All-off leaves the digest untouched.
pub fn mode_digest(bound_digest: &str, config: &ExperimentalConfig) -> String {
    if config.is_off() {
        return bound_digest.to_string();
    }
    let mut digest = Sha256::new();
    digest.update(b"leleka-experimental-mode-v1\n");
    digest.update(bound_digest.as_bytes());
    digest.update(b"\n");
    digest.update(config.opt_in.digest_text().as_bytes());
    digest.update(b"\nresident=");
    digest.update(config.kv_resident.to_le_bytes());
    for (path, scale) in &config.control_vectors {
        digest.update(b"\ncvec=");
        digest.update(path.as_os_str().as_encoded_bytes());
        digest.update(scale.to_bits().to_le_bytes());
    }
    let mut result = String::from("sha256:");
    for value in digest.finalize() {
        use std::fmt::Write;
        let _ = write!(result, "{value:02x}");
    }
    result
}

/// Bytes read from one control-vector file at most (a direction per layer: 48 x 2560 x 4 is under 1 MiB).
pub const MAX_CONTROL_VECTOR_FILE_BYTES: u64 = 64 << 20;

/// Read and validate the control-vector files with the Original's loader, so a bad file fails at Load.
pub fn load_control_vector_tables(
    config: &ExperimentalConfig,
    n_layers: i64,
    n_embd: i64,
    hc: i64,
) -> Result<CvecTables, ExperimentalError> {
    use std::io::Read;
    let mut files = Vec::new();
    for (path, scale) in &config.control_vectors {
        let file = std::fs::File::open(path)
            .map_err(|_| ExperimentalError::Invalid("control-vector file cannot be opened"))?;
        let mut bytes = Vec::new();
        file.take(MAX_CONTROL_VECTOR_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| ExperimentalError::Invalid("control-vector file cannot be read"))?;
        if bytes.len() as u64 > MAX_CONTROL_VECTOR_FILE_BYTES {
            return Err(ExperimentalError::Invalid("control-vector file is too large"));
        }
        files.push((path.display().to_string(), bytes, *scale));
    }
    load_control_vectors(&files, n_layers, n_embd, hc, &config.control_vector_options).map_err(|e| match e {
        CvecError::UnsupportedEmbd => ExperimentalError::Unsupported("control vector: unsupported n_embd"),
        _ => ExperimentalError::Invalid("control-vector file or options rejected"),
    })
}

/// Whether the forward pass applies the experimental cell formats and the control-vector hook. Until it does,
/// an enabled mode must not run as if it had taken effect.
pub const FORWARD_CONSUMER_WIRED: bool = false;

pub fn ensure_consumed(plan: &Option<Plan>) -> Result<(), ExperimentalError> {
    match plan {
        Some(_) if !FORWARD_CONSUMER_WIRED => Err(ExperimentalError::Unsupported(
            "experimental modes are admitted but the forward pass does not consume them yet",
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
