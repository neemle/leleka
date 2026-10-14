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
        KvSelectionError::K8V4NotStreamable => {
            "--kv k8v4 does not support --kv-resident streaming (yet)"
        }
    })
}

/// Validate the combination with the Original's own selection rules and derive the plan. `Ok(None)` for the
/// all-off default (and the default must also carry no stray values).
pub fn plan(config: &ExperimentalConfig) -> Result<Option<Plan>, ExperimentalError> {
    let on = |m| config.opt_in.is_enabled(m);
    if config.is_off() {
        if config.kv_resident != 0 || !config.control_vectors.is_empty() {
            return Err(ExperimentalError::Invalid(
                "--kv-resident / --control-vector need their experimental mode enabled explicitly",
            ));
        }
        return Ok(None);
    }
    let (q4, k8, rot, keyless, streamed, cvec) = (
        on(Mode::KvQ40),
        on(Mode::KvK8V4),
        on(Mode::KvRotatedInt8),
        on(Mode::KeylessVOnly),
        on(Mode::KvStreamed),
        on(Mode::ControlVectors),
    );
    if q4 && k8 {
        return Err(ExperimentalError::Invalid(
            "kv-q4_0 and kv-k8v4 are exclusive",
        ));
    }
    if rot && (q4 || k8) {
        return Err(ExperimentalError::Invalid(
            "kv-int8-rotated is exclusive with kv-q4_0 and kv-k8v4 (those rotate by themselves)",
        ));
    }
    if streamed != (config.kv_resident > 0) {
        return Err(ExperimentalError::Invalid(
            "kv-streamed needs --kv-resident > 0, and --kv-resident > 0 needs kv-streamed",
        ));
    }
    if cvec == config.control_vectors.is_empty() {
        return Err(ExperimentalError::Invalid(
            "control-vectors needs at least one --control-vector file, and the files need the mode",
        ));
    }
    let kv_mode = q4 || k8 || rot || keyless || streamed;
    let format = if kv_mode {
        let kv = if q4 {
            "q4_0"
        } else if k8 {
            "k8v4"
        } else {
            "int8"
        };
        Some(
            select_format(&KvRequest {
                kv,
                kv_rot: rot,
                keyless_routing: keyless,
                kv_resident: config.kv_resident,
                gpu_stages: false,
                diagnostic_dumps: false,
            })
            .map_err(selection_error)?,
        )
    } else {
        None
    };
    let mut programs = Vec::new();
    let mut need = |p: Program| {
        if !programs.contains(&p) {
            programs.push(p);
        }
    };
    match format {
        Some(KvFormat::Q4_0) => {
            need(Program::KvQ4);
            need(Program::QsaAttn);
        }
        Some(KvFormat::K8V4) => {
            need(Program::KvQ4);
            need(Program::KvQ8);
            need(Program::QsaAttn);
        }
        Some(KvFormat::Int8Rotated) => {
            need(Program::KvQ4);
            need(Program::KvQ8);
        }
        Some(KvFormat::Int8Keyless) => {
            need(Program::Keyless);
            need(Program::KvQ8);
            need(Program::QsaAttn);
        }
        _ => {}
    }
    if streamed {
        need(Program::KvStream);
    }
    if cvec {
        need(Program::Cvec);
    }
    Ok(Some(Plan {
        format,
        programs,
        streamed,
        control_vectors: cvec,
    }))
}

/// Pool bytes of one QSA layer for `pages` pages in the plan's format (`kv_pool_bytes` of `layer.cpp`).
pub fn pool_bytes(plan: &Plan, pages: u64) -> Option<u64> {
    plan.format
        .map(|f| kv_pool_bytes(f, &QsaShapes::real(), pages))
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
            return Err(ExperimentalError::Invalid(
                "control-vector file is too large",
            ));
        }
        files.push((path.display().to_string(), bytes, *scale));
    }
    load_control_vectors(&files, n_layers, n_embd, hc, &config.control_vector_options).map_err(
        |e| match e {
            CvecError::UnsupportedEmbd => {
                ExperimentalError::Unsupported("control vector: unsupported n_embd")
            }
            _ => ExperimentalError::Invalid("control-vector file or options rejected"),
        },
    )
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
mod tests {
    use super::*;

    fn cfg(modes: &[Mode], resident: i64) -> ExperimentalConfig {
        let mut opt_in = OptIn::default();
        for m in modes {
            opt_in = opt_in.with(*m);
        }
        ExperimentalConfig {
            opt_in,
            kv_resident: resident,
            ..Default::default()
        }
    }

    #[test]
    fn default_is_off_and_changes_nothing() {
        let c = ExperimentalConfig::default();
        assert!(c.is_off());
        assert_eq!(plan(&c), Ok(None));
        assert_eq!(mode_digest("sha256:abc", &c), "sha256:abc");
        assert_eq!(ensure_consumed(&None), Ok(()));
        // stray values without their mode are refused, not ignored
        assert!(
            plan(&ExperimentalConfig {
                kv_resident: 8,
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            plan(&ExperimentalConfig {
                control_vectors: vec![("a".into(), 1.0)],
                ..Default::default()
            })
            .is_err()
        );
    }

    #[test]
    fn each_mode_selects_the_originals_format_and_programs() {
        let p = plan(&cfg(&[Mode::KvQ40], 0)).unwrap().unwrap();
        assert_eq!(p.format, Some(KvFormat::Q4_0));
        assert_eq!(p.programs, [Program::KvQ4, Program::QsaAttn]);
        let p = plan(&cfg(&[Mode::KvK8V4], 0)).unwrap().unwrap();
        assert_eq!(p.format, Some(KvFormat::K8V4));
        assert_eq!(p.programs, [Program::KvQ4, Program::KvQ8, Program::QsaAttn]);
        let p = plan(&cfg(&[Mode::KvRotatedInt8], 0)).unwrap().unwrap();
        assert_eq!(p.format, Some(KvFormat::Int8Rotated));
        let p = plan(&cfg(&[Mode::KeylessVOnly], 0)).unwrap().unwrap();
        assert_eq!(p.format, Some(KvFormat::Int8Keyless));
        assert_eq!(
            p.programs,
            [Program::Keyless, Program::KvQ8, Program::QsaAttn]
        );
        let p = plan(&cfg(&[Mode::KvQ40, Mode::KvStreamed], 20_480))
            .unwrap()
            .unwrap();
        assert!(p.streamed);
        assert_eq!(
            p.programs,
            [Program::KvQ4, Program::QsaAttn, Program::KvStream]
        );
        let mut c = cfg(&[Mode::ControlVectors], 0);
        c.control_vectors.push(("v.gguf".into(), 1.0));
        let p = plan(&c).unwrap().unwrap();
        assert_eq!(
            (p.format, p.programs.as_slice()),
            (None, &[Program::Cvec][..])
        );
    }

    #[test]
    fn exclusions_follow_the_originals_selection_rules() {
        let bad = |modes: &[Mode], resident| plan(&cfg(modes, resident)).unwrap_err();
        assert!(
            bad(&[Mode::KvQ40, Mode::KvK8V4], 0)
                .to_string()
                .contains("exclusive")
        );
        assert!(
            bad(&[Mode::KvRotatedInt8, Mode::KvQ40], 0)
                .to_string()
                .contains("exclusive")
        );
        assert!(
            bad(&[Mode::KeylessVOnly, Mode::KvQ40], 0)
                .to_string()
                .contains("keyless requires INT8")
        );
        assert!(
            bad(&[Mode::KeylessVOnly, Mode::KvRotatedInt8], 0)
                .to_string()
                .contains("keyless requires INT8")
        );
        assert!(
            bad(&[Mode::KvK8V4, Mode::KvStreamed], 4096)
                .to_string()
                .contains("k8v4 does not support")
        );
        assert!(
            bad(&[Mode::KvStreamed], 0)
                .to_string()
                .contains("kv-streamed needs")
        );
        assert!(
            bad(&[Mode::KvQ40], 4096)
                .to_string()
                .contains("kv-streamed needs")
        );
        assert!(
            bad(&[Mode::ControlVectors], 0)
                .to_string()
                .contains("control-vectors needs")
        );
        // keyless streams (the Original's V-only stream format)
        assert!(
            plan(&cfg(&[Mode::KeylessVOnly, Mode::KvStreamed], 20_480))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn pool_bytes_use_the_originals_per_cell_sizes() {
        let p = plan(&cfg(&[Mode::KvQ40], 0)).unwrap().unwrap();
        assert_eq!(pool_bytes(&p, 100), Some(100 * 4 * 576 + 64));
        let p = plan(&cfg(&[Mode::KvK8V4], 0)).unwrap().unwrap();
        assert_eq!(pool_bytes(&p, 100), Some(100 * 4 * 816 + 64));
        let p = plan(&cfg(&[Mode::KeylessVOnly], 0)).unwrap().unwrap();
        assert_eq!(pool_bytes(&p, 100), Some(100 * 4 * 528 + 64));
    }

    #[test]
    fn digest_binds_modes_values_and_files() {
        let a = mode_digest("sha256:abc", &cfg(&[Mode::KvQ40], 0));
        let b = mode_digest("sha256:abc", &cfg(&[Mode::KvK8V4], 0));
        let c = mode_digest("sha256:abd", &cfg(&[Mode::KvQ40], 0));
        let d = mode_digest("sha256:abc", &cfg(&[Mode::KvQ40, Mode::KvStreamed], 4096));
        let e = mode_digest("sha256:abc", &cfg(&[Mode::KvQ40, Mode::KvStreamed], 8192));
        let mut all = vec![a.clone(), b, c, d, e];
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 5);
        assert!(a.starts_with("sha256:") && a.len() == 7 + 64 && a != "sha256:abc");
        let mut f1 = cfg(&[Mode::ControlVectors], 0);
        f1.control_vectors.push(("a.gguf".into(), 1.0));
        let mut f2 = f1.clone();
        f2.control_vectors[0].1 = 0.5;
        assert_ne!(mode_digest("x", &f1), mode_digest("x", &f2));
    }

    #[test]
    fn an_enabled_mode_is_refused_until_the_forward_pass_consumes_it() {
        let p = plan(&cfg(&[Mode::KvQ40], 0)).unwrap();
        assert!(matches!(
            ensure_consumed(&p),
            Err(ExperimentalError::Unsupported(_))
        ));
    }

    #[test]
    fn control_vector_files_are_validated_at_load() {
        let mut c = cfg(&[Mode::ControlVectors], 0);
        c.control_vectors
            .push((PathBuf::from("/nonexistent/leleka-cvec.gguf"), 1.0));
        assert_eq!(
            load_control_vector_tables(&c, 6, 40, 4),
            Err(ExperimentalError::Invalid(
                "control-vector file cannot be opened"
            ))
        );
        // a real (tiny, invalid) file is rejected by the Original's GGUF checks
        let dir = std::env::temp_dir().join(format!("leleka-cvec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.gguf");
        std::fs::write(&path, b"not a gguf").unwrap();
        c.control_vectors[0].0 = path;
        assert_eq!(
            load_control_vector_tables(&c, 6, 40, 4),
            Err(ExperimentalError::Invalid(
                "control-vector file or options rejected"
            ))
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
