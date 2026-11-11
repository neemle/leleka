//! Explicit public-fixture observation; never enabled by normal serving.
use leleka_runtime::backend::{
    CacheCounts, EvaluationMeasurement, EvaluationObserver, MeasurementFailure, WindowWitness,
};
use serde::Serialize;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::{
    fs::{File, OpenOptions},
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
};

const MAX_LINE: usize = 4 * 1024 * 1024;
const MAX_TOTAL: usize = 64 * 1024 * 1024;
const MAX_RECORDS: u64 = 64;

/// Closed private-binary selection, shared by actual constructor and label.
/// Normal production entry points never read these environment variables.
#[derive(Clone, Copy)]
pub enum EvaluationPolicy {
    Native,
    ResidentMmq,
    Windowed256RetainedGr,
    NativeIntegerIq3Windowed256RetainedGr,
}
impl EvaluationPolicy {
    pub fn from_environment() -> Result<Self, &'static str> {
        let mmq = selection_enabled("LELEKA_EVALUATION_MMQ", "invalid_evaluation_mmq_selection")?;
        let windowed = selection_enabled(
            "LELEKA_EVALUATION_WINDOWED256_RETAINED_GR",
            "invalid_evaluation_windowed256_retained_gr_selection",
        )?;
        let integer_windowed = selection_enabled(
            "LELEKA_EVALUATION_IQ3_INTEGER_WINDOWED256_RETAINED_GR",
            "invalid_evaluation_iq3_integer_windowed256_retained_gr_selection",
        )?;
        match (mmq, windowed, integer_windowed) {
            (false, false, false) => Ok(Self::Native),
            (true, false, false) => Ok(Self::ResidentMmq),
            (false, true, false) => Ok(Self::Windowed256RetainedGr),
            (false, false, true) => Ok(Self::NativeIntegerIq3Windowed256RetainedGr),
            _ => Err("conflicting_evaluation_execution_selection"),
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Native => "native-prefill-native-t1",
            Self::ResidentMmq => "experimental-resident-mmq-adaptive-prefill-native-t1",
            Self::Windowed256RetainedGr => "experimental-windowed256-retained-gr-native-t1",
            Self::NativeIntegerIq3Windowed256RetainedGr => {
                "experimental-iq3-integer-windowed256-retained-gr-native-t1"
            }
        }
    }
}
fn selection_enabled(name: &str, invalid: &'static str) -> Result<bool, &'static str> {
    match std::env::var_os(name) {
        None => Ok(false),
        Some(value) if value == "yes" => Ok(true),
        Some(_) => Err(invalid),
    }
}

pub fn observer(policy: EvaluationPolicy) -> Result<EvaluationObserver, &'static str> {
    if std::env::var("LELEKA_PUBLIC_EVALUATION").as_deref() != Ok("yes") {
        return Err("explicit_public_evaluation_required");
    }
    let path = PathBuf::from(
        std::env::var_os("LELEKA_EVALUATION_OUTPUT").ok_or("evaluation_output_required")?,
    );
    observer_output(policy.label(), path, None)
}

/// Explicit production PUBLIC-FIXTURE attachment; selected only by the actual
/// adaptive constructor. The nonce is an operator run label, not model authority.
// leleka-inference calls it; this file is also compiled into leleka-inference-evaluation, which does not.
#[allow(dead_code)]
pub fn observer_adaptive_slots(path: PathBuf) -> Result<EvaluationObserver, &'static str> {
    if std::env::var("LELEKA_PUBLIC_EVALUATION").as_deref() != Ok("yes") {
        return Err("explicit_public_evaluation_required");
    }
    let nonce =
        std::env::var("LELEKA_EVALUATION_NONCE").map_err(|_| "evaluation_nonce_required")?;
    if nonce.len() != 36
        || !nonce.bytes().enumerate().all(|(i, b)| {
            if [8, 13, 18, 23].contains(&i) {
                b == b'-'
            } else {
                b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
            }
        })
    {
        return Err("invalid_evaluation_nonce");
    }
    observer_output(
        "experimental-optimized-windowed256-mtp-strata-adaptive-slots",
        path,
        Some(nonce),
    )
}

/// The output file must be a fresh `measurements.jsonl` in a private, real, absolute directory.
fn check_output_directory(path: &std::path::Path) -> Result<(), &'static str> {
    if !path.is_absolute() || path.file_name().is_none_or(|n| n != "measurements.jsonl") {
        return Err("invalid_evaluation_output");
    }
    let parent = path.parent().ok_or("invalid_evaluation_output")?;
    if !directory_is_private(parent)? {
        return Err("invalid_evaluation_directory");
    }
    Ok(())
}

/// A real, canonical directory that only this process's owner can use.
fn directory_is_private(parent: &std::path::Path) -> Result<bool, &'static str> {
    #[cfg(unix)]
    let owner = std::fs::metadata("/proc/self").map_err(|_| "evaluation_owner_unavailable")?;
    let metadata =
        std::fs::symlink_metadata(parent).map_err(|_| "evaluation_directory_required")?;
    // Windows has no owner/mode bits to read: the directory is required to be a real (non-link) directory.
    #[cfg(unix)]
    let private = metadata.uid() == owner.uid() && metadata.mode() & 0o077 == 0;
    #[cfg(not(unix))]
    let private = !metadata.file_type().is_symlink();
    if !metadata.is_dir() || !private {
        return Ok(false);
    }
    let canonical = parent
        .canonicalize()
        .map_err(|_| "invalid_evaluation_directory")?;
    Ok(canonical == parent)
}

fn observer_output(
    execution_policy: &'static str,
    path: PathBuf,
    evaluation_nonce: Option<String>,
) -> Result<EvaluationObserver, &'static str> {
    check_output_directory(&path)?;
    // create_new rejects an existing file or final symlink; no truncation/append.
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let file = options
        .open(path)
        .map_err(|_| "fresh_evaluation_output_required")?;
    let output = Arc::new(Mutex::new(Output {
        file,
        bytes: 0,
        records: 0,
        failed: false,
        execution_policy,
        evaluation_nonce,
    }));
    Ok(Arc::new(move |result| {
        let mut state = output.lock().map_err(|_| ())?;
        state.record(result)
    }))
}

struct Output {
    execution_policy: &'static str,
    evaluation_nonce: Option<String>,
    file: File,
    bytes: usize,
    records: u64,
    failed: bool,
}
impl Output {
    fn record(
        &mut self,
        result: Result<EvaluationMeasurement, MeasurementFailure>,
    ) -> Result<(), ()> {
        if self.failed || self.records >= MAX_RECORDS {
            return Err(());
        }
        let result = self.write_record(result);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn write_record(
        &mut self,
        result: Result<EvaluationMeasurement, MeasurementFailure>,
    ) -> Result<(), ()> {
        let mut encoded = BoundedBuffer(Vec::new());
        match result {
            Ok(measurement) => self.encode_measurement(&measurement, &mut encoded)?,
            Err(failure) => self.encode_refusal(failure, &mut encoded)?,
        }
        encoded.write_all(b"\n").map_err(|_| ())?;
        let next = self
            .bytes
            .checked_add(encoded.0.len())
            .filter(|n| *n <= MAX_TOTAL)
            .ok_or(())?;
        // A partial write is sticky and leaves an incomplete JSONL suffix for
        // the evaluator to reject. It cannot affect the already emitted terminal.
        self.file.write_all(&encoded.0).map_err(|_| ())?;
        self.file.sync_data().map_err(|_| ())?;
        self.bytes = next;
        self.records += 1;
        Ok(())
    }
    fn encode_measurement(
        &self,
        measurement: &EvaluationMeasurement,
        encoded: &mut BoundedBuffer,
    ) -> Result<(), ()> {
        if !measurement_in_bounds(measurement) {
            return Err(());
        }
        let windows = window_views(measurement)?;
        let record = Record {
            schema: "leleka_actual_owner_measurement_v1",
            execution_policy: self.execution_policy,
            evaluation_nonce: self.evaluation_nonce.as_deref(),
            index: self.records,
            status: "measurement",
            input_token_ids: &measurement.input_token_ids,
            output_token_ids: &measurement.output_token_ids,
            retained_prefix_tokens: measurement.retained_prefix_tokens,
            prefill_ns: u64::try_from(measurement.prefill.as_nanos()).map_err(|_| ())?,
            decode_ns: u64::try_from(measurement.decode.as_nanos()).map_err(|_| ())?,
            windows: &windows,
            cache_before: CacheView::from(measurement.cache_before),
            cache_after: CacheView::from(measurement.cache_after),
            completed: measurement.completed,
            stopped: measurement.stopped,
            terminal_published: measurement.terminal_published,
        };
        serde_json::to_writer(encoded, &record).map_err(|_| ())
    }
    fn encode_refusal(
        &self,
        failure: MeasurementFailure,
        encoded: &mut BoundedBuffer,
    ) -> Result<(), ()> {
        let failure = match failure {
            MeasurementFailure::Bounds => "bounds",
            MeasurementFailure::Allocation => "allocation",
            MeasurementFailure::Incomplete => "incomplete",
            MeasurementFailure::CounterRewind => "counter_rewind",
        };
        let refusal = Refusal {
            schema: "leleka_actual_owner_measurement_v1",
            execution_policy: self.execution_policy,
            evaluation_nonce: self.evaluation_nonce.as_deref(),
            index: self.records,
            status: "measurement_refused",
            failure,
        };
        serde_json::to_writer(encoded, &refusal).map_err(|_| ())
    }
}
/// Whether the sizes and token ids of a measurement are inside the closed record bounds.
fn measurement_in_bounds(measurement: &EvaluationMeasurement) -> bool {
    measurement.input_token_ids.len() <= 262144
        && measurement.output_token_ids.len() <= 4096
        && measurement.windows.len() <= 4096
        && measurement.retained_prefix_tokens <= measurement.input_token_ids.len()
        && !measurement
            .input_token_ids
            .iter()
            .chain(&measurement.output_token_ids)
            .any(|id| *id >= 248320)
}
/// Whether one verification window is internally consistent and uses valid token ids.
fn window_in_bounds(witness: &WindowWitness) -> bool {
    witness.verified_count <= 4
        && witness.draft_steps <= 4
        && witness.accepted_non_eos_drafts == witness.verified_count.saturating_sub(1)
        && witness.accepted_non_eos_drafts <= witness.draft_steps
        && !witness.verified_ids[..witness.verified_count]
            .iter()
            .any(|id| *id >= 248320)
}
fn window_views(measurement: &EvaluationMeasurement) -> Result<Vec<WindowView>, ()> {
    let mut windows = Vec::new();
    windows
        .try_reserve_exact(measurement.windows.len())
        .map_err(|_| ())?;
    for witness in &measurement.windows {
        if !window_in_bounds(witness) {
            return Err(());
        }
        windows.push(WindowView::from(witness));
    }
    Ok(windows)
}
struct BoundedBuffer(Vec<u8>);
impl Write for BoundedBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0
            .len()
            .checked_add(bytes.len())
            .filter(|n| *n <= MAX_LINE)
            .ok_or_else(|| io::Error::other("evaluation_record_bound"))?;
        self.0
            .try_reserve(bytes.len())
            .map_err(|_| io::Error::other("evaluation_record_allocation"))?;
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
#[derive(Serialize)]
struct Record<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    evaluation_nonce: Option<&'a str>,
    execution_policy: &'static str,
    schema: &'static str,
    index: u64,
    status: &'static str,
    input_token_ids: &'a [u32],
    output_token_ids: &'a [u32],
    retained_prefix_tokens: usize,
    prefill_ns: u64,
    decode_ns: u64,
    windows: &'a [WindowView],
    cache_before: CacheView,
    cache_after: CacheView,
    completed: bool,
    stopped: bool,
    terminal_published: bool,
}
#[derive(Serialize)]
struct Refusal<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    evaluation_nonce: Option<&'a str>,
    execution_policy: &'static str,
    schema: &'static str,
    index: u64,
    status: &'static str,
    failure: &'static str,
}
#[derive(Serialize)]
struct CacheView {
    expert_hits: u64,
    expert_misses: u64,
    expert_source_bytes: u64,
    expert_upload_bytes: u64,
    expert_eviction_bytes: u64,
    dense_hits: u64,
    dense_source_bytes: u64,
    dense_upload_bytes: u64,
}
impl From<CacheCounts> for CacheView {
    fn from(c: CacheCounts) -> Self {
        Self {
            expert_hits: c.expert_hits,
            expert_misses: c.expert_misses,
            expert_source_bytes: c.expert_source_bytes,
            expert_upload_bytes: c.expert_upload_bytes,
            expert_eviction_bytes: c.expert_eviction_bytes,
            dense_hits: c.dense_hits,
            dense_source_bytes: c.dense_source_bytes,
            dense_upload_bytes: c.dense_upload_bytes,
        }
    }
}
#[derive(Serialize)]
struct WindowView {
    draft_steps: usize,
    verified_ids: [u32; 4],
    verified_count: usize,
    authoritative_eos: bool,
    accepted_non_eos_drafts: usize,
}
impl From<&WindowWitness> for WindowView {
    fn from(w: &WindowWitness) -> Self {
        Self {
            draft_steps: w.draft_steps,
            verified_ids: w.verified_ids,
            verified_count: w.verified_count,
            authoritative_eos: w.authoritative_eos,
            accepted_non_eos_drafts: w.accepted_non_eos_drafts,
        }
    }
}
