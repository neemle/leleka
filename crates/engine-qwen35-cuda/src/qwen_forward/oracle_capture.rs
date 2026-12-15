//! Disposable cfg(test) observation only; no production include or public payload API.
use super::contract::{Dimension, Position, TokenId};
use super::{
    contract::{Error, Result},
    dense_weight_cache::DenseWeightCache,
    executor::{QwenForward, StepCaches, StepRequest},
    kar_ple_cache::KarPleCache,
    moe_weight_cache::MoeWeightCache,
    output::OutputStage,
    session::QwenSession,
};
use crate::model_binding::weight_binding::ModelBinding;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    rc::Rc,
};
const OUTPUT_CAP: usize = 512 * 1024 * 1024;
const STAGE_CAP: usize = 64 * 1024 * 1024;
struct Capture {
    directory: PathBuf,
    position: u64,
    layer: i32,
    emitted: usize,
    descriptors: BTreeMap<(i32, &'static str), (u32, usize)>,
}
thread_local! { static ACTIVE: RefCell<Option<Capture>> = const { RefCell::new(None) }; }
fn error(_: impl std::fmt::Debug) -> Error {
    Error::InputAllocation
}
fn with<T>(f: impl FnOnce(&mut Capture) -> Result<T>) -> Result<T> {
    ACTIVE.with(|cell| f(cell.try_borrow_mut().map_err(error)?.as_mut().ok_or(Error::IdentityMismatch)?))
}
fn write(c: &mut Capture, name: &str, bytes: &[u8]) -> Result<()> {
    if bytes.len() > OUTPUT_CAP || c.emitted.checked_add(bytes.len()).is_none_or(|x| x > OUTPUT_CAP) {
        return Err(Error::InvalidDimension);
    }
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(c.directory.join(name)).map_err(error)?;
    file.write_all(bytes).map_err(error)?;
    file.sync_all().map_err(error)?;
    c.emitted += bytes.len();
    Ok(())
}
pub(super) fn initialize(directory: PathBuf) -> Result<()> {
    fs::create_dir(&directory).map_err(error)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o700)).map_err(error)?;
    }
    ACTIVE.with(|cell| {
        let mut active = cell.try_borrow_mut().map_err(error)?;
        if active.is_some() {
            return Err(Error::IdentityMismatch);
        }
        *active = Some(Capture { directory, position: 0, layer: -1, emitted: 0, descriptors: BTreeMap::new() });
        Ok(())
    })
}
pub(super) fn begin(position: u64, layer: i32) -> Result<()> {
    if position > 1 || !(-1..48).contains(&layer) {
        return Err(Error::InvalidDimension);
    }
    with(|c| {
        if c.position != position {
            c.descriptors.clear();
        }
        c.position = position;
        c.layer = layer;
        Ok(())
    })
}
pub(super) fn enabled() -> bool {
    ACTIVE.with(|cell| cell.borrow().is_some())
}
fn f32_bytes(values: &[f32]) -> Result<Vec<u8>> {
    if values.len().checked_mul(4).is_none_or(|n| n > OUTPUT_CAP) || values.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len() * 4).map_err(error)?;
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}
pub(super) fn stage_f32(layer: i32, role: &'static str, values: &[f32]) -> Result<()> {
    let bytes = f32_bytes(values)?;
    if bytes.len() > STAGE_CAP {
        return Err(Error::InvalidDimension);
    }
    with(|c| {
        if !(-1..48).contains(&layer) || c.descriptors.len() >= 1024 || c.descriptors.contains_key(&(layer, role)) {
            return Err(Error::IdentityMismatch);
        }
        write(c, &format!("p{}.layer{layer}.{role}.f32", c.position), &bytes)?;
        c.descriptors.insert((layer, role), (1, bytes.len()));
        Ok(())
    })
}
pub(super) fn stage_current(role: &'static str, values: &[f32]) -> Result<()> {
    let layer = with(|c| Ok(c.layer))?;
    stage_f32(layer, role, values)
}
pub(super) fn stage_i32(layer: i32, role: &'static str, values: &[i32]) -> Result<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    with(|c| {
        if c.descriptors.contains_key(&(layer, role)) {
            return Err(Error::IdentityMismatch);
        }
        write(c, &format!("p{}.layer{layer}.{role}.i32", c.position), &bytes)?;
        c.descriptors.insert((layer, role), (2, bytes.len()));
        Ok(())
    })
}
pub(super) fn file_f32(suffix: &str, values: &[f32]) -> Result<()> {
    let bytes = f32_bytes(values)?;
    file_bytes(suffix, &bytes)
}
pub(super) fn file_bytes(suffix: &str, bytes: &[u8]) -> Result<()> {
    with(|c| write(c, &format!("p{}.{}", c.position, suffix), bytes))
}
pub(super) fn file_words(suffix: &str, words: &[u32]) -> Result<()> {
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    file_bytes(suffix, &bytes)
}
const LAYER_STAGES: [(&str, usize); 12] = [
    ("gr_attention_mixed", 2560),
    ("gr_attention_inject", 4),
    ("attention_output", 2560),
    ("residual_after_attention", 10240),
    ("gr_ffn_mixed", 2560),
    ("gr_ffn_inject", 4),
    ("router_logits", 512),
    ("router_weights", 10),
    ("routed_parts", 25600),
    ("shared_scaled", 2560),
    ("combined_output", 2560),
    ("residual_after_moe", 10240),
];
const GLOBAL_STAGES: [(i32, &str, usize); 5] = [
    (-1, "input_residual", 10240),
    (-1, "embedding", 2560),
    (1, "ple_residual", 10240),
    (1, "ple_normalized", 10240),
    (-1, "final_head_mixed", 2560),
];
const CONFIGURED_CONTEXT: u64 = 128;
fn verify_stages(c: &Capture) -> Result<()> {
    for layer in 0..48 {
        for (role, count) in LAYER_STAGES {
            if c.descriptors.get(&(layer, role)) != Some(&(1, count * 4)) {
                return Err(Error::InvalidDimension);
            }
        }
        if c.descriptors.get(&(layer, "router_ids")) != Some(&(2, 40)) {
            return Err(Error::InvalidDimension);
        }
    }
    for (layer, role, count) in GLOBAL_STAGES {
        if c.descriptors.get(&(layer, role)) != Some(&(1, count * 4)) {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}
fn finish_position() -> Result<()> {
    with(|c| {
        verify_stages(c)?;
        let mut index = String::from("layer\trole\ttype\tbytes\n");
        for ((layer, role), (ty, bytes)) in &c.descriptors {
            index.push_str(&format!("{layer}\t{role}\t{ty}\t{bytes}\n"));
        }
        write(c, &format!("p{}.stages.tsv", c.position), index.as_bytes())
    })
}
/// The three weight caches one captured forward step reads and fills.
pub(crate) struct Caches<'a, 'k, 'm, 'd> {
    pub(crate) cache: &'a mut KarPleCache<'k>,
    pub(crate) moe: &'a mut MoeWeightCache<'m>,
    pub(crate) dense: &'a DenseWeightCache<'d>,
}
fn admit_capture(binding: &ModelBinding, session: &QwenSession<'_>) -> Result<()> {
    if binding.layer_count() != 48 || binding.kar_ple_binding().is_none() {
        return Err(Error::InvalidDimension);
    }
    let fresh = session.test_reset_replay_snapshot(binding)?;
    if !fresh.has_prefix(0, [-1, -1]) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
fn capture_dimensions(binding: &ModelBinding) -> Result<(Dimension, Dimension)> {
    let vocabulary = Dimension::new(248320)?;
    // Operator admission is separate from the verified Position identity.
    let verified_context = u64::from(binding.input_constants().serving_context_cells());
    if CONFIGURED_CONTEXT > verified_context {
        return Err(Error::InvalidPosition);
    }
    Ok((vocabulary, Dimension::new(verified_context)?))
}
fn emit_logits(output: &OutputStage<'_, '_>, greedy: u32) -> Result<()> {
    let logits = output.test_reset_replay_take_logits()?;
    if logits.len() != 248320 || logits.iter().any(|v| !f32::from_bits(*v).is_finite()) {
        return Err(Error::NonFinite);
    }
    file_words("logits.f32", &logits)?;
    file_words("greedy.i32", &[greedy])
}
/// One captured forward step: its position and token, with the vocabulary and context dimensions they are checked
/// against.
#[derive(Clone, Copy)]
struct CaptureStep {
    position: u64,
    token: u64,
    vocabulary: Dimension,
    context: Dimension,
}
fn capture_position(
    binding: &ModelBinding,
    session: &mut QwenSession<'_>,
    output: &OutputStage<'_, '_>,
    caches: &mut Caches<'_, '_, '_, '_>,
    step: CaptureStep,
) -> Result<()> {
    let CaptureStep { position, token, vocabulary, context } = step;
    if position >= CONFIGURED_CONTEXT {
        return Err(Error::InvalidPosition);
    }
    begin(position, -1)?;
    let (token, position_id) = (TokenId::new(token, vocabulary)?, Position::new(position, context)?);
    let request = StepRequest { binding, token, position: position_id };
    let step_caches =
        StepCaches { kar: Some(&mut *caches.cache), moe: Some(&mut *caches.moe), dense: Some(caches.dense) };
    let greedy = QwenForward::step_cached(request, session, output, step_caches)?;
    emit_logits(output, greedy.get())?;
    session.oracle_capture_committed(binding, position)?;
    finish_position()
}
pub(crate) fn check_on_loaded(
    binding: &ModelBinding,
    session: &mut QwenSession<'_>,
    output: &OutputStage<'_, '_>,
    mut caches: Caches<'_, '_, '_, '_>,
    directory: PathBuf,
) -> Result<()> {
    admit_capture(binding, session)?;
    initialize(directory)?;
    output.test_reset_replay_record(true)?;
    let (vocabulary, context) = capture_dimensions(binding)?;
    for (position, token) in [0u64, 1].into_iter().enumerate() {
        let step = CaptureStep { position: position as u64, token, vocabulary, context };
        capture_position(binding, session, output, &mut caches, step)?;
    }
    output.test_reset_replay_record(false)?;
    with(|c| write(c, "CAPTURE-COMPLETE.txt", b"candidate_capture_complete=2\ncomparison_performed=false\n"))?;
    ACTIVE.with(|cell| {
        cell.borrow_mut().take();
    });
    Ok(())
}
/// Always called by the sole loaded owner before other observation or teardown,
/// including its catch_unwind failure path. No candidate is minted here.
pub(crate) fn disable(output: &OutputStage<'_, '_>) -> Result<()> {
    ACTIVE.with(|cell| {
        cell.borrow_mut().take();
    });
    output.test_reset_replay_record(false)
}

fn operator_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).expect("operator capture path required"))
}
fn pinned_binding() -> ModelBinding {
    use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
    let shard0 = VerifiedGgufFile::open(
        &operator_path("LELEKA_STRA169_IQ3S_SHARD0"),
        "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3",
    )
    .expect("shard0");
    let shard1 = VerifiedGgufFile::open(
        &operator_path("LELEKA_STRA169_IQ3S_SHARD1"),
        "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113",
    )
    .expect("shard1");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact");
    let verify = leleka_model_format::verify_stamp::VerifyPolicy::default();
    if let Some(fd) = std::env::var_os("LELEKA_STRA169_KAR_FD") {
        let fd = fd.to_str().expect("fd utf8").parse::<u32>().expect("operator fd");
        let source = crate::backend::InheritedKarArchive::open(fd, operator_path("LELEKA_STRA169_KAR_PROVENANCE"))
            .expect("sealed source");
        ModelBinding::from_artifact_with_inherited_kar_ple(artifact, &source, &verify).expect("sealed pinned KAR")
    } else {
        let archive = operator_path("LELEKA_STRA169_KAR_ARCHIVE");
        ModelBinding::from_artifact_with_pinned_kar_ple(
            artifact,
            (&archive, &operator_path("LELEKA_STRA169_KAR_STAGING")),
            &verify,
        )
        .expect("pinned KAR")
    }
}
type Closed = (Result<()>, Result<()>, Result<()>);
/// Loads the head and caches on `context`, runs the capture and tears them down in the original order.
fn run_capture(binding: &ModelBinding, context: &Rc<leleka_cuda_driver::Context<'_>>) -> Closed {
    let output = OutputStage::load(binding, context.as_ref()).expect("head");
    let mut cache =
        KarPleCache::new(context.as_ref(), binding.kar_ple_binding().expect("KAR provider")).expect("KAR cache");
    let mut moe_cache = MoeWeightCache::new(binding, context.as_ref()).expect("MoE cache");
    let dense_cache = DenseWeightCache::new(binding, context.as_ref()).expect("dense cache");
    let mut session = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
    let directory = operator_path("LELEKA_STRA169_CANDIDATE_CAPTURE");
    let caches = Caches { cache: &mut cache, moe: &mut moe_cache, dense: &dense_cache };
    let captured = check_on_loaded(binding, &mut session, &output, caches, directory);
    drop(session);
    let moe_closed = moe_cache.close();
    let dense_closed = dense_cache.close();
    drop(cache);
    drop(output);
    (captured, moe_closed, dense_closed)
}

#[test]
#[ignore = "new explicitly root-scheduled two-token candidate capture; no serving binary"]
fn pinned_candidate_full_forward_capture_two_public_tokens() {
    use leleka_cuda_driver::Driver;
    let binding = pinned_binding();
    let driver = Driver::load().expect("CUDA driver");
    let device = driver.device(0).expect("device0");
    let context = Rc::new(device.create_context(28 * 1024 * 1024 * 1024).expect("Context"));
    let (captured, moe_closed, dense_closed) = run_capture(&binding, &context);
    let synchronized = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = Rc::try_unwrap(context).unwrap_or_else(|_| panic!("borrowed Context")).close();
    assert!(captured.is_ok(), "capture failed");
    assert!(moe_closed.is_ok() && dense_closed.is_ok() && synchronized.is_ok() && closed.is_ok(), "cleanup failed");
    assert_eq!(allocated, 0, "live allocations remain");
}
