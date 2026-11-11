//! Offline/private producer; call with the actual already-bound model tokenizer.
//! No asset opening, model hash scan, GPU allocation or inference occurs here.
use leleka_tokenizer::Tokenizer;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::OpenOptions,
    io::{self, Write},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};
#[path = "../../../../../crates/gateway-text/src/prompt.rs"]
#[allow(dead_code)]
mod public_renderer;
const BYTE_CAP: usize = 1024 * 1024;
const ARTIFACT_CAP: usize = 16 * 1024 * 1024;
const CONTEXT: usize = 262144;
const OUTPUT: usize = 128;
const MODEL: &str = "sha256:80d5e3333801cedbca81a5c19c24ed6bb48fd56977acd190318f66b23a1766a3";
const INSTRUCTIONS: &str =
    "Use only the public document. Return only the six-digit code for PUBLIC-LONG-17, without explanation.";
const PREFIX: &str = "PUBLIC deterministic retrieval fixture; no private agent data.\n\
    PUBLIC-LONG-17 code: 314159\n\
    The following public filler has no other code:\n";
const SUFFIX: &str =
    "\nEnd of public filler. What is the six-digit code for PUBLIC-LONG-17? Reply only with that code.";
fn refused(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}
/// The public body: the prefix, `repeats` filler words and the suffix, within the byte cap.
fn public_body(repeats: usize) -> io::Result<String> {
    let body_bytes = PREFIX
        .len()
        .checked_add(repeats.checked_mul(2).ok_or_else(|| refused("repeat overflow"))?)
        .and_then(|n| n.checked_add(SUFFIX.len()))
        .ok_or_else(|| refused("body overflow"))?;
    if body_bytes > BYTE_CAP {
        return Err(refused("public body exceeds byte cap"));
    }
    let mut body = String::with_capacity(body_bytes);
    body.push_str(PREFIX);
    for _ in 0..repeats {
        body.push_str(" a");
    }
    body.push_str(SUFFIX);
    Ok(body)
}
/// The body framed by the actual public renderer, within the byte cap.
fn framed_prompt(body: &str) -> io::Result<String> {
    let prompt = public_renderer::render(
        &[
            public_renderer::Message {
                role: public_renderer::Role::System,
                content: INSTRUCTIONS,
                reasoning: None,
                parts: None,
            },
            public_renderer::Message { role: public_renderer::Role::User, content: body, reasoning: None, parts: None },
        ],
        public_renderer::Effort::None,
    )
    .map_err(|message| io::Error::new(io::ErrorKind::InvalidData, message))?;
    if prompt.len() > BYTE_CAP {
        return Err(refused("framed prompt exceeds byte cap"));
    }
    Ok(prompt)
}
fn encoded(tokenizer: &Tokenizer, repeats: usize) -> io::Result<(String, String, Vec<u32>)> {
    let body = public_body(repeats)?;
    let prompt = framed_prompt(&body)?;
    // Exactly the runtime parse-special choice; no padding/truncation/relabelled IDs.
    let ids = tokenizer.encode(&prompt, true).map_err(|_| refused("actual tokenizer refused public frame"))?;
    if ids.is_empty() {
        return Err(refused("empty public frame"));
    }
    Ok((body, prompt, ids))
}
/// Where a probed count falls relative to the target band.
enum Probe {
    Found,
    Below,
    Above,
}
/// Classify `count` against the band `lower..=upper` and the bracket counts; a count outside the bracket or past
/// the context is refused.
fn probe_band(count: usize, (lower, upper): (usize, usize), (lo_count, hi_count): (usize, usize)) -> io::Result<Probe> {
    if count < lo_count || count > hi_count {
        return Err(refused("nonmonotone public filler count"));
    }
    if (lower..=upper).contains(&count) {
        if count.checked_add(OUTPUT).is_none_or(|n| n > CONTEXT) {
            return Err(refused("context admission failed"));
        }
        return Ok(Probe::Found);
    }
    Ok(if count < lower { Probe::Below } else { Probe::Above })
}
fn request_for_band(tokenizer: &Tokenizer, lower: usize) -> io::Result<(String, String, Vec<u32>)> {
    // Search is bounded and every count is from the complete real frame. The
    // bracket must remain monotone for this filler or we refuse, never invent IDs.
    let upper = lower.checked_add(255).ok_or_else(|| refused("band overflow"))?;
    let lo = 0usize;
    let hi = 480000usize; // <=960KB filler; renderer overhead separately checked.
    let lo_count = encoded(tokenizer, lo)?.2.len();
    let hi_count = encoded(tokenizer, hi)?.2.len();
    if lo_count >= lower || hi_count <= upper {
        return Err(refused("public count band not bracketed"));
    }
    bisect_band(tokenizer, (lower, upper), [(lo, lo_count), (hi, hi_count)])
}
/// The bounded bisection between the two bracket ends (`(filler length, framed count)` each).
fn bisect_band(
    tokenizer: &Tokenizer,
    (lower, upper): (usize, usize),
    [(mut lo, mut lo_count), (mut hi, mut hi_count)]: [(usize, usize); 2],
) -> io::Result<(String, String, Vec<u32>)> {
    for _ in 0..22 {
        if hi <= lo + 1 {
            break;
        }
        let mid = lo + (hi - lo) / 2;
        let value = encoded(tokenizer, mid)?;
        let count = value.2.len();
        match probe_band(count, (lower, upper), (lo_count, hi_count))? {
            Probe::Found => return Ok(value),
            Probe::Below => (lo, lo_count) = (mid, count),
            Probe::Above => (hi, hi_count) = (mid, count),
        }
    }
    Err(refused("exact public count band unavailable within bounded search"))
}
struct Artifact {
    name: String,
    bytes: Vec<u8>,
}
fn json_bytes(value: &Value) -> io::Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(value).map_err(|_| refused("JSON serialization failed"))?;
    bytes.push(b'\n');
    Ok(bytes)
}
/// The artifacts of one band: its request, framed prompt and IDs are appended to `artifacts`; returns its frame entry.
fn band_frame(tokenizer: &Tokenizer, lower: usize, artifacts: &mut Vec<Artifact>) -> io::Result<Value> {
    let (body, prompt, ids) = request_for_band(tokenizer, lower)?;
    let request = json!({"model":"pinned-native-model","instructions":INSTRUCTIONS,"input":body,"tools":[],
        "max_output_tokens":OUTPUT,"temperature":0,"stream":true,"store":false});
    let request_bytes = json_bytes(&request)?;
    if request_bytes.len() > BYTE_CAP || prompt.len() > BYTE_CAP || ids.len() + OUTPUT > CONTEXT {
        return Err(refused("actual request/prompt/context cap"));
    }
    let mut binary = Vec::with_capacity(ids.len().checked_mul(4).ok_or_else(|| refused("ID extent overflow"))?);
    for id in &ids {
        binary.extend_from_slice(&id.to_le_bytes());
    }
    let request_name = format!("{lower}.request.json");
    let prompt_name = format!("{lower}.prompt.utf8");
    let ids_name = format!("{lower}.ids.u32le");
    let frame = json!({
        "target_band":[lower,lower+255],"framed_count":ids.len(),"max_output_tokens":OUTPUT,
        "context_tokens":CONTEXT,"request_file":request_name,"request_bytes":request_bytes.len(),
        "request_sha256":digest(&request_bytes),"prompt_file":prompt_name,"prompt_bytes":prompt.len(),
        "prompt_sha256":digest(prompt.as_bytes()),"ids_file":ids_name,"ids_bytes":binary.len(),
        "ids_sha256":digest(&binary),"ids_encoding":"u32-le","expected_answer":"314159",
        "numeric_prefix":"fresh; retained reuse not claimed"
    });
    artifacts.push(Artifact { name: request_name, bytes: request_bytes });
    artifacts.push(Artifact { name: prompt_name, bytes: prompt.into_bytes() });
    artifacts.push(Artifact { name: ids_name, bytes: binary });
    Ok(frame)
}
/// The shared FRAME summary of the band entries, appended to `artifacts` as `FRAME.json`; returns the summary.
fn push_frame_summary(
    frames: Vec<Value>,
    bound_model_digest: &str,
    artifacts: &mut Vec<Artifact>,
) -> io::Result<Value> {
    let renderer = digest(include_bytes!("../../../../../crates/gateway-text/src/prompt.rs"));
    let frame = json!({
        "schema":"public-long-preflight-v1","model_digest":bound_model_digest,
        "renderer_source_sha256":renderer,
        "tokenizer_implementation_source_sha256":"e675d8cbcccc071ff1ae69574e6042dc33b6b71e26bb756f7c65ae527dfcd38b",
        "tokenizer_provenance":"caller must supply the actual already-bound pinned model tokenizer",
        "parse_special":true,"effort":"none","public_fixture":true,"frames":frames,
        "aggregate_cap_bytes":ARTIFACT_CAP,"request_cap_bytes":BYTE_CAP,"prompt_cap_bytes":BYTE_CAP,
        "inference_executed":false,"KV_artifacts":false,"MTP_exercised":false,"quality_or_speed_claim":false
    });
    let frame_bytes = json_bytes(&frame)?;
    if frame_bytes.len() > 65536 {
        return Err(refused("shared frame summary cap"));
    }
    artifacts.push(Artifact { name: "FRAME.json".into(), bytes: frame_bytes });
    Ok(frame)
}
/// The output directory is fresh, absolute and has a canonical parent.
fn check_fresh_output(output: &Path) -> io::Result<()> {
    if !output.is_absolute()
        || output.exists()
        || output.parent().is_none_or(|p| p.canonicalize().ok().as_deref() != Some(p))
    {
        return Err(refused("fresh canonical-parent output required"));
    }
    Ok(())
}
/// Create the owner-only directory and write every artifact exclusively.
fn write_artifacts(output: &Path, artifacts: Vec<Artifact>) -> io::Result<()> {
    std::fs::create_dir(output)?;
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(output, std::fs::Permissions::from_mode(0o700))?;
    for artifact in artifacts {
        let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(output.join(artifact.name))?;
        file.write_all(&artifact.bytes)?;
        file.sync_data()?;
    }
    Ok(())
}
/// The band artifacts followed by the shared `FRAME.json`; returns the shared frame summary and every artifact.
fn build_artifacts(tokenizer: &Tokenizer, bound_model_digest: &str) -> io::Result<(Value, Vec<Artifact>)> {
    let mut artifacts = Vec::<Artifact>::new();
    let mut frames = Vec::<Value>::new();
    for lower in [170000usize, 190000usize] {
        frames.push(band_frame(tokenizer, lower, &mut artifacts)?);
    }
    let frame = push_frame_summary(frames, bound_model_digest, &mut artifacts)?;
    Ok((frame, artifacts))
}
/// The serialized total of the artifacts, refused over the aggregate cap or the caller's remaining budget.
fn artifacts_total(artifacts: &[Artifact], remaining_artifact_bytes: usize) -> io::Result<usize> {
    let total = artifacts
        .iter()
        .try_fold(0usize, |n, a| n.checked_add(a.bytes.len()).ok_or_else(|| refused("artifact total overflow")))?;
    if total > ARTIFACT_CAP || total > remaining_artifact_bytes {
        return Err(refused("aggregate artifacts cap"));
    }
    Ok(total)
}
/// Returns compact shared FRAME metadata after writing all public artifacts.
/// Caller supplies the actual ModelBinding digest and its already-built tokenizer;
/// this function does not certify a caller-supplied tokenizer's provenance.
pub(crate) fn produce_on_bound_tokenizer(
    tokenizer: &Tokenizer,
    bound_model_digest: &str,
    output: &Path,
    remaining_artifact_bytes: usize,
    reserve: impl FnOnce(usize) -> io::Result<()>,
) -> io::Result<(Value, usize)> {
    if bound_model_digest != MODEL {
        return Err(refused("wrong bound model"));
    }
    check_fresh_output(output)?;
    let (frame, artifacts) = build_artifacts(tokenizer, bound_model_digest)?;
    let total = artifacts_total(&artifacts, remaining_artifact_bytes)?;
    // Atomically reserve the actual serialized total in the caller's shared
    // whole-package budget before writes, including FRAME JSON newline.
    reserve(total)?;
    // All serialization/count/extent admission precedes any file creation.
    write_artifacts(output, artifacts)?;
    Ok((frame, total))
}
