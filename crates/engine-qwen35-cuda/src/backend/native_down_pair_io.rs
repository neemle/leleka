//! Files, environment, request framing and counters shared by the PUBLIC pair proofs.
//! Included by `native_down_candidate_only.rs` and `native_down_public_pair.rs` (each owns its copy of the state).
use super::{
    CacheCounts, Digest, GenerationRequest, OpenOptions, OpenOptionsExt, Ordering, PathBuf, Read, Sha256, Tokenizer,
    Value, Write, env, json, prepare_prompt, public_renderer,
};

pub(super) const ARTIFACT_CAP: usize = 16 * 1024 * 1024;
pub(super) static ARTIFACT_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) const DEVICE_BUDGET: usize = 28 * 1024 * 1024 * 1024;
pub(super) const CAP: u32 = 32;
const INSTRUCTIONS: &str = "Use only the public document. Preserve the requested word order.";
const SEQUENCE: &str = "Return this public sequence once, without explanation: amber birch cedar delta elm fern \
    grove hazel iris jade kelp lake moss north oak pine quartz reed sage thyme umber vale willow xenon yew zinc \
    amber birch cedar delta elm fern.";
const METADATA_KEYS: [&str; 8] = [
    "engine_source_sha256",
    "evaluation_binary_sha256",
    "gpu",
    "driver",
    "cuda",
    "power_limit_w",
    "clocks",
    "context_tokens",
];

pub(super) fn reserve_artifacts(bytes: usize) -> std::io::Result<()> {
    ARTIFACT_BYTES
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            current.checked_add(bytes).filter(|next| *next <= ARTIFACT_CAP)
        })
        .map(|_| ())
        .map_err(|_| std::io::Error::other("whole public pair artifact cap exceeded"))
}
pub(super) fn path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).expect("missing ROOT-owned public pair path")
}
pub(super) fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}
pub(super) fn save(root: &std::path::Path, name: &str, value: &Value) {
    let bytes = serde_json::to_vec(value).expect("public pair JSON encoding failed");
    assert!(bytes.len() <= 1024 * 1024);
    reserve_artifacts(bytes.len().checked_add(1).expect("JSON newline extent overflow"))
        .expect("whole public pair serialized budget exceeded");
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(root.join(name))
        .expect("fresh public pair output required");
    f.write_all(&bytes).unwrap();
    f.write_all(b"\n").unwrap();
    f.sync_data().unwrap();
}
/// Reads a sealed regular file of at most `limit` bytes; `what` is the refusal message of the open.
pub(super) fn sealed_bytes(env_name: &str, limit: usize, what: &str) -> Vec<u8> {
    let mut f = OpenOptions::new().read(true).custom_flags(0x20000 | 0x800).open(path(env_name)).expect(what);
    assert!(f.metadata().unwrap().is_file());
    let mut bytes = Vec::new();
    std::io::Read::by_ref(&mut f).take(limit as u64 + 1).read_to_end(&mut bytes).unwrap();
    assert!(bytes.len() <= limit);
    bytes
}
pub(super) fn cache(
    m: crate::qwen_forward::moe_weight_cache::WeightCacheCounters,
    d: crate::qwen_forward::dense_weight_cache::DenseCacheCounters,
) -> CacheCounts {
    CacheCounts {
        expert_hits: m.hits,
        expert_misses: m.misses,
        expert_source_bytes: m.read_bytes,
        expert_upload_bytes: m.upload_bytes,
        expert_eviction_bytes: m.eviction_bytes,
        dense_hits: d.hits,
        dense_source_bytes: d.read_bytes,
        dense_upload_bytes: d.upload_bytes,
    }
}
pub(super) fn cache_json(c: CacheCounts) -> Value {
    json!({
        "expert_hits":c.expert_hits,"expert_misses":c.expert_misses,"expert_source_bytes":c.expert_source_bytes,
        "expert_upload_bytes":c.expert_upload_bytes,"expert_eviction_bytes":c.expert_eviction_bytes,
        "dense_hits":c.dense_hits,"dense_source_bytes":c.dense_source_bytes,"dense_upload_bytes":c.dense_upload_bytes
    })
}
fn document(lines: usize) -> String {
    let mut document =
        String::from("PUBLIC deterministic evaluation document; no private agent content.\nTicket LV-17 is READY.\n");
    for index in 0..lines {
        document.push_str(&format!("Record {index}: LV-17 has priority 3; status READY; owner PUBLIC.\n"));
    }
    document.push_str(SEQUENCE);
    document
}
fn render(document: &str) -> String {
    let message = |role, content| public_renderer::Message { role, content, reasoning: None, parts: None };
    public_renderer::render(
        &[message(public_renderer::Role::System, INSTRUCTIONS), message(public_renderer::Role::User, document)],
        public_renderer::Effort::None,
    )
    .expect("actual daemon public renderer refused")
}
fn canonical(document: &str) -> Value {
    json!({"model":"pinned-native-model","instructions":INSTRUCTIONS,"input":document,"tools":[],
        "max_output_tokens":CAP,"temperature":0,"stream":true,"store":false})
}
pub(super) fn request(tokenizer: &Tokenizer) -> (GenerationRequest, Vec<u32>, Value) {
    for lines in 1..=64 {
        let document = document(lines);
        let prompt = render(&document);
        let req = GenerationRequest {
            request_id: "public-paired-owner-generation".into(),
            prompt,
            max_output_tokens: CAP,
            temperature_milli: 0,
            sampling: Default::default(),
        };
        let ids = prepare_prompt(tokenizer, &req, 262144).expect("actual pinned tokenizer refused public frame");
        if (193..=256).contains(&ids.len()) {
            return (req, ids, canonical(&document));
        }
        assert!(
            ids.len() <= 256,
            "public framing jumped past the predeclared193..256 intake; do not fit a token surrogate"
        );
    }
    panic!("public framed193..256 token request unavailable");
}
pub(super) fn metadata() -> Value {
    let b = sealed_bytes("LELEKA_STRA169_PAIR_METADATA", 16384, "ROOT public measurement metadata required");
    assert_eq!(
        sha(&b),
        env::var("LELEKA_STRA169_PAIR_METADATA_SHA").expect("ROOT exact public metadata digest required")
    );
    let value: Value = serde_json::from_slice(&b).unwrap();
    let o = value.as_object().expect("public metadata object required");
    for key in METADATA_KEYS {
        assert!(o.get(key).is_some_and(|v| !v.is_null()), "actual hardware/profile metadata required");
    }
    assert!(o.keys().all(|k| METADATA_KEYS.contains(&k.as_str())));
    assert_eq!(o["context_tokens"], json!(262144));
    value
}
/// The keys of `extra` added to the object `base`.
pub(super) fn merged(mut base: Value, extra: Value) -> Value {
    let (Some(target), Some(source)) = (base.as_object_mut(), extra.as_object()) else {
        panic!("JSON objects required")
    };
    target.extend(source.iter().map(|(key, value)| (key.clone(), value.clone())));
    base
}
