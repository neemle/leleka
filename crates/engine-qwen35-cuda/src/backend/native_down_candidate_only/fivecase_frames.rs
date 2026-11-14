//! Private CPU-only framing on the caller's already admitted tokenizer.
//! No model load, generation, expected outputs or state/capability publication.
use super::{
    CAP, GenerationRequest, Inputs, MODEL_DIGEST, OpenOptions, OpenOptionsExt, PathBuf, Read, Tokenizer, Value, env,
    json, path, prepare_prompt, public_renderer, request, save, sha,
};
use std::os::unix::fs::{MetadataExt, PermissionsExt};

const BASE_FRAME_SHA: &str = "9512d4883fca31282206c3a03c8d4d3f3085b5c1dfedd998c8957061e01514e4";
const CASE_IDS: [&str; 5] = ["case-1", "case-2", "case-3", "case-4", "case-5"];
const VARIANTS: [&str; 4] = [
    "PUBLIC BIRCH evaluation case.",
    "PUBLIC CEDAR evaluation case.",
    "PUBLIC HAZEL evaluation case.",
    "PUBLIC WILLOW evaluation case.",
];
const JSON_CAP: usize = 65_536;

fn seal_json(root: &std::path::Path, name: &str, value: &Value, uid: u32) -> (PathBuf, String) {
    let mut expected = serde_json::to_vec(value).expect("public frame serialization refused");
    expected.push(b'\n');
    assert!(expected.len() <= JSON_CAP);
    // Original create_new0600/write/newline/sync_data and shared16MiB budget.
    save(root, name, value);
    let file = root.join(name);
    let mut opened =
        OpenOptions::new().read(true).custom_flags(0x20000 | 0x800).open(&file).expect("new public frame unavailable");
    let metadata = opened.metadata().unwrap();
    assert!(metadata.is_file() && metadata.uid() == uid);
    assert_eq!(metadata.len(), expected.len() as u64);
    let mut actual = Vec::new();
    Read::by_ref(&mut opened).take((JSON_CAP + 1) as u64).read_to_end(&mut actual).unwrap();
    assert_eq!(actual, expected, "written public frame differs from serialization");
    opened.set_permissions(std::fs::Permissions::from_mode(0o400)).unwrap();
    opened.sync_all().unwrap();
    let sealed = opened.metadata().unwrap();
    assert!(sealed.is_file() && sealed.uid() == uid && sealed.mode() & 0o777 == 0o400);
    assert_eq!(sealed.len(), actual.len() as u64);
    (file, sha(&actual)) // FULL actual bytes, including original newline
}

/// The fresh, owner-only frames directory under the operator's output root; returns it with the owner's uid.
fn fresh_frames_root() -> (PathBuf, u32) {
    assert_eq!(env::var("LELEKA_STRA169_RUN_FIVE_PUBLIC_CASES").as_deref(), Ok("yes"));
    let owner_root = path("LELEKA_STRA169_PAIR_OUTPUT");
    assert!(owner_root.is_absolute());
    assert_eq!(owner_root.canonicalize().unwrap(), owner_root);
    let owner = std::fs::symlink_metadata(&owner_root).unwrap();
    assert!(owner.is_dir() && owner.mode() & 0o777 == 0o700);
    let root = owner_root.join("FIVE-PUBLIC-FRAMES");
    std::fs::create_dir(&root).expect("fresh public frames directory required");
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    let directory = std::fs::symlink_metadata(&root).unwrap();
    assert!(directory.is_dir() && directory.uid() == owner.uid());
    assert_eq!(root.canonicalize().unwrap(), root);
    (root, owner.uid())
}

/// Variant `index` of the public document under its own instruction prefix.
fn variant_request(tokenizer: &Tokenizer, document: &str, index: usize) -> (GenerationRequest, Vec<u32>) {
    let instructions = format!("{} Use only the public document. Preserve the requested word order.", VARIANTS[index]);
    let prompt = public_renderer::render(
        &[
            public_renderer::Message {
                role: public_renderer::Role::System,
                content: &instructions,
                reasoning: None,
                parts: None,
            },
            public_renderer::Message {
                role: public_renderer::Role::User,
                content: document,
                reasoning: None,
                parts: None,
            },
        ],
        public_renderer::Effort::None,
    )
    .expect("actual public renderer refused frame variant");
    let req = GenerationRequest {
        request_id: CASE_IDS[index + 1].into(),
        prompt,
        max_output_tokens: CAP,
        temperature_milli: 0,
        sampling: Default::default(),
    };
    let ids = prepare_prompt(tokenizer, &req, 262144).expect("actual admitted tokenizer refused public frame variant");
    (req, ids)
}

/// The five genuine requests: case 1 is the ENTIRE original request producer, without a new template or guessed
/// tokens; the others reuse only its sanitized public document.
fn build_requests(inputs: &Inputs<'_, '_, '_>) -> Vec<(GenerationRequest, Vec<u32>)> {
    let (original, original_ids, canonical) = request(inputs.tokenizer);
    assert_eq!(original_ids.len(), 202);
    assert_eq!(original.max_output_tokens, CAP);
    assert_eq!(original.temperature_milli, 0);
    let document = canonical["input"].as_str().expect("public source document missing");
    let mut requests = vec![(original, original_ids)];
    for index in 0..VARIANTS.len() {
        requests.push(variant_request(inputs.tokenizer, document, index));
    }
    requests
}

/// Check all five genuine products BEFORE writing the first frame. The frozen consumer later independently
/// re-tokenizes every frame again.
fn check_requests(requests: &[(GenerationRequest, Vec<u32>)]) {
    assert_eq!(requests.len(), CASE_IDS.len());
    for (index, (req, ids)) in requests.iter().enumerate() {
        assert!((1..2048).contains(&ids.len()));
        assert!(ids.iter().all(|id| *id < 248320));
        assert!(!req.prompt.is_empty() && !req.prompt.contains('\0'));
        assert_eq!(req.max_output_tokens, 32);
        assert_eq!(req.temperature_milli, 0);
        assert!(requests[..index].iter().all(|(old, old_ids)| old.prompt != req.prompt && old_ids != ids));
    }
}

/// Seal `FRAME-n.json` of one request; returns its manifest entry.
fn write_frame(
    root: &std::path::Path,
    uid: u32,
    renderer: &str,
    (index, req, ids): (usize, &GenerationRequest, &[u32]),
) -> Value {
    let frame = json!({"renderer_source_sha256":renderer,"framed_prompt":req.prompt,
        "framed_prompt_sha256":sha(req.prompt.as_bytes()),"input_token_ids":ids,
        "framed_count":ids.len(),"model_digest":MODEL_DIGEST,
        "max_output_tokens":CAP,"temperature_milli":0});
    let (file, digest) = seal_json(root, &format!("FRAME-{}.json", index + 1), &frame, uid);
    let mut raw = Vec::new();
    raw.try_reserve_exact(ids.len().checked_mul(4).expect("public IDs byte extent overflow"))
        .expect("public IDs allocation refused");
    for id in ids {
        raw.extend_from_slice(&id.to_le_bytes());
    }
    let wire = format!("GEN 32 {}\n", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    assert!(wire.len() <= 32768);
    json!({"ordinal":index,"case_id":CASE_IDS[index],"frame_file":file,
        "frame_sha256":digest,"framed_count":ids.len(),"input_ids_sha256":sha(&raw),
        "wire_sha256":sha(wire.as_bytes()),"wire_bytes":wire.len()})
}

pub(super) fn prepare(inputs: &Inputs<'_, '_, '_>) -> (PathBuf, String) {
    let (root, uid) = fresh_frames_root();
    let requests = build_requests(inputs);
    let renderer = sha(include_bytes!("../../../../gateway-text/src/prompt.rs"));
    check_requests(&requests);
    let entries: Vec<Value> = requests
        .iter()
        .enumerate()
        .map(|(index, (req, ids))| write_frame(&root, uid, &renderer, (index, req, ids)))
        .collect();
    let manifest = json!({"schema":1,"case_count":5,"baseline_frame_sha256":BASE_FRAME_SHA,
        "model_digest":MODEL_DIGEST,"renderer_source_sha256":renderer,"cases":entries});
    assert!(serde_json::to_vec(&manifest).unwrap().len() <= 32768);
    let sealed = seal_json(&root, "CASE-MANIFEST.json", &manifest, uid);
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o500)).unwrap();
    assert_eq!(std::fs::symlink_metadata(&root).unwrap().mode() & 0o777, 0o500);
    sealed
}
