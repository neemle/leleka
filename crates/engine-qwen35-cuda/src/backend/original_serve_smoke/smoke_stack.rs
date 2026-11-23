//! The pinned model, the Context and the Original serve stack the smokes of `backend_original_serve_smoke.rs`
//! run on, and the helpers they share.
use super::{
    Driver, InheritedKarArchive, ModelBinding, OriginalServeStack, Qwen4ExpArtifact, Rc, SHARD0, SHARD1, ServeError,
    ServeRequest, StackConfig, Tokenizer, VerifiedGgufFile, dbg_el, env, required_path,
};
use crate::qwen_forward::original_serve_engine::ServeOutcome;
use std::str::FromStr;

/// The explicit opt-in of the smokes (one GPU, one load).
pub(super) fn optin() {
    assert!(
        env::var("LELEKA_ORIGINAL_SERVE_SMOKE").is_ok_and(|value| value == "yes"),
        "explicit Original serve smoke opt-in required"
    );
}
/// The value of `name` when it is set and parses, else `default`.
pub(super) fn env_or<T: FromStr>(name: &str, default: T) -> T {
    env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
/// The value of `name` as a count: unset is `default`, unparsable is a refusal.
pub(super) fn number(name: &str, default: usize) -> usize {
    env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a count"))).unwrap_or(default)
}
/// The tokens as comma-separated ids.
pub(super) fn ids<T: ToString>(tokens: &[T]) -> String {
    tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
}
/// A seeded agent-style sampler: temperature 0.7, top-k 20, top-p 0.95, repeat penalty 1.1 over 64.
pub(super) fn agent_sampler() -> leleka_sampler_ref::SamplerParams {
    leleka_sampler_ref::SamplerParams {
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        temperature: 0.7,
        min_keep: 1,
        penalty_last_n: 64,
        penalty_repeat: 1.1,
        penalty_freq: 0.0,
        penalty_present: 0.0,
        seed: 1234,
        counter: 0,
        greedy: false,
    }
}
/// The pinned tokenizer, EOS, inherited archive and binding (with its resident expert source).
pub(super) struct Pinned {
    pub(super) binding: ModelBinding,
    pub(super) _inherited: InheritedKarArchive,
    pub(super) tokenizer: Tokenizer,
    pub(super) eos: u32,
}
fn pinned_artifact() -> Qwen4ExpArtifact {
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
    Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed")
}
fn pinned_tokenizer(artifact: &Qwen4ExpArtifact) -> (Tokenizer, u32) {
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .expect("verified tokenizer construction failed");
    let eos = *metadata.special_ids.get("tokenizer.ggml.eos_token_id").expect("verified EOS absent");
    (tokenizer, eos)
}
/// `announce` prints the progress lines of the main smoke around the resident expert source load.
pub(super) fn open_pinned(announce: bool) -> Pinned {
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let artifact = pinned_artifact();
    let (tokenizer, eos) = pinned_tokenizer(&artifact);
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited KAR admission failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
        &leleka_model_format::verify_stamp::VerifyPolicy::default(),
    )
    .expect("actual pinned KAR+MTP binding failed");
    if announce {
        eprintln!("DBG[{:.0}s] smoke: binding ready, loading resident expert source", dbg_el());
    }
    let resident = binding.load_resident_expert_source().expect("resident expert source load failed");
    if announce {
        eprintln!("DBG[{:.0}s] smoke: resident expert source loaded: {resident:?}", dbg_el());
    }
    Pinned { binding, _inherited: inherited, tokenizer, eos }
}
/// Creates a bounded Context on device 0, runs `body` on it and closes it.
pub(super) fn with_context<R>(budget_gib: usize, body: impl FnOnce(&Rc<leleka_cuda_driver::Context<'_>>) -> R) -> R {
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));
    let result = body(&context);
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
    result
}
pub(super) fn open_stack<'a, 'ctx>(
    binding: &'a ModelBinding,
    context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
    config: StackConfig,
) -> OriginalServeStack<'a, 'ctx> {
    match OriginalServeStack::open(binding, context.as_ref(), Rc::clone(context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    }
}
/// Serves `request` and collects the committed tokens; nothing cancels it.
pub(super) fn collect(
    stack: &mut OriginalServeStack<'_, '_>,
    request: &ServeRequest,
) -> (Result<ServeOutcome, ServeError>, Vec<i32>) {
    let mut tokens = Vec::new();
    let result = stack.serve(
        request,
        &mut |round| {
            tokens.extend_from_slice(round);
            Ok(())
        },
        &mut || false,
    );
    (result, tokens)
}
