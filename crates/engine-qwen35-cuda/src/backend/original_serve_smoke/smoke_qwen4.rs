//! The first greedy run of Qwen4-35B on a device: no KAR archive (the PLE rows come from the GGUF shard), the
//! routed experts as read-only mappings of the shards, the converted draft pack, and every routed expert on the
//! GPU (the model has no native CPU expert kernels).
//!
//! * `LELEKA_ORIGINAL_SERVE_SMOKE=yes` and `LELEKA_ORIGINAL_SERVE_GGUF_PLE=1`   explicit opt-ins;
//! * `LELEKA_QWEN4_DIR`, `LELEKA_QWEN4_SHA256`   the shard directory and both shard digests (comma separated);
//! * `LELEKA_Q4_MTP_PACK`, `LELEKA_Q4_MTP_STAGING`   the converted draft pack and its staging directory;
//! * `LELEKA_EXPERT_WEIGHTS_DIR` / `_ARM`      routed experts from weight files instead of the GGUF;
//! * `LELEKA_Q4_PROMPT_IDS` (comma separated token ids) or `LELEKA_Q4_PROMPT` (text, tokenized by the model's own
//!   tokenizer); `LELEKA_Q4_MAX_NEW` (default 16);
//! * `LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto` and the other `LELEKA_ORIGINAL_SERVE_*` settings of the other smokes.
use super::{
    ModelBinding, PathBuf, Qwen4ExpArtifact, StackConfig, Tokenizer, VerifiedGgufFile, collect, dbg_el, env,
    env_or, open_stack, optin, report_timing, request, required_path,
};
use super::{Driver, Rc};
use crate::model_binding::weight_binding::ServedArtifact;
use leleka_cuda_driver::{QWEN4_35B, ServingContext};

/// The shards of `LELEKA_QWEN4_DIR` in name order with the digests of `LELEKA_QWEN4_SHA256`.
fn shards() -> [VerifiedGgufFile; 2] {
    let directory = required_path("LELEKA_QWEN4_DIR");
    let digests = env::var("LELEKA_QWEN4_SHA256").expect("LELEKA_QWEN4_SHA256 gives both shard digests");
    let digests: Vec<&str> = digests.split(',').collect();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(directory)
        .expect("the shard directory is readable")
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "gguf"))
        .collect();
    paths.sort();
    assert_eq!((paths.len(), digests.len()), (2, 2));
    std::array::from_fn(|number| {
        VerifiedGgufFile::open(&paths[number], &format!("sha256:{}", digests[number]))
            .expect("the shard has its digest")
    })
}

/// The binding of the shards under the Qwen4-35B kernel set, with the draft pack and the mapped expert source.
fn binding_and_tokenizer() -> (ModelBinding, Tokenizer, u32) {
    let [first, second] = shards();
    let mut artifact = Qwen4ExpArtifact::bind(first, second).expect("the published shards bind");
    let operator = crate::settings::Settings::from_environment();
    if let Some(weights) = crate::model_binding::expert_weights::request(&operator).expect("expert weight options") {
        let trunk = QWEN4_35B.geometry.trunk_layers;
        weights.attach(&mut artifact, trunk).expect("the expert weight files attach");
    }
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .expect("the model's tokenizer builds");
    let eos = *metadata.special_ids.get("tokenizer.ggml.eos_token_id").expect("the header names the EOS");
    let serving = qwen4_serving();
    let settings = std::sync::Arc::new(crate::settings::Settings::from_environment());
    let served = ServedArtifact::new(artifact, serving, settings);
    let mut binding = ModelBinding::from_artifact_with_pinned_mtp(
        served,
        &required_path("LELEKA_Q4_MTP_PACK"),
        &required_path("LELEKA_Q4_MTP_STAGING"),
    )
    .expect("the shards and the converted draft pack bind");
    let report = binding.load_mapped_expert_source().expect("the expert source maps");
    eprintln!("DBG[{:.0}s] qwen4: expert source {report:?}", dbg_el());
    (binding, tokenizer, eos)
}

/// The prompt ids: `LELEKA_Q4_PROMPT_IDS`, else the tokens of `LELEKA_Q4_PROMPT` (default a one-line fact).
fn prompt_ids(tokenizer: &Tokenizer) -> Vec<u32> {
    if let Ok(list) = env::var("LELEKA_Q4_PROMPT_IDS") {
        return list.split(',').map(|id| id.trim().parse().expect("a token id")).collect();
    }
    let text = env::var("LELEKA_Q4_PROMPT").unwrap_or_else(|_| "The capital of France is".to_owned());
    tokenizer.encode(&text, false).expect("the prompt tokenizes")
}

/// The stack settings of the run: no conversation cache, the expert tier from the environment with the defaults of a
/// model without CPU expert kernels.
fn stack_config() -> StackConfig {
    let mut config =
        StackConfig::new(env_or("LELEKA_SMOKE_MAX_CONTEXT", 4096), &crate::settings::Settings::from_environment());
    config.capacity = env_or("LELEKA_ORIGINAL_SERVE_CAPACITY", 1024);
    config.conversation = None;
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* setting")
        .for_kernel_set(&leleka_cuda_driver::QWEN4_35B);
    eprintln!("DBG qwen4: expert tier {:?}", config.expert_tier);
    config
}

/// The requests of the run: `LELEKA_Q4_PROMPT_LIST` (requests separated by `;`, each `max_new:id,id,..` or
/// `max_new:@text` with `\n` for a newline, the text tokenized with its special tokens), else the one request of
/// `prompt_ids` with `LELEKA_Q4_MAX_NEW` new tokens. One load serves them all, each from a reset.
fn requests(tokenizer: &Tokenizer) -> Vec<(usize, Vec<u32>)> {
    let Ok(list) = env::var("LELEKA_Q4_PROMPT_LIST") else {
        return vec![(env_or("LELEKA_Q4_MAX_NEW", 16), prompt_ids(tokenizer))];
    };
    list.split(';')
        .filter(|item| !item.trim().is_empty())
        .map(|item| {
            let (count, ids) = item.split_once(':').expect("a request is max_new:id,id,..");
            let ids = match (ids.strip_prefix('@'), ids.strip_prefix('<')) {
                (Some(text), _) => {
                    tokenizer.encode(&text.replace("\\n", "\n"), true).expect("the prompt tokenizes")
                }
                (None, Some(path)) => {
                    let text = std::fs::read_to_string(path).expect("the prompt file is readable");
                    tokenizer.encode(&text, true).expect("the prompt tokenizes")
                }
                (None, None) => ids.split(',').map(|id| id.trim().parse().expect("a token id")).collect(),
            };
            (count.trim().parse().expect("max_new is a number"), ids)
        })
        .collect()
}

/// `LELEKA_Q4_FORCE_LIST`: teacher-forced passes over texts, each `prefix:count:path` (separated by `;`). The first
/// `prefix` tokens of the file are the prompt and the next `count` are decoded along the text (`quality_force`), so the
/// `LELEKA_TRACE_LOGPROBS` rows give the model's distribution at every position of one fixed text.
fn forced_requests(stack: &mut super::OriginalServeStack<'_, '_>, (tokenizer, eos): (&Tokenizer, u32)) {
    let Ok(list) = env::var("LELEKA_Q4_FORCE_LIST") else { return };
    for (number, item) in list.split(';').filter(|item| !item.is_empty()).enumerate() {
        let mut parts = item.splitn(3, ':');
        let mut next = || parts.next().expect("a forced pass is prefix:count:path");
        let (prefix, count): (usize, usize) =
            (next().parse().expect("prefix is a number"), next().parse().expect("count is a number"));
        let text = std::fs::read_to_string(next()).expect("the forced text is readable");
        let ids = tokenizer.encode(&text, false).expect("the forced text tokenizes");
        assert!(prefix > 0 && prefix < ids.len(), "the prefix must be inside the text ({} tokens)", ids.len());
        let end = ids.len().min(prefix + count);
        eprintln!("FORCED {number} begin: prefix {prefix}, forced {}, of {} text tokens", end - prefix, ids.len());
        eprintln!("FORCED {number} ids: {:?}", &ids[..end]);
        crate::qwen_forward::quality_force::set(Some(ids[..end].iter().map(|&id| id as i32).collect()));
        let (outcome, tokens) = collect(stack, &request(&ids[..prefix], end - prefix, None, eos));
        crate::qwen_forward::quality_force::set(None);
        report_timing(stack, "forced", tokens.len());
        eprintln!("FORCED {number} end: {outcome:?}, produced {}", tokens.len());
    }
}

/// Every request of the run, one after the other.
fn greedy_requests(stack: &mut super::OriginalServeStack<'_, '_>, (tokenizer, eos): (&Tokenizer, u32)) {
    for (number, (max_new, prompt)) in requests(tokenizer).into_iter().enumerate() {
        eprintln!("REQUEST {number}: {} prompt ids, {max_new} new", prompt.len());
        greedy_request(stack, (tokenizer, eos), &prompt, max_new);
    }
}

/// One greedy request over `prompt`; reports the ids, the text and the timing.
fn greedy_request(
    stack: &mut super::OriginalServeStack<'_, '_>,
    (tokenizer, eos): (&Tokenizer, u32),
    prompt: &[u32],
    max_new: usize,
) {
    eprintln!("DBG qwen4: prompt ids ({}): {prompt:?}", prompt.len());
    let (outcome, tokens) = collect(stack, &request(prompt, max_new, None, eos));
    eprintln!("DBG[{:.0}s] qwen4: outcome {outcome:?}", dbg_el());
    eprintln!("DBG qwen4: output ids ({}): {tokens:?}", tokens.len());
    report_timing(stack, "qwen4", tokens.len());
    let ids: Vec<u32> = tokens.iter().map(|&token| token as u32).collect();
    eprintln!("DBG qwen4: output text {:?}", tokenizer.decode(&ids));
    outcome.expect("the greedy request failed");
}

/// The serving context of the launch: the KV session is sized for `LELEKA_SMOKE_CONTEXT_TOKENS` (the user's context
/// option; default the profile's `placement.context_tokens`), admitted as the backend start admits it.
fn qwen4_serving() -> ServingContext {
    let tokens = env_or("LELEKA_SMOKE_CONTEXT_TOKENS", QWEN4_35B.placement.context_tokens);
    let budget = env_or::<u64>("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28) << 30;
    match crate::serving::admit_context_tokens(tokens, budget) {
        Ok(serving) => serving.with_kernel_set(&QWEN4_35B),
        Err(refusal) => panic!("a context of {tokens} tokens is not served: {refusal}"),
    }
}

/// A bounded Context on device 0 that runs the kernels of Qwen4-35B (the context selects the module images of the
/// process: `create_context` alone would select Flash-Next's), runs `body` on it and closes it.
fn with_qwen4_context<R>(budget_gib: usize, body: impl FnOnce(&Rc<leleka_cuda_driver::Context<'_>>) -> R) -> R {
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let serving = qwen4_serving();
    let context = Rc::new(device.create_context_serving(budget_gib << 30, serving).expect("bounded Context"));
    let result = body(&context);
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
    result
}

pub(super) fn run() {
    let _ = dbg_el();
    optin();
    let (binding, tokenizer, eos) = binding_and_tokenizer();
    with_qwen4_context(env_or("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28), |context| {
        let mut stack = open_stack(&binding, context, stack_config());
        eprintln!("DBG[{:.0}s] qwen4: stack open", dbg_el());
        forced_requests(&mut stack, (&tokenizer, eos));
        greedy_requests(&mut stack, (&tokenizer, eos));
        stack.close().expect("stack cleanup failed");
    });
}
