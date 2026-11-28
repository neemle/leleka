//! Loads the pinned model, opens the stack in the mode asked for and serves the scripted workload.
use super::extras::{RequestAt, Tally};
use super::workload::{Plan, Workload};
use super::{
    CancelAt, Driver, InheritedKarArchive, ModelBinding, OriginalServeStack, PathBuf, PrefixBudget, PrefixConfig,
    Qwen4ExpArtifact, Rc, SHARD0, SHARD1, ServeError, Served, StackConfig, Tokenizer, VerifiedGgufFile, dbg_el, env,
    filler, mem_available_mib, number, required_path, rss_mib, serve_one, text, workload,
};
use crate::model_binding::weight_binding::ServedArtifact;
use leleka_cuda_driver::ServingContext;

/// The pinned tokenizer and EOS, the KAR archive and the binding with its expert source.
struct Pinned {
    binding: ModelBinding,
    serving: ServingContext,
    _inherited: InheritedKarArchive,
    tokenizer: Tokenizer,
    eos: u32,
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
fn open_archive(laptop: bool) -> InheritedKarArchive {
    let provenance = required_path("LELEKA_STRA169_KAR_PROVENANCE");
    match env::var_os("LELEKA_LAPTOP_KAR_FILE") {
        Some(path) if laptop => InheritedKarArchive::open_read_only_file(std::path::Path::new(&path), provenance)
            .expect("read-only KAR admission failed"),
        _ => {
            let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
                .expect("missing inherited sealed archive descriptor")
                .parse()
                .expect("invalid descriptor");
            InheritedKarArchive::open(fd, provenance).expect("inherited KAR admission failed")
        }
    }
}
fn load_experts(binding: &mut ModelBinding, laptop: bool) {
    if laptop {
        binding.load_mapped_expert_source().expect("mapped expert source load failed");
    } else {
        binding.load_resident_expert_source().expect("resident expert source load failed");
    }
}
/// Experimental: a serving context of N cells (`LELEKA_LAPTOP_CELLS`). The model binding and the CUDA context are
/// both made for it.
fn laptop_serving() -> ServingContext {
    let Ok(cells) = env::var("LELEKA_LAPTOP_CELLS") else {
        return ServingContext::trained();
    };
    let cells: usize = cells.parse().expect("LELEKA_LAPTOP_CELLS must be a count");
    let serving = ServingContext::new(cells, &Default::default()).expect("serving context refused");
    eprintln!("PFX config: serving context {cells} cells (experimental)");
    serving
}
fn load(laptop: bool) -> Pinned {
    let serving = if laptop { laptop_serving() } else { ServingContext::trained() };
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed");
    let (tokenizer, eos) = pinned_tokenizer(&artifact);
    let inherited = open_archive(laptop);
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        ServedArtifact::new(artifact, serving, std::sync::Arc::new(crate::settings::Settings::from_environment())),
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
        &leleka_model_format::verify_stamp::VerifyPolicy::default(),
    )
    .expect("actual pinned KAR+MTP binding failed");
    load_experts(&mut binding, laptop);
    Pinned { binding, serving, _inherited: inherited, tokenizer, eos }
}
/// The cache the mode asks for: the prefix cache, the conversation cache of the Original, or none.
fn set_mode(config: &mut StackConfig, plan: &Plan) {
    match plan.mode.as_str() {
        "prefix" => {
            let budget = match text("LELEKA_PFX_MIB", "auto").as_str() {
                "auto" => PrefixBudget::Auto,
                other => PrefixBudget::Bytes(other.parse::<u64>().expect("LELEKA_PFX_MIB: auto or MiB") << 20),
            };
            config.prefix = Some(PrefixConfig {
                budget,
                block_tokens: number("LELEKA_PFX_BLOCK", 0),
                laptop: plan.laptop,
                ..PrefixConfig::auto_from_environment()
            });
        }
        "legacy" => {}
        "off" => config.conversation = None,
        other => panic!("LELEKA_PFX_MODE: legacy | prefix | off, not {other}"),
    }
}
fn stack_config(plan: &Plan) -> StackConfig {
    let mut config = StackConfig::new(plan.max_context as i64, &crate::settings::Settings::from_environment());
    config.capacity = plan.capacity;
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.kv_resident = plan.resident;
    if plan.laptop {
        config.cpu_workers = number("LELEKA_LAPTOP_CPU_WORKERS", 7) as i32;
    }
    set_mode(&mut config, plan);
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    eprintln!(
        "PFX stack: capacity={} kv_resident={} max_context={} expert tier {:?}",
        plan.capacity, plan.resident, plan.max_context, config.expert_tier
    );
    config
}

/// The stack under measurement, the workload and what has been counted so far.
pub(super) struct Pfx<'a, 'ctx> {
    pub(super) stack: OriginalServeStack<'a, 'ctx>,
    pub(super) tokenizer: &'a Tokenizer,
    pub(super) eos: u32,
    pub(super) plan: &'a Plan,
    pub(super) w: Workload,
    pub(super) failed: Vec<String>,
    pub(super) tally: Tally,
}
impl Pfx<'_, '_> {
    pub(super) fn tok(&self, s: &str, special: bool) -> Vec<u32> {
        self.tokenizer.encode(s, special).expect("tokenization failed")
    }
    pub(super) fn serve(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cancel_probes: Option<usize>,
        cancel_rounds: Option<usize>,
    ) -> Result<Served, ServeError> {
        serve_one(&mut self.stack, prompt, max_new, self.eos, CancelAt { probes: cancel_probes, rounds: cancel_rounds })
    }
    /// The agent's next step for session `s`: the (synthetic) reply, then a tool output.
    fn advance(&mut self, s: usize) {
        if self.w.sessions[s].turn > 0 {
            let t = self.w.sessions[s].turn;
            let kind = (t % 2) as u8;
            let size = self.w.grow[s][t - 1];
            let mut next = std::mem::take(&mut self.w.sessions[s].prompt);
            next.extend(self.tok(
                &format!(
                    "<tool_call>shell {{\"cmd\": \"cargo test -p mod_{s} --lib\"}}</tool_call><|im_end|>\n\
                     <|im_start|>user\n<tool_response>\n"
                ),
                true,
            ));
            next.extend(filler(self.tokenizer, &mut self.w.rng, kind, size));
            next.extend(self.tok("\n</tool_response><|im_end|>\n<|im_start|>assistant\n", true));
            self.w.sessions[s].prompt = next;
        }
        self.w.sessions[s].turn += 1;
    }
    fn serve_all(&mut self) {
        let sessions_n = self.plan.sessions_n;
        let order = self.w.order.clone();
        let last_of: Vec<usize> = (0..sessions_n).map(|s| order.iter().rposition(|&o| o == s).unwrap_or(0)).collect();
        // the previous prompt of each session, to attribute a request's tokens
        for (i, &s) in order.iter().enumerate() {
            self.advance(s);
            let prompt = self.w.sessions[s].prompt.clone();
            let served = self
                .serve(&prompt, self.plan.max_new, None, None)
                .unwrap_or_else(|e| panic!("PFX request {i} failed: {e:?} health={:?}", self.stack.health()));
            assert_eq!(self.stack.health(), None);
            self.account(i, s, &prompt, &served);
            self.verify(RequestAt { index: i, session: s }, &prompt, &served, last_of[s]);
            if let Some(line) = self.stack.prefix_metrics() {
                eprintln!("PFX-STATS after req={i}: {line}");
            }
        }
    }
}
pub(super) fn run() {
    let _ = dbg_el();
    assert!(env::var("LELEKA_PFX_SMOKE").is_ok_and(|v| v == "yes"), "explicit prefix-cache smoke opt-in required");
    let plan = Plan::from_env();
    let pinned = load(plan.laptop);
    let budget_gib = number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", if plan.laptop { 15 } else { 28 });
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context =
        Rc::new(device.create_context_serving(budget_gib << 30, pinned.serving).expect("bounded Context unavailable"));
    let failed = measure(&plan, &pinned, &context);
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
    assert!(failed.is_empty(), "prefix-cache checks failed: {failed:?}");
}
/// Builds the workload, opens the stack, serves everything and runs the extras; returns the failed checks.
fn measure(plan: &Plan, pinned: &Pinned, context: &Rc<leleka_cuda_driver::Context<'_>>) -> Vec<String> {
    let w = workload::build(plan, &pinned.tokenizer);
    let config = stack_config(plan);
    let stack = match OriginalServeStack::open(&pinned.binding, context.as_ref(), Rc::clone(context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    eprintln!("PFX host memory after open: available_mib={} rss_mib={}", mem_available_mib(), rss_mib());
    let mut pfx = Pfx {
        stack,
        tokenizer: &pinned.tokenizer,
        eos: pinned.eos,
        plan,
        w,
        failed: Vec::new(),
        tally: Tally::default(),
    };
    pfx.serve_all();
    pfx.summary();
    pfx.pool_protocol();
    pfx.cancellation();
    pfx.finish();
    pfx.stack.close().expect("stack cleanup failed");
    pfx.failed
}
