//! Loads the pinned model under the memory governor, opens the serve stack as production starts it and runs the
//! scenario of `LELEKA_MEM_SCENARIO` on it.
use super::{
    CancelAt, Census, Driver, Governor, InheritedKarArchive, MemoryServices, ModelBinding, OriginalServeStack, PathBuf,
    PrefixBudget, PrefixConfig, Qwen4ExpArtifact, Rc, Rng, SHARD0, SHARD1, ServeError, StackConfig, Tokenizer,
    VerifiedGgufFile, census, dbg_el, env, filler, guard, number, print_report, required_path, serve_one, text,
};

/// What the operator asked for.
struct Plan {
    scenario: String,
    abort_gib: u64,
    experts_mapped: bool,
    max_context: usize,
    resident: usize,
    capacity: usize,
    prefix_wish: String,
}
impl Plan {
    fn from_env() -> Plan {
        let scenario = text("LELEKA_MEM_SCENARIO", "inventory");
        let abort_gib = number("LELEKA_MEM_ABORT_GIB", 15) as u64;
        let experts_mapped = text("LELEKA_MEM_EXPERTS", "mapped") == "mapped";
        let max_context = number("LELEKA_ORIGINAL_SERVE_MAX_CONTEXT", 262_144);
        let resident = number("LELEKA_ORIGINAL_SERVE_KV_RESIDENT", 20_480);
        let capacity = number("LELEKA_ORIGINAL_SERVE_CAPACITY", 2048);
        let prefix_wish = text("LELEKA_MEM_PREFIX_MIB", "4096");
        Plan { scenario, abort_gib, experts_mapped, max_context, resident, capacity, prefix_wish }
    }
    /// The prefix budget argument of the production startup: `None` is off, `Some(None)` is auto.
    fn prefix_arg(&self) -> Option<Option<u64>> {
        match self.prefix_wish.as_str() {
            "auto" => Some(None),
            "0" | "off" => None,
            mib => Some(Some(mib.parse::<u64>().expect("LELEKA_MEM_PREFIX_MIB: auto or MiB") << 20)),
        }
    }
}
/// The pinned tokenizer and EOS, the KAR archive and the binding with its expert bank.
struct Loaded {
    binding: ModelBinding,
    _inherited: InheritedKarArchive,
    tokenizer: Tokenizer,
    eos: u32,
    memory: MemoryServices,
    governor: Governor,
    budget_gib: usize,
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
fn open_archive() -> InheritedKarArchive {
    let provenance = required_path("LELEKA_STRA169_KAR_PROVENANCE");
    match env::var_os("LELEKA_MEM_KAR_FILE") {
        Some(path) => InheritedKarArchive::open_read_only_file(std::path::Path::new(&path), provenance)
            .expect("read-only KAR admission failed"),
        None => {
            let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
                .expect("missing inherited sealed archive descriptor")
                .parse()
                .expect("invalid descriptor");
            InheritedKarArchive::open(fd, provenance).expect("inherited KAR admission failed")
        }
    }
}
/// The routed-expert bank of the pinned shard 0, as its header gives it.
fn pinned_bank_bytes() -> u64 {
    leleka_model_format::qwen4exp::routed_expert_bytes(
        &required_path("LELEKA_STRA169_IQ3S_SHARD0"),
        leleka_cuda_driver::FLASH_NEXT.geometry.trunk_layers,
    )
    .expect("the shard 0 header names the expert bank")
}
/// The production startup sequence: plan (or refuse), then lock/guard the memfd, before any model byte is read.
fn start_governor(
    memory: &MemoryServices,
    plan: &Plan,
    inherited: &InheritedKarArchive,
    budget_gib: usize,
) -> Governor {
    let governor = crate::memory_governor::startup(
        memory,
        &crate::memory_governor::StartArgs {
            geometry: leleka_context::geometry::QsaGeometry::TRAINED,
            kv_resident: plan.resident,
            qsa_layers: leleka_cuda_driver::FLASH_NEXT.geometry.dims().qsa_layers(),
            gpu_budget_bytes: (budget_gib as u64) << 30,
            kar_file_backed: Some(inherited.file_backed()),
            kar_sparse_bytes: None,
            expert_source_mapped: plan.experts_mapped,
            expert_bank_bytes: pinned_bank_bytes(),
            prefix: plan.prefix_arg(),
            prompt_cache: 6,
        },
        &crate::settings::Settings::from_environment(),
    )
    .unwrap_or_else(|e| panic!("memory plan refused: {}", e.message));
    crate::memory_governor::guard_archive(&governor, inherited)
        .unwrap_or_else(|e| panic!("memory guard refused: {}", e.message));
    governor
}
fn load_bank(memory: &MemoryServices, binding: &mut ModelBinding, mapped: bool) {
    let bank_stage = crate::memory_governor::begin(memory, "expert bank (resident copy or mappings)", None);
    let bank = if mapped { binding.load_mapped_expert_source() } else { binding.load_resident_expert_source() }
        .expect("expert source load failed");
    crate::memory_governor::end(bank_stage, None);
    crate::memory_governor::account(
        memory,
        crate::memory_governor::InventoryClass {
            component: "expert_bank",
            class: if mapped { "file_mapped" } else { "resident" },
            space: if mapped { leleka_memory::Space::HostMapped } else { leleka_memory::Space::HostPinned },
            when: leleka_memory::When::Startup,
            formula: "routed experts of shard 0 (ResidentExpertSourceReport::charged_bytes)",
        },
        bank.charged_bytes,
    );
    if !mapped {
        crate::memory_governor::drop_file_cache(
            memory,
            &[&required_path("LELEKA_STRA169_IQ3S_SHARD0"), &required_path("LELEKA_STRA169_IQ3S_SHARD1")],
        );
    }
}
fn load(plan: &Plan, memory: MemoryServices) -> Loaded {
    let artifact = pinned_artifact();
    let (tokenizer, eos) = pinned_tokenizer(&artifact);
    let inherited = open_archive();
    let budget_gib = number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28);
    let governor = start_governor(&memory, plan, &inherited, budget_gib);
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
        &leleka_model_format::verify_stamp::VerifyPolicy::default(),
    )
    .expect("actual pinned KAR+MTP binding failed");
    load_bank(&memory, &mut binding, plan.experts_mapped);
    guard(&memory, plan.abort_gib, "after the expert bank");
    Loaded { binding, _inherited: inherited, tokenizer, eos, memory, governor, budget_gib }
}
fn stack_config(plan: &Plan) -> StackConfig {
    let mut config = StackConfig::new(plan.max_context as i64, &crate::settings::Settings::from_environment());
    config.capacity = plan.capacity;
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.kv_resident = plan.resident;
    if plan.experts_mapped {
        config.cpu_workers = number("LELEKA_LAPTOP_CPU_WORKERS", 15) as i32;
    }
    if let Some(arg) = plan.prefix_arg() {
        let budget = match arg {
            None => PrefixBudget::Auto,
            Some(bytes) => PrefixBudget::Bytes(bytes),
        };
        config.prefix = Some(PrefixConfig {
            budget,
            block_tokens: 0,
            laptop: plan.experts_mapped,
            ..PrefixConfig::auto_from_environment()
        });
    }
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    config
}

/// The stack under measurement and what every scenario needs of it.
pub(super) struct Mem<'a, 'ctx> {
    pub(super) stack: OriginalServeStack<'a, 'ctx>,
    pub(super) context: &'a Rc<leleka_cuda_driver::Context<'ctx>>,
    pub(super) memory: MemoryServices,
    pub(super) governor: Governor,
    tokenizer: &'a Tokenizer,
    pub(super) eos: u32,
    pub(super) abort_gib: u64,
    pub(super) max_context: usize,
    pub(super) rng: Rng,
    pub(super) system: Vec<u32>,
    pub(super) failed: Vec<String>,
}
impl Mem<'_, '_> {
    pub(super) fn tok(&self, s: &str) -> Vec<u32> {
        self.tokenizer.encode(s, true).expect("tokenization failed")
    }
    pub(super) fn filler(&mut self, kind: u8, tokens: usize) -> Vec<u32> {
        filler(self.tokenizer, &mut self.rng, kind, tokens)
    }
    pub(super) fn serve(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cancel_probes: Option<usize>,
        cancel_rounds: Option<usize>,
    ) -> Result<(Vec<i32>, f64, f64, usize), ServeError> {
        serve_one(&mut self.stack, prompt, max_new, self.eos, CancelAt { probes: cancel_probes, rounds: cancel_rounds })
    }
    pub(super) fn guard(&self, what: &str) {
        guard(&self.memory, self.abort_gib, what);
    }
    pub(super) fn census(&self) -> Census {
        census(self.context.as_ref())
    }
    pub(super) fn census_line(&self, tag: &str) {
        eprintln!("MEM-CENSUS {tag} {}", serde_json::to_string(&self.census()).unwrap());
    }
    /// A prompt of the system text, `user` and `size` tokens of filler of `kind`, ending in the assistant turn.
    pub(super) fn prompt(&mut self, user: &str, kind: u8, size: usize) -> Vec<u32> {
        let mut prompt = self.system.clone();
        prompt.extend(self.tok(user));
        prompt.extend(self.filler(kind, size));
        prompt.extend(self.tok("<|im_end|>\n<|im_start|>assistant\n"));
        prompt
    }
    /// The same, with filler up to a prompt of about `target` tokens.
    pub(super) fn prompt_for(&mut self, user: &str, kind: u8, target: usize) -> Vec<u32> {
        let mut prompt = self.system.clone();
        prompt.extend(self.tok(user));
        let size = target.saturating_sub(prompt.len() + 8);
        prompt.extend(self.filler(kind, size));
        prompt.extend(self.tok("<|im_end|>\n<|im_start|>assistant\n"));
        prompt
    }
    fn scenario(&mut self, scenario: &str) {
        match scenario {
            "inventory" => self.inventory(),
            "soak" => self.soak(),
            "shed" => self.shed(),
            "leak" => self.leak(),
            "reader" => self.reader(),
            other => panic!("LELEKA_MEM_SCENARIO: inventory | soak | shed | reader | leak, not {other}"),
        }
    }
}
fn new_mem<'a, 'ctx>(
    plan: &Plan,
    loaded: &'a Loaded,
    stack: OriginalServeStack<'a, 'ctx>,
    context: &'a Rc<leleka_cuda_driver::Context<'ctx>>,
) -> Mem<'a, 'ctx> {
    let mut mem = Mem {
        stack,
        context,
        memory: loaded.memory.clone(),
        governor: loaded.governor.clone(),
        tokenizer: &loaded.tokenizer,
        eos: loaded.eos,
        abort_gib: plan.abort_gib,
        max_context: plan.max_context,
        rng: Rng(0x5eed_1234_abcd_0042),
        system: Vec::new(),
        failed: Vec::new(),
    };
    let mut system =
        mem.tok("<|im_start|>system\nYou are a coding agent. Tools: shell, apply_patch, read_file, search.\n");
    system.extend(mem.filler(0, 2000));
    system.extend(mem.tok("<|im_end|>\n"));
    mem.system = system;
    mem
}
/// Opens the stack, takes the idle measurements, runs the scenario and the closing measurements.
fn measure(plan: &Plan, loaded: &Loaded, context: &Rc<leleka_cuda_driver::Context<'_>>) -> Vec<String> {
    let mut config = stack_config(plan);
    config.memory = loaded.memory.clone();
    let stack = match OriginalServeStack::open(&loaded.binding, context.as_ref(), Rc::clone(context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    guard(&loaded.memory, plan.abort_gib, "after the stack opened");
    let governor = &loaded.governor;
    governor.sample_now();
    print_report(&loaded.memory, "idle");
    eprintln!("MEM-CENSUS idle {}", serde_json::to_string(&census(context.as_ref())).unwrap());
    // the stack opens in the "plan -> open -> report" order production uses; also the residency of the memfd right now
    let swapped = governor.residency_tick();
    eprintln!("MEM-ARCHIVE swapped_bytes={swapped}");
    let mut mem = new_mem(plan, loaded, stack, context);
    mem.scenario(&plan.scenario);
    guard(&loaded.memory, plan.abort_gib, "end");
    mem.census_line("end");
    eprintln!("MEM-RESULT scenario={} failed={:?}", plan.scenario, mem.failed);
    mem.stack.close().expect("stack cleanup failed");
    mem.failed
}
pub(super) fn run() {
    let _ = dbg_el();
    assert!(env::var("LELEKA_MEM_SMOKE").is_ok_and(|v| v == "yes"), "explicit memory smoke opt-in required");
    let plan = Plan::from_env();
    let memory = MemoryServices::new();
    guard(&memory, plan.abort_gib, "before the load");
    let loaded = load(&plan, memory);
    let budget_gib = loaded.budget_gib;
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));
    crate::memory_governor::check_vram(&loaded.governor, context.as_ref(), (budget_gib as u64) << 30)
        .unwrap_or_else(|e| panic!("vram refused: {}", e.message));
    let failed = measure(&plan, &loaded, &context);
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
    assert!(failed.is_empty(), "memory smoke checks failed: {failed:?}");
}
