//! Request-level surface of OriginalServeStack: stack health, `serve`, following the memory governor between
//! requests, registering allocation classes with the memory inventory, and the speculative window arms.

use super::{
    Error, ExpertTierConfig, OriginalServeStack, PrefixMatch, PrefixSummary, Result, SeedReport, ServeError,
    ServeOutcome, ServeRequest, TtftMarks, operator_note, original_serve_residency, original_serve_seed, prefill_bytes,
    run_request,
};
use crate::memory_governor::InventoryClass;

// The formulas the inventory classes of `register_memory_classes` carry (reported next to their bytes).
const KV_HOST_FORMULA: &str =
    "QSA layers x serving cells x 1056 B, pinned and device-mapped (the whole serving context, allocated at open)";
const KV_WINDOW_FORMULA: &str = "QSA layers x resident pages x 4244 B (+ page table + resolver state)";
const KV_STAGE_FORMULA: &str = "one INT8 staging pool of the prompt path (identity layout)";
const ARENA_BORROWED_FORMULA: &str =
    "carve of the prefill arena, borrowed from the last slots of the expert cache (not additional)";
const ARENA_FORMULA: &str = "carve of the prefill arena at the chunk capacity";
const SLOTS_FORMULA: &str = "slots x slot bytes (VRAM expert tier)";
const PLE_FORMULA: &str = "PLE history image + scratch";
const TOTAL_FORMULA: &str = "sum of the context's budgeted allocations (not additive with the classes above; \
                             see the ledger for the driver-seen total)";
const STORE_FORMULA: &str =
    "blocks (14,208 B per token) + node states (~127 MiB each) under the governor-granted budget";
const CHECKPOINTS_FORMULA: &str = "checkpoints x ~118 MiB (GDN/PLE images, draft ring, index tails)";

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// `Some` once a physical owner was lost: the stack must be closed and rebuilt.
    pub(crate) fn health(&self) -> Option<Error> {
        self.state.broken
    }

    /// One request. Admission, reset, prompt conditioning and decode in order; see `run_request`.
    pub(crate) fn serve(
        &mut self,
        request: &ServeRequest,
        emit: &mut impl FnMut(&[i32]) -> Result<()>,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, ServeError> {
        self.apply_memory_directive();
        self.state.marks = TtftMarks::start(&self.config.clock);
        let max_context = self.config.max_context;
        let result = run_request(self, request, max_context, emit, cancel);
        self.note_memory();
        result
    }

    /// Follow the memory governor between requests: under pressure the prefix cache evicts (and restores its budget
    /// when the pressure is over), and the conversation checkpoints are dropped. Cheap: a few atomics when nothing
    /// changed.
    pub(in super::super) fn apply_memory_directive(&mut self) {
        let Some(governor) = self.config.memory.governor() else { return };
        let used = self.prefix.as_ref().map_or(0, |p| p.bytes() as u64);
        let directive = governor.directive(used);
        if let Some(prefix) = self.prefix.as_mut() {
            let before = prefix.bytes();
            let freed = prefix.apply_shed(directive.prefix_budget, &governor);
            if freed > 0 {
                operator_note(&format!(
                    "memory pressure ({}): prefix cache evicted {} MiB ({} -> {} MiB), budget {} MiB",
                    directive.level.as_str(),
                    freed >> 20,
                    before >> 20,
                    prefix.bytes() >> 20,
                    prefix.budget_bytes() >> 20
                ));
            }
        }
        if directive.drop_conversation
            && let Some(conversation) = self.conversation.as_mut()
            && conversation.checkpoint_count() > 0
        {
            conversation.invalidate();
            operator_note(&format!("memory pressure ({}): conversation checkpoints dropped", directive.level.as_str()));
        }
    }

    /// Keep the inventory's elastic classes current (the prefix store and the conversation checkpoints).
    pub(in super::super) fn note_memory(&self) {
        let Some(governor) = self.config.memory.governor() else { return };
        if let Some(prefix) = self.prefix.as_ref() {
            crate::memory_governor::set_bytes(&self.config.memory, "prefix.store", prefix.bytes() as u64);
            governor.note_prefix_used(prefix.bytes() as u64);
        }
        if let Some(conversation) = self.conversation.as_ref() {
            crate::memory_governor::set_bytes(
                &self.config.memory,
                "conversation.checkpoints",
                conversation.checkpoint_count() as u64 * crate::memory_governor::CHECKPOINT_BYTES,
            );
        }
    }

    /// Register the stack's allocation classes with the inventory (sizes from the owners' own formulas and counters).
    pub(in super::super) fn register_memory_classes(&self) {
        if self.config.memory.governor().is_none() {
            return;
        }
        self.register_kv_classes();
        self.register_device_classes();
        self.register_tier_classes();
        self.register_elastic_classes();
    }
    /// Register or update one inventory class of the engine's governor (a no-op without one).
    fn account(&self, class: InventoryClass<'_>, bytes: u64) {
        crate::memory_governor::account(&self.config.memory, class, bytes);
    }
    fn register_kv_classes(&self) {
        use leleka_memory::{Space, When};
        if let Some(f) = self.config.kv_footprint(self.binding.serving().geometry, self.binding.dims().qsa_layers()) {
            let host_class = InventoryClass {
                component: "kv",
                class: "host_pinned",
                space: Space::HostPinned,
                when: When::Startup,
                formula: KV_HOST_FORMULA,
            };
            self.account(host_class, f.pinned_host_bytes as u64);
            let window_class = InventoryClass {
                component: "kv",
                class: "vram_window",
                space: Space::Device,
                when: When::Startup,
                formula: KV_WINDOW_FORMULA,
            };
            self.account(window_class, f.vram_bytes as u64);
            let stage_class = InventoryClass {
                component: "kv",
                class: "prompt_stage",
                space: Space::Device,
                when: When::Startup,
                formula: KV_STAGE_FORMULA,
            };
            self.account(stage_class, f.stage_bytes as u64);
        }
    }
    fn register_device_classes(&self) {
        use leleka_memory::{Space, When};
        if let Ok(bytes) = prefill_bytes(self.tier.layout) {
            let (class, formula) = if self.tier.loan.is_some() {
                ("arena_borrowed", ARENA_BORROWED_FORMULA)
            } else {
                ("arena", ARENA_FORMULA)
            };
            let arena_class =
                InventoryClass { component: "prefill", class, space: Space::Device, when: When::Startup, formula };
            self.account(arena_class, if self.tier.loan.is_some() { 0 } else { bytes as u64 });
        }
    }
    fn register_tier_classes(&self) {
        use leleka_memory::{Space, When};
        if let Some(cache) = self.expert_cache.as_ref() {
            let slots_class = InventoryClass {
                component: "expert_cache",
                class: "slots",
                space: Space::Device,
                when: When::Startup,
                formula: SLOTS_FORMULA,
            };
            self.account(slots_class, cache.bytes() as u64);
        }
        let ple_class = InventoryClass {
            component: "ple",
            class: "history_and_scratch",
            space: Space::Device,
            when: When::Startup,
            formula: PLE_FORMULA,
        };
        self.account(ple_class, (self.ple_history.len() + self.ple_scratch.len()) as u64);
        let total_class = InventoryClass {
            component: "context",
            class: "accounted_total",
            space: Space::Device,
            when: When::Lazy,
            formula: TOTAL_FORMULA,
        };
        self.account(total_class, 0);
    }
    fn register_elastic_classes(&self) {
        use leleka_memory::{Space, When};
        if let Some(prefix) = self.prefix.as_ref() {
            let store_class = InventoryClass {
                component: "prefix",
                class: "store",
                space: Space::HostPageable,
                when: When::Elastic,
                formula: STORE_FORMULA,
            };
            self.account(store_class, prefix.bytes() as u64);
        }
        if self.conversation.is_some() {
            let checkpoints_class = InventoryClass {
                component: "conversation",
                class: "checkpoints",
                space: Space::HostPageable,
                when: When::Elastic,
                formula: CHECKPOINTS_FORMULA,
            };
            self.account(checkpoints_class, 0);
        }
    }

    /// Labels of the window policies of `LELEKA_SPEC_ARMS` in the order given (empty when unset), the live one
    /// included.
    #[allow(dead_code)]
    pub(crate) fn spec_arms(&self) -> Vec<String> {
        self.policy.arm_order.clone()
    }
    /// Make `label` the window policy of the following requests (between requests only). Returns false for an unknown
    /// label.
    #[allow(dead_code)]
    pub(crate) fn select_spec_arm(&mut self, label: &str) -> bool {
        if self.policy.arm_label == label {
            return true;
        }
        let Some(at) = self.policy.parked.iter().position(|(l, _, _)| l == label) else { return false };
        let (new_label, new_settings, new_controller) = self.policy.parked.swap_remove(at);
        let old_label = std::mem::replace(&mut self.policy.arm_label, new_label);
        let old_settings = std::mem::replace(&mut self.policy.settings, new_settings);
        let old_controller = std::mem::replace(&mut self.policy.controller, new_controller);
        self.policy.parked.push((old_label, old_settings, old_controller));
        true
    }
    /// The live arm's own request floor, if its label pinned one (`fixed4@0`).
    #[allow(dead_code)]
    pub(crate) fn spec_arm_min_p(&self) -> Option<f32> {
        self.policy.settings.request_min_p
    }
    #[allow(dead_code)]
    pub(crate) fn spec_arm(&self) -> &str {
        &self.policy.arm_label
    }

    /// Wall-clock milliseconds of the last request's prompt phase and decode phase.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn last_timing(&self) -> (f64, f64) {
        self.state.timing
    }

    /// Where the last request's time to first token went: `(resumed, prefilled, assembled, first_round)`, each the
    /// milliseconds since `serve` was entered when that stage ended (`resumed`: the cache lookup, import and any reset;
    /// `prefilled`: the prompt chunks, the lent-slot refill and the seed; `assembled`: the verifier (graphs, canonical
    /// state upload); `first_round`: the first verified round was emitted). NaN for a stage the request did not reach.
    #[allow(dead_code)]
    pub(crate) fn ttft_marks(&self) -> [f64; 4] {
        self.state.marks.as_array()
    }

    /// The VRAM expert tier's counters (`None` when the tier is off).
    pub(crate) fn expert_tier_stats(&self) -> Option<original_serve_residency::ResidencyStats> {
        self.expert_cache.as_ref().map(|cache| {
            let mut stats = self.tier.residency.stats;
            stats.swaps = cache.swaps();
            stats
        })
    }

    /// The tier's configuration, for an experiment that switches the adaptive tier or the seed between requests (the
    /// adaptive counts are allocated at open, so `adapt_every` may be changed freely, a seed needs the tier on).
    #[allow(dead_code)]
    pub(crate) fn expert_tier_mut(&mut self) -> &mut ExpertTierConfig {
        &mut self.config.expert_tier
    }

    /// The last request's seed from the prompt's routing (`None`: seed off, or no prompt rows were read).
    #[allow(dead_code)]
    pub(crate) fn last_seed(&self) -> Option<SeedReport> {
        self.state.seed_report
    }

    /// Cumulative (vram, pcie, cpu) window entries after each verified round of the last request.
    #[allow(dead_code)]
    pub(crate) fn round_marks(&self) -> Vec<[u64; 3]> {
        self.tier.residency.round_marks()
    }

    /// A first-request state for an experiment: the tier back on the starting profile's set, the adaptive counts and
    /// the draft/adaptation controller as in a new process. Returns the swaps the restore needed.
    #[allow(dead_code)]
    pub(crate) fn reset_expert_tier(&mut self) -> Result<usize> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        self.retire_held();
        self.tier.residency.clear_usage();
        self.policy.controller = self.policy.settings.controller()?;
        match self.expert_cache.as_mut() {
            Some(cache) => {
                let mut sources = original_serve_seed::SwapSources {
                    binding: self.binding,
                    moe: &self.moe,
                    cpu: &mut self.pool,
                    known: &mut self.tier.residency.spans,
                };
                original_serve_seed::restore_placement(&mut sources, cache, &self.tier.initial_owners)
            }
            None => Ok(0),
        }
    }

    /// Prompt tokens the last request reused from the conversation cache (generate.cpp `REUSED`).
    pub(crate) fn reused_tokens(&self) -> usize {
        self.state.reused
    }

    /// The position the conversation cache resumed the last request at (equals `reused_tokens` unless
    /// `STRATA_CKPT_REREAD` re-read that prefix from 0).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn resume_point(&self) -> usize {
        self.state.resume_point
    }

    /// Drop every conversation checkpoint and the live state: the next request reads its whole prompt.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn forget_conversation(&mut self) {
        if let Some(conversation) = self.conversation.as_mut() {
            conversation.invalidate();
        }
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.invalidate();
        }
    }

    /// Verification arm: while set, requests read their whole prompt on the grid without using or changing the prefix
    /// cache (the reference a cached request must reproduce).
    #[allow(dead_code)]
    pub(crate) fn prefix_bypass(&mut self, bypass: bool) {
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.set_bypass(bypass);
        }
    }

    /// Drop the cached sessions nobody used for the retention time (60 minutes by default); the idle loop calls this.
    pub(crate) fn prefix_expire_idle(&mut self) -> usize {
        self.prefix.as_mut().map_or(0, |prefix| prefix.expire_idle())
    }

    /// The prefix cache's summary for a front router (`None` when the cache is off).
    #[allow(dead_code)]
    pub(crate) fn prefix_summary(&self, max_heads: usize) -> Option<PrefixSummary> {
        self.prefix.as_ref().map(|prefix| prefix.summary(max_heads))
    }

    /// The `prefix_match` query: how many tokens of the prompt whose block hash chain is `chain` are cached.
    #[allow(dead_code)]
    pub(crate) fn prefix_match(&self, chain: &[u64]) -> Option<PrefixMatch> {
        self.prefix.as_ref().map(|prefix| prefix.prefix_match(chain))
    }
}
