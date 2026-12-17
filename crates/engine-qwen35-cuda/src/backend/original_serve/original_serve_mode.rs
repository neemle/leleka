//! Parsing and printing of the Original-path choices (`OriginalServeMode`, `ExpertSource`, `PrefixTail`), the
//! published prefix-cache pool summary, and the default and run-time validation of `OriginalServeOptions`.

use super::{
    BackendError, ConfigFacts, ExpertSource, OriginalServeChoice, OriginalServeMode, OriginalServeOptions,
    PREFIX_SUMMARY, PrefixTail,
};

impl OriginalServeMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "original" => Some(Self::Original),
            "preview" => Some(Self::Preview),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Original => "original",
            Self::Preview => "preview",
        }
    }
}
impl ExpertSource {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "resident" if cfg!(not(target_os = "windows")) => Some(Self::Resident),
            "mapped" => Some(Self::Mapped),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Mapped => "mapped",
        }
    }
}

/// The last published pool summary of the prefix cache, if the cache is on.
pub(in super::super) fn published_prefix_summary() -> Option<String> {
    PREFIX_SUMMARY.lock().ok().and_then(|cell| cell.clone())
}
impl PrefixTail {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "off" => Some(Self::Off),
            "prompt" => Some(Self::Prompt),
            "reply" => Some(Self::Reply),
            _ => None,
        }
    }
}
impl Default for OriginalServeOptions {
    fn default() -> Self {
        Self {
            mode: OriginalServeMode::Auto,
            prefill_capacity: None,
            mtp_rt_directory: None,
            spec_min_p: 0.0,
            kv_format: None,
            kv_resident: None,
            prompt_cache: 6,
            prompt_cache_every: 16_384,
            prompt_cache_root: 2048,
            turn_token: Some(crate::qwen_forward::original_serve_stack::TURN_TOKEN),
            expert_source: ExpertSource::default(),
            prefix_cache: None,
            prefix_cache_off: None,
            cpu_workers: None,
        }
    }
}
impl OriginalServeOptions {
    /// `validate` for the run-time tuning (`serve_tuning.rs`), which reports a plain message.
    pub fn validate_for_tuning(&self) -> Result<(), String> {
        let workers_ok = self.cpu_workers.is_none_or(|w| (1..=15).contains(&w));
        if !workers_ok {
            return Err("cpu_workers must be 1..=15".into());
        }
        self.validate().map_err(|error| error.message)
    }
    pub(in super::super) fn validate(&self) -> Result<(), BackendError> {
        let capacity_ok =
            self.prefill_capacity.is_none_or(|c| [256, 512, 1024, 2048, 3072, 4096, 6144, 8192].contains(&c));
        let directory_ok = self.mtp_rt_directory.as_ref().is_none_or(|d| !d.as_os_str().is_empty());
        let cache_ok = self.prompt_cache <= 64 && self.turn_token.is_none_or(|t| t < 248_320);
        let prefix_ok = self.prefix_cache.as_ref().is_none_or(|p| p.block_tokens % 256 == 0 && p.block_tokens <= 8192);
        if !capacity_ok
            || !directory_ok
            || !cache_ok
            || !prefix_ok
            || !self.spec_min_p.is_finite()
            || !(0.0..=1.0).contains(&self.spec_min_p)
        {
            return Err(super::super::invalid("invalid Original serve options"));
        }
        Ok(())
    }
    /// The stack's conversation-cache configuration, `None` when `--prompt-cache 0`.
    pub(in super::super) fn conversation(
        &self,
        kv: &crate::settings::KvSettings,
    ) -> Option<crate::qwen_forward::original_serve_stack::ConversationConfig> {
        (self.prompt_cache > 0).then(|| {
            crate::qwen_forward::original_serve_stack::ConversationConfig {
                prompt_cache: self.prompt_cache,
                prompt_cache_every: self.prompt_cache_every,
                prompt_cache_root: self.prompt_cache_root,
                turn_token: self.turn_token,
                ..crate::qwen_forward::original_serve_stack::ConversationConfig::original()
            }
            .with_reread(kv.ckpt_reread)
        })
    }
}

/// Why the configuration cannot feed the Original path, if it cannot.
pub(super) fn ineligible(facts: &ConfigFacts) -> Option<&'static str> {
    if facts.kar_expert {
        return Some(
            "a KAR expert source is configured: the Original executors read the pinned model's own mapped routed \
             experts, not a KAR level decode",
        );
    }
    if facts.experimental {
        return Some("an experimental mode is configured and the Original path does not consume it");
    }
    if facts.kar_staged || (!facts.kar_inherited && !facts.gguf_ple) {
        return Some("the Original path needs the inherited sealed KAR archive (no staged KAR source)");
    }
    if !facts.mtp {
        return Some("the Original path needs the MTP pack");
    }
    if facts.context_tokens == 0 || u64::from(facts.context_tokens) > leleka_context::rope_scaling::TRAINED_CONTEXT {
        return Some("the Original MTP drafter bank is frozen at the trained context");
    }
    None
}

/// Pure path selection. `unsealed` names what the build still lacks (`unsealed_original_serve_assets`).
pub(in super::super) fn choose(
    mode: OriginalServeMode,
    facts: &ConfigFacts,
    unsealed: &[&str],
) -> Result<OriginalServeChoice, BackendError> {
    match mode {
        OriginalServeMode::Preview => Ok(OriginalServeChoice::Preview { reason: "preview selected".to_owned() }),
        OriginalServeMode::Auto => Ok(choose_auto(facts, unsealed)),
        OriginalServeMode::Original => choose_original(facts, unsealed),
    }
}

/// `Auto`: the Original path when eligible and sealed, the preview path (with the reason) otherwise.
fn choose_auto(facts: &ConfigFacts, unsealed: &[&str]) -> OriginalServeChoice {
    if let Some(why) = ineligible(facts) {
        return OriginalServeChoice::Preview { reason: why.to_owned() };
    }
    if !unsealed.is_empty() {
        return OriginalServeChoice::Preview { reason: format!("the build lacks: {}", unsealed.join(", ")) };
    }
    OriginalServeChoice::Original
}

/// `Original`: the Original path or a refusal that names why it cannot start.
fn choose_original(facts: &ConfigFacts, unsealed: &[&str]) -> Result<OriginalServeChoice, BackendError> {
    if let Some(why) = ineligible(facts) {
        return Err(super::super::invalid_dynamic(format!("Original serve cannot start: {why}")));
    }
    if !unsealed.is_empty() {
        return Err(super::super::unsupported_dynamic(format!(
            "Original serve is selected but this build lacks: {}",
            unsealed.join(", ")
        )));
    }
    Ok(OriginalServeChoice::Original)
}

/// Request-size admission shared with the stack: `n + max_new + 8 <= max_context`.
pub(in super::super) fn context_fits(prompt_tokens: usize, max_new: usize, max_context: u32) -> bool {
    prompt_tokens
        .checked_add(max_new)
        .and_then(|n| n.checked_add(8))
        .is_some_and(|needed| needed <= max_context as usize)
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in super::super) fn current_unsealed() -> Vec<&'static str> {
    leleka_cuda_driver::unsealed_original_serve_assets()
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(in super::super) fn current_unsealed() -> Vec<&'static str> {
    vec!["linux x86_64 CUDA platform"]
}
