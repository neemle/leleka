//! What a profile needs from the host: the sealed-archive size, the free RAM floor and its validation.

use super::{ARCHIVE_BYTES, KarSource, MemfdExtents, PREFILL_CAPACITIES, Profile, SPARSE_MEMFD_BYTES_ESTIMATE};

/// The one page-locked host image of the second held model that a warm switch fills VRAM from (STRA-502). The swap
/// keeps exactly one standby image; the active model is not copied out to make room for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandbyImage {
    /// Host RAM the image itself holds, as the second model's own model profile states it.
    pub bytes: u64,
    /// Host RAM the page-lock of that image costs on top of the image. An unpinned standby copies at the pageable
    /// class and misses the switch, so the lock is part of what the gate has to carry.
    pub pin_cost_bytes: u64,
}

/// The models one engine process holds in host RAM at once: the one it serves, and the one standby image of the
/// second. Never two full images of the same model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldModels {
    /// Host RAM the ACTIVE model keeps in host RAM while it serves. This is the active model's host-resident part,
    /// not the raw `min_ram_available_bytes` the profile was written with: that field is a start gate, and the
    /// `ple_only` memfd adjustment `min_ram_available` applies stays with the gate, not with the hold.
    pub primary_bytes: u64,
    /// Host RAM the ONE page-locked standby image of the second held model adds. `None` is NOT SET: the name in
    /// `second_model_profile` is resolved by `Profile::standby_image`, which states no figure at this scale.
    pub second_bytes: Option<u64>,
}

impl StandbyImage {
    /// Host RAM the standby asks the gate for: the image and its page-lock together.
    pub fn held_bytes(&self) -> u64 {
        self.bytes.saturating_add(self.pin_cost_bytes)
    }
}

impl HeldModels {
    /// The host RAM the gate must clear for every model held at once: the active model's resident part plus the one
    /// standby image. The standby is not set at this scale and adds nothing.
    pub fn union_ram(&self) -> u64 {
        self.primary_bytes.saturating_add(self.second_bytes.unwrap_or(0))
    }
}

impl Profile {
    /// Host RAM the sealed memfd holds for the life of the service (0 for a file-backed archive).
    pub fn memfd_bytes(&self) -> u64 {
        match (self.kar_source, self.memfd_extents) {
            (KarSource::File | KarSource::None, _) => 0,
            (KarSource::Memfd, MemfdExtents::Full) => ARCHIVE_BYTES,
            (KarSource::Memfd, MemfdExtents::PleOnly) => SPARSE_MEMFD_BYTES_ESTIMATE,
        }
    }

    /// `min_ram_available_bytes` for this profile. The profile figure is written for the full archive copy; a
    /// `ple_only` memfd needs that much less.
    pub fn min_ram_available(&self) -> u64 {
        let saved = match (self.kar_source, self.memfd_extents) {
            (KarSource::Memfd, MemfdExtents::PleOnly) => ARCHIVE_BYTES - SPARSE_MEMFD_BYTES_ESTIMATE,
            _ => 0,
        };
        self.min_ram_available_bytes.saturating_sub(saved)
    }

    /// The standby image of the model this profile names in `second_model_profile`, as that model's own profile
    /// states it. `None` is NOT SET: the name is a model-profile id and its host RAM comes from that profile, never
    /// from a number written in the host profile. Resolving the name needs the `leleka-model-profile` catalog, which
    /// `leleka-deploy` does not depend on yet, so this scale states no figure.
    pub fn standby_image(&self) -> Option<StandbyImage> {
        None
    }

    /// The cap on page-locked host RAM the engine may register, in GiB, as the engine names it
    /// (`LELEKA_ARENA_PIN_GIB`). `None` is NOT SET: no shipped profile states a cap, and the standby image has to fit
    /// under one before a switch can reach the pinned copy rate.
    pub fn pin_cap_gib(&self) -> Option<u64> {
        None
    }

    /// What this profile holds in host RAM at once: the model it serves, and the one standby image of the second.
    pub fn held_models(&self) -> HeldModels {
        HeldModels {
            primary_bytes: self.min_ram_available_bytes,
            second_bytes: self.standby_image().map(|image| image.held_bytes()),
        }
    }

    /// The free host RAM the gate must clear once the engine is up: the union of the models held at once. Comparing
    /// it with the governor's floors is the gate's own (`preflight::memory`), which is outside this slice's write
    /// set. At this scale the union is the one model, so the figure is the profile's own unchanged.
    pub fn ram_gate_after_load(&self) -> u64 {
        self.held_models().union_ram()
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_sparse_memfd()?;
        self.validate_identity()?;
        self.validate_engine_options()?;
        self.validate_expert_profile()?;
        self.memory.validate()?;
        self.validate_engine_env()?;
        self.validate_engine_env_for_the_card()
    }

    fn validate_sparse_memfd(&self) -> Result<(), String> {
        if self.memfd_extents != MemfdExtents::PleOnly {
            return Ok(());
        }
        if self.kar_source != KarSource::Memfd {
            return Err("memfd_extents=ple_only needs kar_source=memfd \
                        (a file-backed archive has no memfd to make sparse)"
                .into());
        }
        // Freed RAM must not be refilled "on purpose" by an `auto` cache.
        if self.memory.prefix_cache_cap_mib().is_none() && self.memory.prefix_cache_on() {
            return Err("memfd_extents=ple_only needs an explicit memory.prefix_cache_mib (or 0): \
                        `auto` would size the cache from the RAM the sparse memfd frees"
                .into());
        }
        Ok(())
    }

    fn validate_identity(&self) -> Result<(), String> {
        let name_ok = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.');
        if self.name.is_empty() || self.name.len() > 64 || !self.name.bytes().all(name_ok) {
            return Err("profile name must be 1..64 characters of [A-Za-z0-9._-]".into());
        }
        if self.gpu_budget_bytes < (1 << 30) || self.gpu_budget_bytes > (1 << 40) {
            return Err("gpu_budget_bytes must be between 1 GiB and 1 TiB".into());
        }
        if !(1..=262_144).contains(&self.context_tokens) {
            return Err("context_tokens must be 1..=262144 for the Original serve path".into());
        }
        Ok(())
    }

    fn validate_engine_options(&self) -> Result<(), String> {
        if let Some(capacity) = self.prefill_capacity
            && !PREFILL_CAPACITIES.contains(&capacity)
        {
            return Err(format!("prefill_capacity must be one of {PREFILL_CAPACITIES:?}"));
        }
        if let Some(p) = self.spec_min_p
            && !(0.0..=1.0).contains(&p)
        {
            return Err("spec_min_p must be within 0..=1".into());
        }
        if let Some(kv) = &self.kv
            && kv != "int8"
        {
            return Err("kv must be int8 (the engine refuses other formats)".into());
        }
        Ok(())
    }

    fn validate_expert_profile(&self) -> Result<(), String> {
        if let Some(digest) = &self.expert_profile_sha256
            && (digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err("expert_profile_sha256 must be 64 hex digits".into());
        }
        if let Some(path) = &self.expert_profile
            && (path.is_empty() || path.starts_with('/') || path.split('/').any(|part| part == ".." || part.is_empty()))
        {
            return Err("expert_profile must be a relative path inside the assets directory".into());
        }
        Ok(())
    }

    fn validate_engine_env(&self) -> Result<(), String> {
        for (key, value) in &self.engine_env {
            if !engine_env_key_ok(key) {
                return Err(format!(
                    "engine_env key {key} must be an upper-case name starting with one of {ENGINE_ENV_PREFIXES:?}"
                ));
            }
            if value.is_empty() || value.len() > 1024 || value.chars().any(char::is_control) {
                return Err(format!("engine_env value of {key} is empty or not printable"));
            }
        }
        Ok(())
    }

    /// A profile whose card window ends below compute capability 12.0 (`0 < select.sm_max <= 120`; the explicit-name
    /// profiles have no window, 0..0) must not switch on a kernel that exists only as sm_120 PTX and is not gated by
    /// the card in the engine.
    fn validate_engine_env_for_the_card(&self) -> Result<(), String> {
        if self.select.sm_max == 0 || self.select.sm_max > 120 {
            return Ok(());
        }
        match KEYS_WITHOUT_AN_SM86_COMPANION.iter().find(|key| self.engine_env.contains_key(**key)) {
            Some(key) => Err(format!(
                "engine_env key {key} loads sealed sm_120 PTX that has no sm_86 companion, but this profile's \
                 card window (sm {}..{}) is below compute capability 12.0",
                self.select.sm_min, self.select.sm_max
            )),
            None => Ok(()),
        }
    }
}

/// Switches whose sealed PTX has no sm_86 companion and whose engine code does not check the card (the others of the
/// compute-capability-12 kernels are gated in `Sm120Switches::resolve` and never load their module below 12.x): with
/// either one on a card below 12.x the driver refuses the sealed sm_120 image. See
/// `crates/cuda-driver/ptx-sm86/MANIFEST.json` (`mtp_original_check_batch.ptx` has no companion;
/// `sm120_attn_daily.ptx` is "not built by design"); both switches are read straight from the environment by
/// `mtp_original_check_batch_program.rs` and `validate_scalar_prefix.rs`.
const KEYS_WITHOUT_AN_SM86_COMPANION: [&str; 2] = ["LELEKA_DRAFT_CHECK_MERGE", "LELEKA_SM120_ATTN_DAILY_MTP"];

/// LELEKA_CHAIN selects the chain-kernel group, LELEKA_SM120_* the compute-capability-12
/// kernel switches, LELEKA_DRAFT_* the draft-round ones, LELEKA_PLE_* the
/// GGUF PLE row reader (`kar_source: none`), LELEKA_PREFILL_* the prompt-prefill switches (the loan ladder),
/// LELEKA_PREFIX_* the prefix-cache parking and LELEKA_DECODE_* the decode graph reuse,
/// LELEKA_PREFILL_STREAM_MIN the chunk size from which the prompt
/// streams every non-resident expert (row Q5); every other switch is a serve-stack one.
/// The name prefixes a profile `engine_env` key may start with.
const ENGINE_ENV_PREFIXES: [&str; 9] = [
    "LELEKA_ORIGINAL_SERVE_",
    "LELEKA_SM120_",
    "LELEKA_DRAFT_",
    "LELEKA_PLE_",
    "LELEKA_PREFILL_",
    "LELEKA_PREFIX_",
    "LELEKA_DECODE_",
    "LELEKA_CHAIN",
    "LELEKA_PREFILL_STREAM_",
];

/// Exact engine_env keys let through besides the prefixes. Only the two switches of the LOSSY route tail skip: the
/// 5090 profiles turn it on by default (owner decision 2026-11-13), so a profile
/// must be able to carry them. The whole `LELEKA_ROUTE_` prefix stays closed on purpose: any other route switch
/// would reach the engine only through the shell, as before.
const ENGINE_ENV_EXACT_KEYS: [&str; 2] = ["LELEKA_ROUTE_TAIL_SKIP", "LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED"];

fn engine_env_key_ok(key: &str) -> bool {
    let known =
        ENGINE_ENV_EXACT_KEYS.contains(&key) || ENGINE_ENV_PREFIXES.iter().any(|prefix| key.starts_with(prefix));
    known && key.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}
