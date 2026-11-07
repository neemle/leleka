//! The Original verified-window serve path as a backend: explicit mode selection and the owner loop.
//!
//! Selection is pure. `Auto` takes the Original path only when every compiled asset and every verifier
//! window producer it needs is present in this build and the operator configuration can feed it; anything
//! else resolves to the preview path (the Rust-native decoder chain) with the reason logged. `Original`
//! never falls back: it fails closed naming exactly what is missing. `Preview` never starts the Original.
//!
//! The owner loop (Linux x86_64) mirrors the preview loop's command handling and emission rules, but the
//! work of a request is `OriginalServeStack::serve`: the Original's batched prompt read and the
//! `OriginalSpecController` serve loop over the native Verifier with MTP drafting.
use super::BackendError;
use std::path::PathBuf;

/// Which path serves.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OriginalServeMode {
    /// The Original path when it can start, otherwise the preview path.
    Auto,
    /// The Original path or a precise refusal.
    Original,
    /// The Rust-native preview decoder chain.
    Preview,
}

/// Where the routed experts come from for the Original path. The window CPU tier and the prompt arena read the
/// bank of the selected binding, so exactly one form must be admitted before the stack opens.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExpertSource {
    /// A RAM copy of the routed experts of shard 0 (about 50 GB, page-locked): the server form, as the serve
    /// smoke does.
    #[cfg_attr(not(target_os = "windows"), default)]
    Resident,
    /// Read-only shared mappings of shard 0, nothing copied: the low-RAM (laptop) form, `docs/laptop-profile.md`.
    /// The only form on Windows (the 50 GB resident copy is not offered there).
    #[cfg_attr(target_os = "windows", default)]
    Mapped,
}

/// The prefix cache's pool summary (JSON), published by the owner thread after every request and read by whichever
/// thread answers a status query. One backend per process, so one cell.
static PREFIX_SUMMARY: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// `--prefix-cache-tail`: checkpoints at the end of a request, where the agent's next turn resumes
/// (`docs/prefix-cache.md`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PrefixTail {
    /// Grid checkpoints only: a hit equals a full read on the chunk grid (the default).
    #[default]
    Off,
    /// Also one at the end of the prompt's prefill (an extra chunk boundary, a prefill state).
    Prompt,
    /// Also one at the end of the decode (the model's own decode state, like the Original's live continuation;
    /// EXPERIMENTAL).
    Reply,
}

/// `--prefix-cache-mib` / `--prefix-cache-block`: the cross-session prefix cache (`docs/prefix-cache.md`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PrefixCacheOptions {
    /// Checkpoints at the end of a request (`--prefix-cache-tail`).
    pub tail: PrefixTail,
    /// Host-RAM budget in bytes: `None` = auto from the memory available when the stack opens, `Some(0)` = off.
    pub budget_bytes: Option<u64>,
    /// Tokens per block and per chunk-grid step (a multiple of 256, at most the prefill capacity); 0 = the prefill
    /// capacity.
    pub block_tokens: usize,
    /// Seconds an unused cached session is kept (`None` = the policy default, 60 minutes; 0 = no time limit).
    pub retention_s: Option<u64>,
}

/// Operator choices of the Original path. Nothing here enters an RPC.
#[derive(Clone, Debug)]
pub struct OriginalServeOptions {
    pub mode: OriginalServeMode,
    /// Prompt chunk capacity of the batched prefill (an admitted Original capacity, at most 8192);
    /// `None` takes the stack default.
    pub prefill_capacity: Option<usize>,
    /// `--mtp DIR`: the Original-literal MTP directory; `None` takes the digest-pinned pack of the binding.
    pub mtp_rt_directory: Option<PathBuf>,
    /// `--spec-min-p`: the draft-probability floor of a window (0 keeps the full window).
    pub spec_min_p: f32,
    /// `--kv`: QSA K/V storage; `None` takes INT8, the only format with sealed owners.
    pub kv_format: Option<crate::memory_plan::KvFormat>,
    /// `--kv-resident N`: cells per QSA layer kept in VRAM (0 = the whole context); `None` takes 32768.
    pub kv_resident: Option<usize>,
    /// `--prompt-cache N`: conversation checkpoints kept between requests (default 6, as in the Original);
    /// 0 reads every request from the empty prompt.
    pub prompt_cache: usize,
    /// `--prompt-cache-every N`: also a checkpoint every N freshly read prompt tokens (0 = turn boundaries only).
    pub prompt_cache_every: usize,
    /// `--prompt-cache-root N`: checkpoint the first turn boundary of a prompt read from 0 when at least N in.
    pub prompt_cache_root: usize,
    /// `--turn-token ID`: the token that opens a chat turn (`<|im_start|>`); `None` = no turn checkpoints.
    pub turn_token: Option<u32>,
    /// `--expert-source resident|mapped`: how the routed-expert bank is admitted before the stack opens.
    pub expert_source: ExpertSource,
    /// `--prefix-cache-mib`: the cross-session prefix cache. `None` leaves the conversation cache above in charge;
    /// `Some` replaces it (the prompt is then read on a token grid, `docs/prefix-cache.md`).
    pub prefix_cache: Option<PrefixCacheOptions>,
    /// CPU expert workers (1..=64); `None` takes `LELEKA_ORIGINAL_SERVE_CPU_WORKERS` or the stack default.
    pub cpu_workers: Option<i32>,
}

/// The resolved path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OriginalServeChoice {
    Original,
    Preview { reason: String },
}

/// The facts of the operator configuration that decide eligibility.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ConfigFacts {
    pub(super) kar_inherited: bool,
    pub(super) kar_staged: bool,
    pub(super) mtp: bool,
    pub(super) kar_expert: bool,
    /// EXPERIMENTAL (`LELEKA_ORIGINAL_SERVE_GGUF_PLE=1`, profile `rtx5090-32g-gguf-ple`): the Original path may run
    /// without any KAR archive, the PLE rows coming from the GGUF shard (`qwen4exp-native-mtp-v1`). Off by default; a
    /// KAR load without an archive is still refused at Load.
    pub(super) gguf_ple: bool,
    /// Any experimental mode (`NativeBackendConfig::experimental`) is enabled.
    pub(super) experimental: bool,
    pub(super) context_tokens: u32,
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) use runner::{Run, run};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "backend_original_serve/runner.rs"]
pub(super) mod runner;

#[cfg(test)]
#[path = "backend_original_serve/tests.rs"]
mod tests;

#[path = "backend_original_serve/impl_originalservemode.rs"]
mod impl_originalservemode;
#[allow(unused_imports)]
pub(super) use impl_originalservemode::choose;
#[allow(unused_imports)]
pub(super) use impl_originalservemode::context_fits;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
pub(super) use impl_originalservemode::current_unsealed;
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
#[allow(unused_imports)]
pub(super) use impl_originalservemode::current_unsealed;
#[allow(unused_imports)]
use impl_originalservemode::ineligible;
#[allow(unused_imports)]
pub(super) use impl_originalservemode::published_prefix_summary;
