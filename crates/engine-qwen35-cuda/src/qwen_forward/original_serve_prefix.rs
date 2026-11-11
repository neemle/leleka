//! The cross-session prefix cache bound to the Original serve stack (`docs/prefix-cache.md`).
//!
//! Where the conversation cache (`original_serve_conversation`) keeps a chain of checkpoints of the ONE conversation
//! whose K/V the positional buffer holds, this keeps content-addressed checkpoints of every prefix the stack has
//! read, in host RAM, and puts any of them back whichever session asks:
//!
//! * the prompt is read on a fixed token grid (`PromptOptions::grid`): every batched chunk ends on a multiple of
//!   `block_tokens`. The state after such a chunk is a pure function of the tokens before it, so a checkpoint taken
//!   by one request is exactly the state any other request would reach by reading the same tokens, and a request
//!   resumed from it reads exactly the chunks a full read reads from there;
//! * after a chunk the policy may admit a checkpoint at that grid point (`PrefixStore::consider`): the recurrent
//!   state (a `ParkedSession` plus the draft ring's snapshot) and the K/V cells and index rows of the blocks the
//!   store does not hold yet (`ParkedBlock`);
//! * a request resumes from the deepest checkpoint that is a prefix of its prompt: the state is installed and only
//!   the cells the positional buffer does not already hold are written back (`QwenSession::import_parked`).
//!
//! `live` is the part of the positional buffer known to hold the current prompt's cells (written by the prefill, or
//! put back by an import). It is truncated before a chunk or an import overwrites cells and extended after, so a
//! cancelled or failed request never claims cells it did not finish writing.
use super::super::contract::Error;
use crate::prefix_cache::{
    ByteSize, Consider, PolicyParams, PrefixMatch, PrefixStore, PrefixSummary, Reject, Stats, StoreConfig, budget,
    fingerprint,
};
use leleka_obs::time::{AnyClock, Clock, Stopwatch};

/// What the operator asked for (`--prefix-cache-mib`, `--prefix-cache-block`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefixBudget {
    Off,
    /// A share of the host memory available when the stack opens (`budget::AutoBudget`).
    Auto,
    Bytes(u64),
}

/// Checkpoints between two grid points (`--prefix-cache-tail`): the position where the NEXT turn of an agent resumes.
///
/// An agent resends its whole history, and the next prompt is the previous prompt, the model's reply (token for token)
/// and
/// about a hundred new tokens. A grid node alone makes the next turn re-read the part of the last block, the whole
/// reply and
/// the new tokens; a checkpoint at the exact end of the previous request makes it read only the new tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailMode {
    /// Grid nodes only: every checkpoint is a pure function of its tokens and a hit equals a full read on the grid.
    Off,
    /// A checkpoint at the end of the PROMPT's prefill (position `n - 1`): the cut is an extra chunk boundary, the
    /// state is a
    /// prefill state. The next turn re-reads the reply and the new tokens.
    Prompt,
    /// Also a checkpoint at the end of the DECODE (the prompt and the committed reply): the state is the one the model
    /// generated from (the Original's live continuation), the cut and the arithmetic differ from a full read at
    /// rounding level.
    /// The next turn re-reads only the new tokens.
    Reply,
}

#[derive(Clone, Debug)]
pub(crate) struct PrefixConfig {
    pub(crate) budget: PrefixBudget,
    /// Checkpoints at request ends (default off).
    pub(crate) tail: TailMode,
    /// Tokens per block and per chunk-grid step; 0 = the prefill capacity (a grid step is then one full chunk, so the
    /// prefill runs
    /// at the speed of the chunk size the operator chose).
    pub(crate) block_tokens: usize,
    pub(crate) max_nodes: usize,
    /// Host memory that must stay available after an insertion.
    pub(crate) memory_floor: u64,
    pub(crate) policy: PolicyParams,
    /// The laptop profile of `auto` (smaller floor and ceiling).
    pub(crate) laptop: bool,
    /// `LELEKA_PREFIX_PARK_ASYNC`: the checkpoint at the end of the decode (`TailMode::Reply`) is not taken inside the
    /// request but when the stack runs `after_response`, right after the response was published and before the next
    /// request (default off).
    pub(crate) defer_decode_tail: bool,
}

/// What the binding needs from the stack's owners.
pub(super) trait PrefixDevice {
    type State: ByteSize;
    type Block: ByteSize;
    /// Prompt tokens the session holds.
    fn position(&self) -> Result<u64, Error>;
    /// Expected sizes of a parked state and of a block of `block_tokens` cells.
    fn estimate(&self, block_tokens: usize) -> (usize, usize);
    /// Park the point the session stands at (a published prompt-chunk boundary).
    fn park_state(&mut self) -> Result<Self::State, Error>;
    /// Park the cells `first .. first + tokens`.
    fn park_block(&mut self, first: usize, tokens: usize) -> Result<Self::Block, Error>;
    /// Park the cells `first .. first + tokens` where `tokens` need not be a multiple of the 4-cell page (a
    /// request-end checkpoint's
    /// partial block: whole pages, the cells past the end are never read).
    fn park_tail(&mut self, first: usize, tokens: usize) -> Result<Self::Block, Error>;
    /// Install `state` and write `blocks` (`(block index, payload)`, each `block_tokens` cells from
    /// `index * block_tokens`); the cells below the state's position that no block names already hold the prefix.
    fn import(&mut self, state: &Self::State, blocks: &[(usize, &Self::Block)]) -> Result<(), Error>;
    /// After `import`: re-anchor the draft ring at the state's snapshot and resynchronise the drafter.
    fn restore_draft(&mut self, state: &Self::State, resume: usize) -> Result<(), Error>;
    /// Host memory available now (`None` = unknown: insertion fails closed).
    fn available_memory(&self) -> Option<u64> {
        crate::conversation::memory::available_memory()
    }
}

/// Where a request starts reading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Start {
    pub(super) resume: usize,
    /// The positional buffer did not hold the request's prefix (another session ran in between, or nothing is live).
    pub(super) switched: bool,
    /// The checkpoint is a branch point: histories fork below it (a prefix shared by several sessions, or a rewrite).
    pub(super) branch: bool,
    /// Tokens whose cells were written back from host memory.
    pub(super) copied_tokens: usize,
    pub(super) import_ms: f64,
    /// Microseconds the lookup of the deepest checkpoint took (hash chain + token comparison over the whole prompt).
    pub(super) match_us: f64,
}

/// What `after_chunk` did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ChunkOutcome {
    /// Not a grid point, past the cacheable part, or the cache is off.
    Nothing,
    Exists,
    Rejected(Reject),
    /// The host is short of memory: nothing was built.
    LowMemory,
    /// The end-of-decode checkpoint is left for `after_response` (`PrefixConfig::defer_decode_tail`).
    Deferred,
    Admitted {
        tokens: usize,
        new_blocks: usize,
        bytes: usize,
        park_ms: f64,
    },
}

/// The end-of-decode checkpoint a request left for after its response: the tokens the session holds and the prompt-end
/// checkpoint that stays (`Req::limit`, which `finish` forgets).
struct PendingTail {
    consumed: Vec<i32>,
    keep: Option<usize>,
}

struct Req {
    /// Last prompt position a checkpoint may cover (the last prompt token starts the first verify window).
    limit: usize,
    /// The deepest grid point of this request: the likeliest resume point of the session's next request.
    last_grid: usize,
}

/// The policy, the store and the live-prefix bookkeeping, over the stack's payload types.
pub(super) struct PrefixServe<S: ByteSize, B: ByteSize> {
    cfg: PrefixConfig,
    block_tokens: usize,
    namespace: u64,
    store: PrefixStore<S, B>,
    live: Vec<i32>,
    req: Option<Req>,
    /// The end-of-decode checkpoint the last request deferred; dropped by the next `begin` and by `invalidate`.
    pending_tail: Option<PendingTail>,
    /// Sizes measured on the last real payloads (the estimates for the next admission).
    seen_state_bytes: Option<usize>,
    seen_block_bytes: Option<usize>,
    park_ms_request: f64,
    consider_ms_request: f64,
    admitted_request: u64,
    /// Verification: the next requests neither look up nor add checkpoints (a full read on the same grid).
    bypass: bool,
    last_match_us: f64,
    /// (milliseconds of the K/V + state import, milliseconds of the draft re-anchoring) of the last hit.
    last_import_split: (f64, f64),
    /// The budget the operator/governor granted at open: shedding lowers the store's budget below it and restores it.
    configured_budget: usize,
    /// The memory governor asked to shed and the budget is currently below `configured_budget`.
    shed: bool,
    /// Why the last checkpoint attempt was not taken, with the numbers (read once by the stack for its log line).
    note: Option<String>,
    /// The retention clock of the store (milliseconds since the cache was built) and the timers of the request phases.
    clock: Stopwatch<AnyClock>,
}

#[cfg(test)]
#[path = "original_serve_prefix/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "original_serve_prefix/clock_tests.rs"]
mod clock_tests;

#[path = "original_serve_prefix/prefix_config.rs"]
mod prefix_config;
#[allow(unused_imports)]
use prefix_config::admission_reading;
#[allow(unused_imports)]
use prefix_config::lcp;
#[path = "original_serve_prefix/prefix_serve.rs"]
mod prefix_serve;
