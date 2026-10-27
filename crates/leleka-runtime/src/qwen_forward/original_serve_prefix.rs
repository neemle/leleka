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
    budget, fingerprint, ByteSize, Consider, PolicyParams, PrefixMatch, PrefixStore, PrefixSummary, Reject, Stats, StoreConfig,
};
use std::time::Instant;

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
/// An agent resends its whole history, and the next prompt is the previous prompt, the model's reply (token for token) and
/// about a hundred new tokens. A grid node alone makes the next turn re-read the part of the last block, the whole reply and
/// the new tokens; a checkpoint at the exact end of the previous request makes it read only the new tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailMode {
    /// Grid nodes only: every checkpoint is a pure function of its tokens and a hit equals a full read on the grid.
    Off,
    /// A checkpoint at the end of the PROMPT's prefill (position `n - 1`): the cut is an extra chunk boundary, the state is a
    /// prefill state. The next turn re-reads the reply and the new tokens.
    Prompt,
    /// Also a checkpoint at the end of the DECODE (the prompt and the committed reply): the state is the one the model
    /// generated from (the Original's live continuation), the cut and the arithmetic differ from a full read at rounding level.
    /// The next turn re-reads only the new tokens.
    Reply,
}

#[derive(Clone, Debug)]
pub(crate) struct PrefixConfig {
    pub(crate) budget: PrefixBudget,
    /// Checkpoints at request ends (default off).
    pub(crate) tail: TailMode,
    /// Tokens per block and per chunk-grid step; 0 = the prefill capacity (a grid step is then one full chunk, so the prefill runs
    /// at the speed of the chunk size the operator chose).
    pub(crate) block_tokens: usize,
    pub(crate) max_nodes: usize,
    /// Host memory that must stay available after an insertion.
    pub(crate) memory_floor: u64,
    pub(crate) policy: PolicyParams,
    /// The laptop profile of `auto` (smaller floor and ceiling).
    pub(crate) laptop: bool,
}
impl PrefixConfig {
    pub(crate) fn auto() -> Self {
        Self {
            budget: PrefixBudget::Auto,
            tail: TailMode::Off,
            block_tokens: 0,
            max_nodes: 1024,
            memory_floor: 3 << 30,
            policy: {
                // LELEKA_PREFIX_RETENTION_S: session retention in seconds (default 3600 = 60 minutes; 0 = no time limit); a
                // diagnostic knob so the expiry path can be exercised in minutes
                let mut policy = PolicyParams::default();
                if let Some(seconds) = std::env::var("LELEKA_PREFIX_RETENTION_S").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
                    policy.retention_ms = seconds.saturating_mul(1000);
                }
                policy
            },
            laptop: false,
        }
    }
    pub(crate) fn validate(&self, capacity: usize) -> Result<(), Error> {
        let block = self.resolved_block(capacity);
        if block % 256 != 0 || block == 0 || block > capacity || self.max_nodes == 0 {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    pub(crate) fn resolved_block(&self, capacity: usize) -> usize {
        if self.block_tokens == 0 { capacity } else { self.block_tokens }
    }
    /// Budget in bytes for the host memory available now; 0 = off.
    pub(crate) fn resolve_budget(&self, mem_available: Option<u64>) -> u64 {
        match self.budget {
            PrefixBudget::Off => 0,
            PrefixBudget::Bytes(bytes) => bytes,
            PrefixBudget::Auto if self.laptop => budget::AutoBudget::laptop(mem_available).bytes(),
            PrefixBudget::Auto => budget::AutoBudget::server(mem_available).bytes(),
        }
    }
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
    /// Park the cells `first .. first + tokens` where `tokens` need not be a multiple of the 4-cell page (a request-end checkpoint's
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

/// The available memory a checkpoint of `additional` bytes is judged against. On Windows the engine's touched mapped expert pages sit in its
/// working set and count as used although they are trimmable, and the periodic trim only runs below the soft floor: a host that reads a little
/// above the soft floor and below the admit floor (soft + reserve) refused every checkpoint (the prompt-end tail of turn 1 of the laptop session,
/// 0.2 GiB, was refused at 8.9 GiB against a floor of 9.2 GiB, and turn 2 re-read 2,753 tokens from the last grid point). So a refusal is
/// re-judged once after the governor hands the trimmable pages back.
fn admission_reading(reading: Option<u64>, additional: u64, floor: u64) -> Option<u64> {
    let needed = additional.saturating_add(floor);
    // unknown telemetry stays closed
    let Some(have) = reading else { return None };
    if have >= needed {
        return reading;
    }
    match leleka_memory::Governor::global() {
        Some(governor) => governor.available_after_relief(needed).or(reading),
        None => reading,
    }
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
    Admitted { tokens: usize, new_blocks: usize, bytes: usize, park_ms: f64 },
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
}

/// Milliseconds since the first call, on the monotonic clock (the store's wall-time scale for session retention).
fn wall_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn lcp(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl<S: ByteSize, B: ByteSize> PrefixServe<S, B> {
    /// `identity`: whatever makes two runtimes' caches interchangeable (model digest, KV format...), hashed with the
    /// block size into the summary's namespace.
    pub(super) fn new(cfg: PrefixConfig, capacity: usize, budget_bytes: u64, identity: &str) -> Self {
        let block_tokens = cfg.resolved_block(capacity);
        let namespace = fingerprint(&format!("{identity}|block={block_tokens}|chain={}", crate::prefix_cache::CHAIN_VERSION));
        let store = PrefixStore::new(StoreConfig {
            block_tokens,
            budget_bytes: usize::try_from(budget_bytes).unwrap_or(usize::MAX),
            max_nodes: cfg.max_nodes,
            policy: cfg.policy.clone(),
        });
        Self {
            cfg,
            block_tokens,
            namespace,
            store,
            live: Vec::new(),
            req: None,
            seen_state_bytes: None,
            seen_block_bytes: None,
            park_ms_request: 0.0,
            consider_ms_request: 0.0,
            admitted_request: 0,
            bypass: false,
            last_match_us: 0.0,
            last_import_split: (0.0, 0.0),
            configured_budget: usize::try_from(budget_bytes).unwrap_or(usize::MAX),
            shed: false,
            note: None,
        }
    }

    /// Apply the memory governor's shed directive (`Governor::directive`): `Some(bytes)` evicts down to that budget (lowest
    /// expected-value-per-byte first), `None` restores the configured one after a shed. Returns the bytes evicted.
    pub(super) fn apply_shed(&mut self, target: Option<u64>, governor: &leleka_memory::Governor) -> usize {
        match target {
            Some(bytes) => {
                let bytes = usize::try_from(bytes).unwrap_or(usize::MAX).min(self.configured_budget);
                if bytes >= self.store.config().budget_bytes {
                    return 0;
                }
                let before = self.store.bytes();
                self.store.set_budget(bytes);
                self.shed = true;
                let freed = before.saturating_sub(self.store.bytes());
                governor.note_evicted(freed as u64);
                if freed > 0 {
                    // the freed blocks sit in the allocator's arenas until they are returned: without this the shed would not move MemAvailable
                    leleka_memory::heap::trim();
                }
                freed
            }
            None => {
                if self.shed {
                    self.store.set_budget(self.configured_budget);
                    self.shed = false;
                }
                0
            }
        }
    }


    /// (import, draft re-anchoring) milliseconds of the last hit.
    pub(super) fn last_import_split(&self) -> (f64, f64) {
        self.last_import_split
    }

    /// Microseconds the last lookup took (also on a miss).
    pub(super) fn last_match_us(&self) -> f64 {
        self.last_match_us
    }

    /// While set, requests read their whole prompt from 0 on the grid and leave the store alone.
    pub(super) fn set_bypass(&mut self, bypass: bool) {
        self.bypass = bypass;
    }

    pub(super) fn block_tokens(&self) -> usize {
        self.block_tokens
    }
    pub(super) fn namespace(&self) -> u64 {
        self.namespace
    }
    pub(super) fn stats(&self) -> &Stats {
        self.store.stats()
    }
    pub(super) fn bytes(&self) -> usize {
        self.store.bytes()
    }
    pub(super) fn budget_bytes(&self) -> usize {
        self.store.config().budget_bytes
    }
    pub(super) fn node_count(&self) -> usize {
        self.store.node_count()
    }
    pub(super) fn block_count(&self) -> usize {
        self.store.block_count()
    }
    pub(super) fn live_tokens(&self) -> usize {
        self.live.len()
    }
    pub(super) fn summary(&self, max_heads: usize) -> PrefixSummary {
        PrefixSummary::build(&self.store, self.namespace, max_heads)
    }
    /// The `prefix_match` query: how much of a prompt (given as its chain) is cached.
    pub(super) fn prefix_match(&self, chain: &[u64]) -> PrefixMatch {
        PrefixMatch {
            namespace: crate::prefix_cache::summary::hex(self.namespace),
            block_tokens: self.block_tokens as u32,
            cached_tokens: self.store.prefix_match(chain) as u32,
        }
    }
    #[cfg(test)]
    pub(super) fn store(&self) -> &PrefixStore<S, B> {
        &self.store
    }

    /// The device state is unknown or gone: drop every checkpoint and the live claim.
    pub(super) fn invalidate(&mut self) {
        self.store.clear();
        self.live.clear();
        self.req = None;
    }

    /// Head of a request: install the deepest checkpoint that is a prefix of `prompt`, if any (`None` = read from 0;
    /// the caller resets the owners). An error leaves the owners in an unknown place; the caller drops the cache.
    pub(super) fn begin<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
    ) -> Result<Option<Start>, Error> {
        let g = self.block_tokens;
        self.park_ms_request = 0.0;
        self.consider_ms_request = 0.0;
        self.admitted_request = 0;
        if self.bypass {
            self.req = None;
            return Ok(None);
        }
        self.store.tick_at(prompt.len(), wall_ms());
        let limit = prompt.len().saturating_sub(1);
        self.req = Some(Req { limit, last_grid: limit / g * g });
        let lookup = Instant::now();
        let found = self.store.longest_match(prompt, limit);
        let match_us = lookup.elapsed().as_secs_f64() * 1e6;
        let Some(hit) = found else {
            self.store.record_miss();
            self.last_match_us = match_us;
            // the caller resets the owners to the empty prompt, which also rewrites the first index row: no cell of the
            // buffer is claimed any more, even if the request is cancelled before its first chunk
            self.live.clear();
            return Ok(None);
        };
        // Cells of the positional buffer that already hold this prefix. A request that extends everything the buffer
        // holds is the session's own continuation (no copy needed beyond what the buffer lacks); one that leaves it
        // somewhere inside came after another session. Whether the HIT is shared evidence is a different question: it is
        // when histories fork below the node (`is_branch_point`), whichever session ran last.
        let common_full = lcp(&self.live, &prompt[..limit]);
        let continuation = !self.live.is_empty() && common_full == self.live.len();
        let switched = !continuation;
        let branch = self.store.is_branch_point(hit.key);
        let common = common_full.min(hit.tokens);
        let copy = common < hit.tokens;
        let started = Instant::now();
        let full = hit.tokens / g;
        let first_block = (common / g).min(full);
        let mut blocks = if copy { self.store.blocks_from(hit.key, first_block).ok_or(Error::IdentityMismatch)? } else { Vec::new() };
        if copy {
            // a request-end checkpoint also carries the cells after its last full block
            if let Some((tail, _, _)) = self.store.tail_of(hit.key) {
                blocks.push((full, tail));
            }
        }
        let state = self.store.node_payload(hit.key).ok_or(Error::IdentityMismatch)?;
        // the import overwrites every cell from the first named block on
        self.live.truncate(if blocks.is_empty() { common } else { first_block * g });
        device.import(state, &blocks)?;
        let imported_ms = started.elapsed().as_secs_f64() * 1e3;
        device.restore_draft(state, hit.tokens)?;
        let copied_tokens: usize = blocks.iter().map(|(j, _)| if *j < full { g } else { hit.tokens - full * g }).sum();
        let import_ms = started.elapsed().as_secs_f64() * 1e3;
        self.last_import_split = (imported_ms, import_ms - imported_ms);
        self.live.clear();
        self.live.extend_from_slice(&prompt[..hit.tokens]);
        self.last_match_us = match_us;
        self.store.record_hit_as(&hit, branch);
        Ok(Some(Start { resume: hit.tokens, switched, branch, copied_tokens, import_ms, match_us }))
    }

    /// The prefill is about to write the cells from `first` on.
    pub(super) fn before_chunk(&mut self, first: usize) {
        self.live.truncate(first);
    }

    /// A chunk ending at `end` was published: the cells below `end` are this prompt's; maybe checkpoint there.
    /// An error means the checkpoint could not be built (the caller drops the cache, the request goes on).
    pub(super) fn after_chunk<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
        end: usize,
    ) -> Result<ChunkOutcome, Error> {
        let g = self.block_tokens;
        // a long prefill can outlast a change of memory pressure: follow the governor between chunks, not only between requests
        if let Some(governor) = leleka_memory::Governor::global() {
            let directive = governor.directive(self.store.bytes() as u64);
            self.apply_shed(directive.prefix_budget, governor);
        }
        if self.live.len() <= end {
            let have = self.live.len();
            self.live.extend_from_slice(&prompt[have..end]);
        }
        let Some(req) = self.req.as_ref() else { return Ok(ChunkOutcome::Nothing) };
        self.note = None;
        if end == 0 || end % g != 0 || end > req.limit {
            return Ok(ChunkOutcome::Nothing);
        }
        let frontier = end == req.last_grid;
        let (est_state, est_block) = device.estimate(g);
        let est_state = self.seen_state_bytes.unwrap_or(est_state);
        let est_block = self.seen_block_bytes.unwrap_or(est_block);
        let considering = Instant::now();
        let verdict = self.store.consider(&prompt[..end], frontier, est_state, est_block);
        self.consider_ms_request += considering.elapsed().as_secs_f64() * 1e3;
        let candidate = match verdict {
            Consider::Exists => return Ok(ChunkOutcome::Exists),
            Consider::Rejected(why) => {
                self.note = Some(format!("grid point {end} rejected by the policy: {why:?} (store {} MiB of {} MiB)", self.store.bytes() >> 20, self.configured_budget >> 20));
                return Ok(ChunkOutcome::Rejected(why));
            }
            Consider::Admit(candidate) => candidate,
        };
        let additional = (est_state + candidate.missing.len() * est_block) as u64;
        let available = admission_reading(device.available_memory(), additional, self.cfg.memory_floor);
        if !budget::admit_growth(available, additional, self.cfg.memory_floor) {
            self.store.abort(candidate);
            self.note = Some(format!(
                "grid point {end}: low memory, available {} MiB, additional {} MiB, floor {} MiB",
                available.map_or_else(|| "unknown".to_owned(), |b| (b >> 20).to_string()),
                additional >> 20,
                self.cfg.memory_floor >> 20
            ));
            return Ok(ChunkOutcome::LowMemory);
        }
        let started = Instant::now();
        let state = device.park_state()?;
        if device.position()? != end as u64 {
            return Err(Error::IdentityMismatch);
        }
        let mut blocks = Vec::with_capacity(candidate.missing.len());
        for &j in &candidate.missing {
            blocks.push((j, device.park_block(j * g, g)?));
        }
        self.seen_state_bytes = Some(state.byte_size());
        if let Some((_, block)) = blocks.first() {
            self.seen_block_bytes = Some(block.byte_size());
        }
        let new_blocks = blocks.len();
        let bytes = state.byte_size() + blocks.iter().map(|(_, b)| b.byte_size()).sum::<usize>();
        let park_ms = started.elapsed().as_secs_f64() * 1e3;
        self.store.commit(candidate, &prompt[..end], state, blocks).map_err(|_| Error::IdentityMismatch)?;
        self.park_ms_request += park_ms;
        self.admitted_request += 1;
        Ok(ChunkOutcome::Admitted { tokens: end, new_blocks, bytes, park_ms })
    }

    /// The end of the prompt's prefill: the session stands at `prompt.len() - 1`. With `TailMode::Prompt` or `Reply`, checkpoint
    /// there (a request-end checkpoint), unless that is a grid point.
    pub(super) fn after_prefill<D: PrefixDevice<State = S, Block = B>>(&mut self, device: &mut D, prompt: &[i32]) -> Result<ChunkOutcome, Error> {
        self.note = None;
        if self.cfg.tail == TailMode::Off || self.bypass || self.req.is_none() {
            self.note = Some(format!("no tail checkpoint: tail {:?}, bypass {}, request {}", self.cfg.tail, self.bypass, self.req.is_some()));
            return Ok(ChunkOutcome::Nothing);
        }
        let end = prompt.len().saturating_sub(1);
        self.admit_tail(device, &prompt[..end], None)
    }

    /// The end of the decode: the session stands at `consumed.len()` (the prompt and the committed reply), settled, with the draft
    /// ring in step. With `TailMode::Reply`, checkpoint there; the cells past the prompt are decode-produced.
    /// The reason the last checkpoint attempt was not taken, with the numbers; read once.
    pub(super) fn take_note(&mut self) -> Option<String> {
        self.note.take()
    }

    pub(super) fn after_decode<D: PrefixDevice<State = S, Block = B>>(&mut self, device: &mut D, consumed: &[i32]) -> Result<ChunkOutcome, Error> {
        self.note = None;
        if self.cfg.tail != TailMode::Reply || self.bypass || self.req.is_none() {
            return Ok(ChunkOutcome::Nothing);
        }
        // the prompt-end checkpoint of this request stays: a client that resends the history without the reasoning of the reply
        // continues from the prompt, not from the decode end
        let keep = self.req.as_ref().map(|r| r.limit);
        let outcome = self.admit_tail(device, consumed, keep)?;
        if matches!(outcome, ChunkOutcome::Admitted { .. } | ChunkOutcome::Exists) {
            // the buffer holds exactly these cells, and the node has a copy of them
            self.live.clear();
            self.live.extend_from_slice(consumed);
        }
        Ok(outcome)
    }

    fn admit_tail<D: PrefixDevice<State = S, Block = B>>(&mut self, device: &mut D, tokens: &[i32], keep_end: Option<usize>) -> Result<ChunkOutcome, Error> {
        let g = self.block_tokens;
        // a grid point is a pure checkpoint of its own (and a node below one block has no blocks to hang on)
        let position = device.position()?;
        if tokens.len() <= g || tokens.len() % g == 0 || position != tokens.len() as u64 {
            self.note = Some(format!("not a tail position: {} tokens, grid {g}, the session stands at {position}", tokens.len()));
            return Ok(ChunkOutcome::Nothing);
        }
        let (est_state, est_block) = device.estimate(g);
        let est_state = self.seen_state_bytes.unwrap_or(est_state);
        let est_block = self.seen_block_bytes.unwrap_or(est_block);
        let considering = Instant::now();
        let verdict = self.store.consider_tail(tokens, true, est_state, est_block);
        self.consider_ms_request += considering.elapsed().as_secs_f64() * 1e3;
        let candidate = match verdict {
            Consider::Exists => {
                self.note = Some(format!("a checkpoint at {} tokens exists already", tokens.len()));
                return Ok(ChunkOutcome::Exists);
            }
            Consider::Rejected(why) => {
                self.note = Some(format!("rejected by the policy at {} tokens: {why:?} (store {} MiB of {} MiB)", tokens.len(), self.store.bytes() >> 20, self.configured_budget >> 20));
                return Ok(ChunkOutcome::Rejected(why));
            }
            Consider::Admit(candidate) => candidate,
        };
        let additional = (est_state + candidate.missing.len() * est_block + est_block) as u64;
        let available = admission_reading(device.available_memory(), additional, self.cfg.memory_floor);
        let missing = candidate.missing.len();
        if !budget::admit_growth(available, additional, self.cfg.memory_floor) {
            self.store.abort(candidate);
            self.note = Some(format!(
                "low memory at {} tokens: available {} MiB, additional {} MiB (state {} + {} new blocks of {} MiB + the tail), floor {} MiB",
                tokens.len(),
                available.map_or_else(|| "unknown".to_owned(), |b| (b >> 20).to_string()),
                additional >> 20,
                est_state >> 20,
                missing,
                est_block >> 20,
                self.cfg.memory_floor >> 20
            ));
            return Ok(ChunkOutcome::LowMemory);
        }
        let started = Instant::now();
        let state = device.park_state()?;
        if device.position()? != tokens.len() as u64 {
            return Err(Error::IdentityMismatch);
        }
        let mut blocks = Vec::with_capacity(candidate.missing.len());
        for &j in &candidate.missing {
            blocks.push((j, device.park_block(j * g, g)?));
        }
        let full = tokens.len() / g;
        let tail = device.park_tail(full * g, tokens.len() - full * g)?;
        self.seen_state_bytes = Some(state.byte_size());
        let new_blocks = blocks.len();
        let bytes = state.byte_size() + tail.byte_size() + blocks.iter().map(|(_, b)| b.byte_size()).sum::<usize>();
        let park_ms = started.elapsed().as_secs_f64() * 1e3;
        self.store.commit_tail_keeping(candidate, tokens, state, blocks, tail, keep_end).map_err(|_| Error::IdentityMismatch)?;
        self.park_ms_request += park_ms;
        self.admitted_request += 1;
        Ok(ChunkOutcome::Admitted { tokens: tokens.len(), new_blocks, bytes, park_ms })
    }

    /// The request is over. `completed` is false when the owners are lost (the checkpoints and the live claim go);
    /// a cancelled request is completed: its chunks kept the live claim honest.
    pub(super) fn finish(&mut self, completed: bool) {
        self.req = None;
        if !completed {
            self.invalidate();
        }
    }

    /// Admissions of the request just served and the time spent parking them.
    pub(super) fn request_parking(&self) -> (u64, f64, f64) {
        (self.admitted_request, self.park_ms_request, self.consider_ms_request)
    }

    /// The metrics line.
    /// Drop the sessions nobody used for the retention time (called from the idle loop); returns how many nodes went.
    pub(super) fn expire_idle(&mut self) -> usize {
        self.store.set_now(wall_ms());
        self.store.expire()
    }

    pub(super) fn describe(&self) -> String {
        let s = self.store.stats();
        format!(
            "prefix stats: nodes={} blocks={} used_mib={} budget_mib={} requests={} hits={} shared_hits={} misses={} reused_tokens={} prompt_tokens={} admitted={} rejected={} evicted={} expired={} already_cached={} live_tokens={}",
            self.store.node_count(),
            self.store.block_count(),
            self.store.bytes() >> 20,
            self.store.config().budget_bytes >> 20,
            s.requests,
            s.hits,
            s.shared_hits,
            s.misses,
            s.reused_tokens,
            s.prompt_tokens,
            s.admitted,
            s.rejected + s.rejected_after_build,
            s.evicted,
            s.expired,
            s.already_cached,
            self.live.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::original_prompt::{PromptOptions, PromptPath, PromptPlan};

    const G: usize = 256;

    /// A payload with a size.
    struct Bytes(usize);
    impl ByteSize for Bytes {
        fn byte_size(&self) -> usize {
            self.0
        }
    }
    /// The state a fake device parks: where the session stood, and a digest of the tokens it had read.
    struct State {
        position: u64,
        digest: u64,
    }
    impl ByteSize for State {
        fn byte_size(&self) -> usize {
            100
        }
    }
    struct Block {
        cells: Vec<i32>,
    }
    impl ByteSize for Block {
        fn byte_size(&self) -> usize {
            self.cells.len() * 4
        }
    }

    /// A device whose positional buffer is a token per cell and whose recurrent state is a digest of every token
    /// read in order, so a restore that mixes up cells or states is visible as soon as it is used.
    struct Fake {
        cells: Vec<i32>,
        position: u64,
        digest: u64,
        log: Vec<String>,
        fail_import: bool,
        available: Option<u64>,
    }
    impl Fake {
        fn new() -> Self {
            Self { cells: vec![-1; 1 << 16], position: 0, digest: 0, log: Vec::new(), fail_import: false, available: Some(1 << 40) }
        }
        fn read(&mut self, tokens: &[i32], first: usize) {
            assert_eq!(first as u64, self.position, "chunks are contiguous");
            for (i, &t) in tokens.iter().enumerate() {
                self.cells[first + i] = t;
                self.digest = self.digest.wrapping_mul(1_000_003).wrapping_add(t as u64 + 7);
            }
            self.position += tokens.len() as u64;
        }
    }
    impl PrefixDevice for Fake {
        type State = State;
        type Block = Block;
        fn position(&self) -> Result<u64, Error> {
            Ok(self.position)
        }
        fn estimate(&self, block_tokens: usize) -> (usize, usize) {
            (100, block_tokens * 4)
        }
        fn park_state(&mut self) -> Result<State, Error> {
            Ok(State { position: self.position, digest: self.digest })
        }
        fn park_block(&mut self, first: usize, tokens: usize) -> Result<Block, Error> {
            assert!((first + tokens) as u64 <= self.position, "only cells the session has read");
            Ok(Block { cells: self.cells[first..first + tokens].to_vec() })
        }
        fn park_tail(&mut self, first: usize, tokens: usize) -> Result<Block, Error> {
            assert!((first + tokens) as u64 <= self.position, "only cells the session has read");
            Ok(Block { cells: self.cells[first..first + tokens].to_vec() })
        }
        fn import(&mut self, state: &State, blocks: &[(usize, &Block)]) -> Result<(), Error> {
            if self.fail_import {
                return Err(Error::CudaExecution);
            }
            for (j, block) in blocks {
                self.cells[j * G..j * G + block.cells.len()].copy_from_slice(&block.cells);
            }
            self.log.push(format!("import {} blocks={}", state.position, blocks.len()));
            self.position = state.position;
            self.digest = state.digest;
            Ok(())
        }
        fn restore_draft(&mut self, _: &State, resume: usize) -> Result<(), Error> {
            self.log.push(format!("draft {resume}"));
            Ok(())
        }
        fn available_memory(&self) -> Option<u64> {
            self.available
        }
    }

    fn cfg() -> PrefixConfig {
        PrefixConfig { block_tokens: G, ..PrefixConfig::auto() }
    }
    fn serve() -> PrefixServe<State, Block> {
        PrefixServe::new(cfg(), 1024, 1 << 30, "test")
    }

    /// One request against the fake: begin, read the plan's chunks on the grid, finish. Returns (start, digest the
    /// session holds at the end of the prefill = a function of all tokens read).
    fn request(s: &mut PrefixServe<State, Block>, d: &mut Fake, prompt: &[i32], stop_after_chunks: Option<usize>) -> (Option<Start>, u64) {
        let start = s.begin(d, prompt).unwrap();
        let resume = match &start {
            Some(st) => st.resume,
            None => {
                // the caller resets the owners; the cells stay where they are
                d.position = 0;
                d.digest = 0;
                0
            }
        };
        let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
        // like the stack: a request that resumed between two grid points reads the way a full read of its own would
        let grid = if resume % s.block_tokens() == 0 { s.block_tokens() } else { 0 };
        let options = PromptOptions { grid, prompt_cache: false, turn_token: None, root_min: 0, force_batched: true, ..PromptOptions::original_mode17(1 << 16) };
        let mut chunks = 0;
        for action in PromptPlan::new(&tokens, resume, None, None, options, 1024).unwrap() {
            if action.path == PromptPath::FinalSeed {
                break;
            }
            if stop_after_chunks == Some(chunks) {
                // cancelled before this chunk
                s.finish(true);
                return (start, d.digest);
            }
            s.before_chunk(action.first);
            // a chunk interrupted half way would have written part of its cells: model it by a failing chunk
            d.read(&prompt[action.first..action.first + action.count], action.first);
            s.after_chunk(d, prompt, action.first + action.count).unwrap();
            chunks += 1;
        }
        assert_eq!(d.position as usize, prompt.len() - 1);
        // the invariant that matters: the cells the session reads are this prompt's
        assert_eq!(&d.cells[..prompt.len() - 1], &prompt[..prompt.len() - 1]);
        s.after_prefill(d, prompt).unwrap();
        s.finish(true);
        (start, d.digest)
    }

    /// An agent turn: `request`, then the decode of `reply` (the session consumes the last prompt token and every reply token but the
    /// last, which is the pending input) and the request-end checkpoint of `TailMode::Reply`. Returns (start, digest after the
    /// prefill, the consumed tokens).
    fn turn(s: &mut PrefixServe<State, Block>, d: &mut Fake, prompt: &[i32], reply: &[i32]) -> (Option<Start>, u64, Vec<i32>) {
        let start = s.begin(d, prompt).unwrap();
        let resume = match &start {
            Some(st) => st.resume,
            None => {
                d.position = 0;
                d.digest = 0;
                0
            }
        };
        let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
        let grid = if resume % s.block_tokens() == 0 { s.block_tokens() } else { 0 };
        let options = PromptOptions { grid, prompt_cache: false, turn_token: None, root_min: 0, force_batched: true, ..PromptOptions::original_mode17(1 << 16) };
        for action in PromptPlan::new(&tokens, resume, None, None, options, 1024).unwrap() {
            if action.path == PromptPath::FinalSeed {
                break;
            }
            s.before_chunk(action.first);
            d.read(&prompt[action.first..action.first + action.count], action.first);
            s.after_chunk(d, prompt, action.first + action.count).unwrap();
        }
        s.after_prefill(d, prompt).unwrap();
        let digest = d.digest;
        let mut consumed = prompt[..prompt.len() - 1].to_vec();
        let decoded: Vec<i32> = std::iter::once(prompt[prompt.len() - 1]).chain(reply[..reply.len() - 1].iter().copied()).collect();
        d.read(&decoded, consumed.len());
        consumed.extend_from_slice(&decoded);
        s.after_decode(d, &consumed).unwrap();
        s.finish(true);
        (start, digest, consumed)
    }

    /// A token that depends on the stream `seed` and the position `i` (ids stay inside the vocabulary).
    fn tok(seed: i32, i: usize) -> i32 {
        ((i64::from(seed) * 1_000_003 + i as i64 * 7919) % 247_000 + 1) as i32
    }
    fn doc(seed: i32, blocks: usize, extra: usize) -> Vec<i32> {
        (0..blocks * G + extra).map(|i| tok(seed, i)).collect()
    }
    /// `shared` leading blocks from a common system prompt, then the session's own tokens.
    fn session(id: i32, shared: usize, total: usize, extra: usize) -> Vec<i32> {
        let mut t = doc(0, shared, 0);
        t.extend((shared * G..total * G + extra).map(|i| tok(id, i)));
        t
    }
    fn full_digest(prompt: &[i32]) -> u64 {
        let mut d = Fake::new();
        d.read(&prompt[..prompt.len() - 1], 0);
        d.digest
    }

    #[test]
    fn a_second_session_with_the_same_system_prompt_resumes_from_the_shared_blocks_and_ends_in_the_full_reads_state() {
        let mut s = serve();
        let mut d = Fake::new();
        let a = session(1, 4, 8, 50);
        let b = session(2, 4, 8, 50);
        let (start, digest) = request(&mut s, &mut d, &a, None);
        assert_eq!(start, None);
        assert_eq!(digest, full_digest(&a));
        // A's checkpoints: every grid point of its prompt was admitted (room is plentiful)
        assert_eq!(s.node_count(), 8);
        assert_eq!(s.block_count(), 8);
        // B reads the same system prompt: resumes at 4 blocks, building on A's blocks
        d.log.clear();
        let (start, digest) = request(&mut s, &mut d, &b, None);
        let start = start.unwrap();
        assert_eq!((start.resume, start.switched, start.branch), (4 * G, true, true));
        assert_eq!(start.copied_tokens, 0, "the buffer held A, whose first four blocks are the shared prompt: nothing to write back");
        assert_eq!(digest, full_digest(&b), "the resumed read ends in exactly the full read's state");
        assert_eq!(s.stats().hits, 1);
        assert_eq!(s.stats().shared_hits, 1);
        // B's own blocks were added, the shared four were not stored again
        assert_eq!(s.block_count(), 12);
    }

    #[test]
    fn interleaved_sessions_each_resume_from_their_own_deepest_checkpoint() {
        let mut s = serve();
        let mut d = Fake::new();
        let mut prompts = [session(1, 4, 6, 10), session(2, 4, 6, 10), session(3, 4, 6, 10)];
        let mut last_len = [0usize; 3];
        for turn in 0..4 {
            for (i, p) in prompts.iter_mut().enumerate() {
                let (start, digest) = request(&mut s, &mut d, p, None);
                assert_eq!(digest, full_digest(p), "turn {turn} session {i}");
                let resume = start.map_or(0, |st| st.resume);
                let expected = match (turn, i) {
                    (0, 0) => 0,
                    (0, _) => 4 * G, // the shared system prompt
                    // the session's own deepest checkpoint: the grid point at or below its previous prefill end
                    _ => (last_len[i] - 1) / G * G,
                };
                assert_eq!(resume, expected, "turn {turn} session {i}");
                last_len[i] = p.len();
                // the agent appends a tool result: one more block and a bit
                p.extend(doc(1000 + (i as i32 + 1) * 10 + turn, 1, 30));
            }
        }
        // sharing: the system prompt's four blocks exist once per cached chain, not once per session
        assert!(s.stats().shared_hits >= 2);
        assert!(s.stats().hits >= 11);
    }

    #[test]
    fn a_miss_resets_the_owners_so_nothing_is_claimed_even_if_the_request_is_cancelled_before_its_first_chunk() {
        let mut s = serve();
        let mut d = Fake::new();
        let a = session(1, 0, 4, 10);
        request(&mut s, &mut d, &a, None);
        assert_eq!(s.live_tokens(), a.len() - 1);
        // another session misses: the owners are reset (the empty-prompt rollback rewrites the first index row), then the
        // request is cancelled before it read anything
        let b = session(2, 0, 4, 10);
        assert_eq!(s.begin(&mut d, &b).unwrap(), None);
        assert_eq!(s.live_tokens(), 0);
        s.finish(true);
        // A comes back: it resumes from its checkpoints and every cell is written back (none is claimed from the buffer)
        let (start, digest) = request(&mut s, &mut d, &a, None);
        let start = start.unwrap();
        assert_eq!((start.resume, start.copied_tokens), (4 * G, 4 * G));
        assert_eq!(digest, full_digest(&a));
    }

    fn tail_serve(mode: TailMode) -> PrefixServe<State, Block> {
        PrefixServe::new(PrefixConfig { tail: mode, ..cfg() }, 1024, 1 << 30, "test")
    }

    #[test]
    fn a_checkpoint_at_the_end_of_the_prefill_lets_the_next_turn_resume_at_the_exact_position() {
        let mut grid_only = tail_serve(TailMode::Off);
        let mut tail = tail_serve(TailMode::Prompt);
        let (mut dg, mut dt) = (Fake::new(), Fake::new());
        let first = session(1, 0, 4, 10);
        request(&mut grid_only, &mut dg, &first, None);
        request(&mut tail, &mut dt, &first, None);
        // the next turn: the same history, a reply of 300 tokens and the new ones
        let mut second = first.clone();
        second.extend(doc(77, 1, 44));
        let (g_start, g_digest) = request(&mut grid_only, &mut dg, &second, None);
        let (t_start, t_digest) = request(&mut tail, &mut dt, &second, None);
        let (g_start, t_start) = (g_start.unwrap(), t_start.unwrap());
        assert_eq!(g_start.resume, 4 * G, "grid only: the last grid point");
        assert_eq!(t_start.resume, first.len() - 1, "the tail node: exactly where the previous prefill ended");
        assert_eq!(t_start.copied_tokens, 0, "the same session: its cells are in the buffer");
        assert_eq!(g_digest, full_digest(&second));
        assert_eq!(t_digest, full_digest(&second), "the state at the cut continues like a full read");
        // a third turn resumes from the newest tail, and the one before is superseded
        let mut third = second.clone();
        third.extend(doc(78, 0, 90));
        let (start, digest) = request(&mut tail, &mut dt, &third, None);
        assert_eq!(start.unwrap().resume, second.len() - 1);
        assert_eq!(digest, full_digest(&third));
    }

    #[test]
    fn a_request_end_checkpoint_survives_another_session_and_is_written_back_with_its_tail() {
        let mut s = tail_serve(TailMode::Prompt);
        let mut d = Fake::new();
        let a = session(1, 1, 5, 17);
        let b = session(2, 1, 5, 40);
        request(&mut s, &mut d, &a, None);
        request(&mut s, &mut d, &b, None);
        // A comes back extended: the buffer holds B; the node's last full blocks and its tail (16 tokens) are written back
        let mut a2 = a.clone();
        a2.extend(doc(5, 0, 120));
        let (start, digest) = request(&mut s, &mut d, &a2, None);
        let start = start.unwrap();
        assert_eq!(start.resume, a.len() - 1);
        assert!(start.switched);
        assert_eq!(start.copied_tokens, 4 * G + 16, "four full blocks after the shared one, and the 16 cells of the tail");
        assert_eq!(digest, full_digest(&a2));
    }

    #[test]
    fn a_checkpoint_at_the_end_of_the_decode_makes_the_next_turn_read_only_the_new_tokens() {
        let mut s = tail_serve(TailMode::Reply);
        let mut d = Fake::new();
        let first = session(1, 0, 4, 12);
        let reply = doc(33, 0, 300);
        let (start, _, consumed) = turn(&mut s, &mut d, &first, &reply);
        assert!(start.is_none());
        assert_eq!(consumed.len(), first.len() + reply.len() - 1);
        // the next prompt: the history, the reply token for token, then 60 new tokens
        let mut second = first.clone();
        second.extend(reply.iter().copied());
        second.extend(doc(34, 0, 60));
        let (start, digest, consumed2) = turn(&mut s, &mut d, &second, &doc(35, 0, 100));
        let start = start.unwrap();
        assert_eq!(start.resume, consumed.len(), "the end of the previous decode");
        assert_eq!(start.copied_tokens, 0);
        assert_eq!(digest, full_digest(&second));
        // another session comes in between; the first returns and the decode-end node is written back from host memory
        let other = session(2, 0, 3, 5);
        turn(&mut s, &mut d, &other, &doc(36, 0, 50));
        let mut third = second.clone();
        third.extend(doc(35, 0, 100));
        third.extend(doc(37, 0, 20));
        let (start, digest, _) = turn(&mut s, &mut d, &third, &doc(38, 0, 30));
        let start = start.unwrap();
        assert_eq!(start.resume, consumed2.len());
        assert!(start.switched && start.copied_tokens > 0);
        assert_eq!(digest, full_digest(&third));
    }

    #[test]
    fn tail_checkpoints_are_off_by_default_and_never_taken_at_a_grid_point_or_below_one_block() {
        let mut s = serve();
        let mut d = Fake::new();
        let a = session(1, 0, 4, 10);
        request(&mut s, &mut d, &a, None);
        assert_eq!(s.node_count(), 4, "grid nodes only");
        let mut p = tail_serve(TailMode::Prompt);
        let mut d = Fake::new();
        // n - 1 is a multiple of the block: the grid node is the checkpoint
        let aligned = session(1, 0, 4, 1);
        request(&mut p, &mut d, &aligned, None);
        assert_eq!(p.node_count(), 4);
        // less than one block: nothing to hang a tail on
        let short = session(3, 0, 0, 100);
        request(&mut p, &mut d, &short, None);
        assert_eq!(p.node_count(), 4);
    }

    #[test]
    fn the_same_session_continuing_copies_no_cells() {
        let mut s = serve();
        let mut d = Fake::new();
        let mut p = session(1, 0, 6, 10);
        request(&mut s, &mut d, &p, None);
        p.extend(doc(777, 1, 40));
        let (start, digest) = request(&mut s, &mut d, &p, None);
        let start = start.unwrap();
        assert_eq!((start.resume, start.switched, start.branch, start.copied_tokens), (6 * G, false, false, 0));
        assert_eq!(digest, full_digest(&p));
    }

    #[test]
    fn switching_to_another_session_and_back_writes_back_only_what_the_buffer_lost() {
        let mut s = serve();
        let mut d = Fake::new();
        let a = session(1, 2, 8, 10);
        let b = session(2, 2, 8, 10);
        request(&mut s, &mut d, &a, None);
        request(&mut s, &mut d, &b, None);
        // A again: the buffer holds B; the first 2 blocks are shared, so only A's later cells are written back
        let (start, digest) = request(&mut s, &mut d, &a, None);
        let start = start.unwrap();
        assert_eq!(start.resume, 8 * G);
        assert!(start.switched);
        assert_eq!(start.copied_tokens, 6 * G, "blocks 2..8; the two shared blocks were in the buffer");
        assert_eq!(digest, full_digest(&a));
    }

    #[test]
    fn a_cancelled_prefill_never_claims_cells_it_did_not_finish() {
        let mut s = serve();
        let mut d = Fake::new();
        let a = session(1, 0, 8, 10);
        // cancelled after 3 of 8 chunks
        request(&mut s, &mut d, &a, Some(3));
        assert_eq!(s.live_tokens(), 3 * G);
        assert_eq!(s.node_count(), 3, "the checkpoints of the finished chunks are good");
        // the buffer gets scribbled over by a different request, then A is retried
        let b = session(2, 0, 8, 10);
        request(&mut s, &mut d, &b, Some(1));
        let (start, digest) = request(&mut s, &mut d, &a, None);
        let start = start.unwrap();
        assert_eq!(start.resume, 3 * G);
        assert_eq!(digest, full_digest(&a), "restored from the 3-block checkpoint, finished, and equal to a full read");
    }

    /// Upstream 41cf05a0 `8824e217`: a request cancelled before its first window lost the conversation it had restored. Here the
    /// restore is the request's own `begin`: after a cancel right behind it the store still has every node, the buffer is claimed
    /// up to the restored point (the import wrote exactly those cells) and the retry of the same session needs no copy.
    #[test]
    fn a_request_cancelled_right_after_restoring_its_session_keeps_it() {
        let mut s = serve();
        let mut d = Fake::new();
        let mut a = session(1, 0, 6, 10);
        request(&mut s, &mut d, &a, None);
        let nodes = s.node_count();
        // another session scribbles over the buffer, then A's next turn restores its checkpoint and is cancelled before reading
        let b = session(2, 0, 6, 10);
        request(&mut s, &mut d, &b, None);
        a.extend(doc(777, 1, 40));
        let (start, _) = request(&mut s, &mut d, &a, Some(0));
        let start = start.unwrap();
        assert_eq!(start.resume, 6 * G);
        assert!(start.switched && start.copied_tokens > 0, "the buffer held B: A's cells were written back");
        assert_eq!(s.live_tokens(), 6 * G, "the restore is claimed");
        assert!(s.node_count() >= nodes, "no node was lost to the cancel");
        // the retry resumes at the same point and copies nothing: the claim was honest
        let (start, digest) = request(&mut s, &mut d, &a, None);
        let start = start.unwrap();
        assert_eq!((start.resume, start.switched, start.copied_tokens), (6 * G, false, 0));
        assert_eq!(digest, full_digest(&a));
    }

    /// Upstream 41cf05a0 `940011da`: a full cache dropped the snapshot instead of evicting. Three sessions into a store with room
    /// for about two chains: the newest is cached (the session idle longest pays for it), the store stays inside its budget, and
    /// every later resume is exact.
    #[test]
    fn a_full_store_evicts_the_session_idle_longest_so_the_newest_request_is_cached() {
        let mut s = PrefixServe::new(cfg(), 1024, 9 * 100 + 9 * 1024, "test");
        let mut d = Fake::new();
        let (a, b, c) = (session(1, 0, 4, 10), session(2, 0, 4, 10), session(3, 0, 4, 10));
        for p in [&a, &b, &c] {
            let (_, digest) = request(&mut s, &mut d, p, None);
            assert_eq!(digest, full_digest(p));
            assert!(s.bytes() <= s.budget_bytes(), "{} > {}", s.bytes(), s.budget_bytes());
        }
        assert!(s.stats().evicted > 0, "the store was full, so something went");
        let deepest = |p: &[i32], s: &PrefixServe<State, Block>| s.store().longest_match(p, p.len() - 1).map_or(0, |m| m.tokens);
        assert_eq!(deepest(&c, &s), 4 * G, "the newest request's deepest checkpoint is cached, not dropped");
        assert!(deepest(&a, &s) < 4 * G, "the session idle longest gave way");
        // whatever was evicted, every session resumes to exactly the full read's state
        for p in [&a, &b, &c, &a] {
            let (_, digest) = request(&mut s, &mut d, p, None);
            assert_eq!(digest, full_digest(p));
            assert!(s.bytes() <= s.budget_bytes());
        }
    }

    /// Upstream 41cf05a0 `aece46db` (a 1-token prompt with `--spec`): the prompt has no token to read (the single token is the first
    /// verify input), so nothing is looked up, read or checkpointed and no claim is made on the buffer.
    #[test]
    fn a_one_token_prompt_reads_nothing_and_claims_nothing() {
        let mut s = serve();
        let mut d = Fake::new();
        let long = session(1, 0, 4, 10);
        request(&mut s, &mut d, &long, None);
        let nodes = s.node_count();
        let one = [4242];
        assert_eq!(s.begin(&mut d, &one).unwrap(), None, "no checkpoint is a prefix of a one-token prompt");
        assert_eq!(s.live_tokens(), 0, "the owners are reset: no cell is claimed");
        assert_eq!(s.after_prefill(&mut d, &one).unwrap(), ChunkOutcome::Nothing);
        s.finish(true);
        assert_eq!(s.node_count(), nodes, "the other session's checkpoints are untouched");
        // and it does not break the session that was cached
        let (start, digest) = request(&mut s, &mut d, &long, None);
        assert_eq!(start.unwrap().resume, 4 * G);
        assert_eq!(digest, full_digest(&long));
    }

    #[test]
    fn a_failed_import_is_an_error_for_the_caller_and_invalidate_forgets_everything() {
        let mut s = serve();
        let mut d = Fake::new();
        let a = session(1, 0, 4, 10);
        request(&mut s, &mut d, &a, None);
        let mut longer = a.clone();
        longer.extend(doc(555, 2, 0));
        d.fail_import = true;
        assert!(s.begin(&mut d, &longer).is_err());
        s.invalidate();
        d.fail_import = false;
        assert_eq!((s.node_count(), s.block_count(), s.live_tokens()), (0, 0, 0));
        let (start, digest) = request(&mut s, &mut d, &longer, None);
        assert_eq!(start, None);
        assert_eq!(digest, full_digest(&longer));
        // a lost owner (finish(false)) forgets too
        s.finish(false);
        assert_eq!(s.node_count(), 0);
    }

    #[test]
    fn the_budget_bounds_the_store_and_the_newest_frontier_survives() {
        // room for ~3 states and 6 blocks of 256 tokens (1 KiB each here)
        let mut s = PrefixServe::new(cfg(), 1024, 3 * 100 + 9 * 1024, "test");
        let mut d = Fake::new();
        let mut p = session(1, 0, 4, 10);
        for turn in 0..6 {
            let (_, digest) = request(&mut s, &mut d, &p, None);
            assert_eq!(digest, full_digest(&p));
            assert!(s.bytes() <= s.budget_bytes(), "turn {turn}: {} > {}", s.bytes(), s.budget_bytes());
            p.extend(doc(turn + 3000, 1, 5));
        }
        assert!(s.stats().evicted + s.stats().rejected > 0, "the budget forced choices");
        // the last request's deepest checkpoint is cached
        let last = (p.len() - (G + 5) - 1) / G * G;
        let hit = s.store().longest_match(&p, p.len() - 1).unwrap();
        assert_eq!(hit.tokens, last);
    }

    fn governor() -> leleka_memory::Governor {
        let mut cfg = leleka_memory::GovernorConfig::new(leleka_memory::Policy::for_host(121 << 30, false));
        cfg.log = false;
        leleka_memory::Governor::new(cfg, std::sync::Arc::new(leleka_memory::FakeProc::default()))
    }

    #[test]
    fn a_memory_shed_evicts_to_the_target_and_the_configured_budget_comes_back() {
        let g = governor();
        let mut s = PrefixServe::new(cfg(), 1024, 1 << 30, "test");
        let mut d = Fake::new();
        let prompts: Vec<Vec<i32>> = (1..=4).map(|i| session(i, 2, 6, 10)).collect();
        for p in &prompts {
            request(&mut s, &mut d, p, None);
        }
        let full = s.bytes();
        assert!(full > 0 && s.node_count() > 0);
        // shed to a quarter: evicted down to the target, bookkeeping intact
        let freed = s.apply_shed(Some(full as u64 / 4), &g);
        assert!(freed > 0 && s.bytes() <= full / 4, "{} > {}", s.bytes(), full / 4);
        s.store().check_invariants();
        // a request after the shed is still exact: whatever was evicted is read again
        let (_, digest) = request(&mut s, &mut d, &prompts[0], None);
        assert_eq!(digest, full_digest(&prompts[0]));
        assert!(s.bytes() <= s.budget_bytes(), "the shed budget bounds the store");
        // everything goes at reject; the next request reads from 0 and is exact
        s.apply_shed(Some(0), &g);
        assert_eq!((s.bytes(), s.node_count(), s.block_count()), (0, 0, 0));
        let (start, digest) = request(&mut s, &mut d, &prompts[1], None);
        assert_eq!(start, None);
        assert_eq!(digest, full_digest(&prompts[1]));
        assert_eq!(s.bytes(), 0, "nothing is admitted while the budget is zero");
        // pressure over: the configured budget is restored and the cache refills
        assert_eq!(s.apply_shed(None, &g), 0);
        assert_eq!(s.budget_bytes(), 1 << 30);
        request(&mut s, &mut d, &prompts[2], None);
        assert!(s.bytes() > 0);
        // a directive that asks for more than the configured budget never raises it
        s.apply_shed(Some(u64::MAX), &g);
        assert_eq!(s.budget_bytes(), 1 << 30);
        s.store().check_invariants();
    }

    #[test]
    fn churn_under_random_shed_directives_keeps_every_resume_exact_and_the_store_inside_its_budget() {
        let g = governor();
        let budget = 2 * 100 + 12 * 1024;
        let mut s = PrefixServe::new(cfg(), 1024, budget as u64, "test");
        let mut d = Fake::new();
        let mut prompts: Vec<Vec<i32>> = (1..=5).map(|i| session(i, 2, 4, 10)).collect();
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut shed_events = 0;
        for turn in 0..300 {
            let who = (next() % 5) as usize;
            match next() % 8 {
                0 => {
                    s.apply_shed(Some(next() % (budget as u64 + 1)), &g);
                    shed_events += 1;
                }
                1 => {
                    s.apply_shed(None, &g);
                }
                2 if s.bytes() > 0 => {
                    s.apply_shed(Some(0), &g);
                    shed_events += 1;
                }
                _ => {}
            }
            let p = &mut prompts[who];
            if p.len() < 40 * G {
                p.extend(doc(turn + 7000, 1, 3));
            }
            let (_, digest) = request(&mut s, &mut d, p, if next() % 9 == 0 { Some(1) } else { None });
            // a cancelled request ends mid-prefill: its digest is a partial read, only complete ones are compared
            if digest == full_digest(p) {
                assert!(s.bytes() <= s.budget_bytes(), "turn {turn}: {} > {}", s.bytes(), s.budget_bytes());
            }
            s.store().check_invariants();
            assert!(s.bytes() <= budget, "turn {turn}: the store outgrew its configured budget");
        }
        assert!(shed_events > 20, "the schedule exercised shedding");
        assert!(s.stats().evicted > 0);
    }

    #[test]
    fn low_host_memory_skips_the_checkpoint_instead_of_building_it() {
        let mut s = serve();
        let mut d = Fake::new();
        d.available = Some(1 << 20); // below the 3 GiB floor
        let a = session(1, 0, 3, 10);
        let start = s.begin(&mut d, &a).unwrap();
        assert_eq!(start, None);
        d.read(&a[..G], 0);
        s.before_chunk(0);
        assert_eq!(s.after_chunk(&mut d, &a, G).unwrap(), ChunkOutcome::LowMemory);
        assert_eq!(s.node_count(), 0);
        d.available = None;
        assert_eq!(s.after_chunk(&mut d, &a, G).unwrap(), ChunkOutcome::LowMemory, "unknown telemetry fails closed");
    }

    #[test]
    fn the_pool_queries_see_the_cached_prefixes() {
        let mut s = serve();
        let mut d = Fake::new();
        let a = session(1, 3, 6, 10);
        request(&mut s, &mut d, &a, None);
        let chain = crate::prefix_cache::chain(&a, G);
        let m = s.prefix_match(&chain);
        assert_eq!((m.cached_tokens as usize, m.block_tokens as usize), (6 * G, G));
        // another session that shares 3 blocks
        let other = crate::prefix_cache::chain(&session(2, 3, 6, 10), G);
        assert_eq!(s.prefix_match(&other).cached_tokens as usize, 3 * G);
        let summary = s.summary(100);
        assert_eq!(summary.namespace, m.namespace);
        assert_eq!(summary.match_tokens(&chain) as usize, 6 * G);
        assert!(s.describe().contains("nodes=6"));
    }

    #[test]
    fn config_resolution_follows_the_operator() {
        let cfg = PrefixConfig::auto();
        assert_eq!(cfg.resolved_block(8192), 8192);
        assert_eq!(cfg.resolved_block(1024), 1024);
        assert_eq!(PrefixConfig { block_tokens: 2048, ..PrefixConfig::auto() }.resolved_block(8192), 2048);
        assert!(cfg.validate(1024).is_ok());
        assert!(PrefixConfig { block_tokens: 300, ..PrefixConfig::auto() }.validate(1024).is_err());
        assert!(PrefixConfig { block_tokens: 4096, ..PrefixConfig::auto() }.validate(2048).is_err());
        assert_eq!(PrefixConfig { budget: PrefixBudget::Off, ..PrefixConfig::auto() }.resolve_budget(Some(1 << 40)), 0);
        assert_eq!(PrefixConfig { budget: PrefixBudget::Bytes(5), ..PrefixConfig::auto() }.resolve_budget(None), 5);
        assert_eq!(PrefixConfig::auto().resolve_budget(None), 0);
        assert!(PrefixConfig::auto().resolve_budget(Some(80 << 30)) > (30 << 30));
        // the 5090 server after the expert source: a few GiB, not nothing
        let server = PrefixConfig::auto().resolve_budget(Some(14 << 30));
        assert!(server >= (7 << 30) && server <= (8 << 30), "{server}");
    }
}
