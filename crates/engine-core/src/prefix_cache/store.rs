//! The content-addressed prefix store: shared blocks, checkpoint nodes, and the adaptive admission and eviction
//! policy.
//!
//! * A **block** holds the K/V cells and index rows of `block_tokens` consecutive tokens, keyed by the hash chain
//!   value after it (so by the whole token prefix it ends). Two sessions with the same system prompt reach the same
//!   blocks and share ONE copy; a block is freed when no node covers it any more (`refs`).
//! * A **node** is a checkpoint: the model's recurrent state after a whole number of blocks `k`, keyed by the chain
//!   value after block `k - 1`. Restoring it needs its `k` blocks and nothing else, so a request resumes from the
//!   deepest node that is a prefix of its prompt, whichever session created it.
//! * A node belongs to a **session**: the session of the node its request resumed from, or a fresh one when the
//!   request starts a session or branches below a node another session has already continued. The store keeps when
//!   each session was last seen and how many of its nodes it holds, so the newest state of a session that is still
//!   running is never refused in favour of a state no session uses.
//! * A session is **live** while it is still taking turns for the room: the store has seen `S` sessions, and a session
//!   used within the last `S` requests is in that rotation. The state of a session outside it is worth nothing
//!   to the next admission and gives way first (see [`PrefixStore::live_floor`]); the states of a live session are
//!   displaced only by the ordinary value comparison. A write with no candidate in front of it (`set_budget`) uses the
//!   same floor; a read that only ranks the store (`heads_by_value`) discounts nothing.
//! * Admission and eviction work on expected tokens saved per byte (see [`PolicyParams`]); the store never holds
//!   more than `budget_bytes` of payload.
//!
//! The payload types are the caller's (host images in production, tiny structs in the tests); the store only needs
//! their sizes.

use super::hash::{CHAIN_SEED, chain, chain_step};
use std::collections::{HashMap, HashSet};

/// Bytes a payload pins in host memory.
pub trait ByteSize {
    fn byte_size(&self) -> usize;
}

/// Knobs of the value estimate. The defaults are the operator-facing policy.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyParams {
    /// Probability that the next request of a session continues from the deepest node it just created.
    pub frontier_prior: f64,
    /// Probability that an interior node (one with a deeper neighbour in its chain) is hit again; each branch below
    /// it raises it, because a branch point is by definition shared.
    pub interior_prior: f64,
    /// Weight of the decayed hit mass in the hit probability.
    pub hit_gain: f64,
    /// Hit mass of a hit by ANOTHER session than the one that built the node (a shared root, or a rewrite of
    /// history): evidence that the node is a branch point.
    pub shared_weight: f64,
    /// Hit mass of a session's own continuation. 0 by default: such a hit only says the node WAS the session's
    /// frontier, which the frontier prior already values, and counting it would keep every superseded frontier
    /// looking like a branch point. (It still refreshes the node's age.)
    pub continuation_weight: f64,
    /// Requests after which priors and hit mass halve.
    pub half_life: f64,
    /// Session retention in milliseconds of wall time: a node nobody has used for this long is dropped (`expire`), and
    /// until then the older a node's last use, the lower it ranks against newer sessions when the budget runs out
    /// (`recency_floor` at the limit). 0 = no time limit. Default 60 minutes.
    pub retention_ms: u64,
    /// Share of a node's value that survives at the end of the retention window (1.0 = age never matters).
    pub recency_floor: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StoreConfig {
    /// Tokens per block; every node sits on a multiple of it.
    pub block_tokens: usize,
    /// Payload bytes the store may hold.
    pub budget_bytes: usize,
    /// Hard cap on checkpoint nodes (each also bounds an O(nodes x depth) scoring pass).
    pub max_nodes: usize,
    pub policy: PolicyParams,
}

/// Counters for the metrics line and the status endpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub requests: u64,
    pub hits: u64,
    /// Hits on a branch point: a node with descendants (a prefix shared by several sessions, or a forked history).
    pub shared_hits: u64,
    pub misses: u64,
    pub reused_tokens: u64,
    pub prompt_tokens: u64,
    pub admitted: u64,
    pub already_cached: u64,
    pub rejected: u64,
    pub evicted: u64,
    /// Nodes dropped because no request used them for the retention time (also counted in `evicted`).
    pub expired: u64,
    /// Admitted on an estimate, then evicted at once because the real payload was bigger and worth less.
    pub rejected_after_build: u64,
}

struct Block<B> {
    tokens: Box<[i32]>,
    payload: B,
    bytes: usize,
    /// Nodes whose path covers this block.
    refs: u32,
}

/// The part of a request-end checkpoint that is not a whole block: the tokens after the last full block of its path and
/// their cells (rounded up to whole 4-cell pages by the device side).
struct Tail<B> {
    tokens: Box<[i32]>,
    payload: B,
}

struct Node<N, B> {
    /// Chain values of blocks `0..k`. For a grid node the last one is the node's key; a TAIL node (a checkpoint at the
    /// end of a request, between two grid points) has the key `chain_step(path[k - 1], tail tokens)` and covers `k`
    /// blocks plus its tail.
    path: Box<[u64]>,
    tail: Option<Tail<B>>,
    payload: N,
    bytes: usize,
    touched: u64,
    /// Wall time (the store's `now_ms`) of the last request that used this node, or of its creation.
    last_used_ms: u64,
    hit_mass: f64,
    hit_stamp: u64,
    hits: u64,
    shared_hits: u64,
    /// Built as the deepest node of its request (the likeliest resume point of the session's next request).
    frontier: bool,
    /// The session whose request created this node (see [`PrefixStore::sessions`]).
    session: u64,
}

/// What the store knows about a session: when its nodes were last used, and how many of them it holds.
#[derive(Clone, Debug)]
struct SessionUse {
    /// Request clock of the most recent request that used one of this session's nodes. The session is live while this
    /// is inside the live window of the store (see [`PrefixStore::live_floor`]).
    seen_at: u64,
    /// Nodes of this session the store holds. 0 for a session the budget has taken everything from: it stays tracked
    /// until it leaves the live window, because it is still asking.
    nodes: u32,
}

/// The deepest cached node that is a prefix of a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    pub key: u64,
    pub tokens: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    /// The entry alone is bigger than the budget.
    TooLarge,
    /// Making room would evict entries worth more than this one.
    NotWorth,
    /// Nothing left to evict.
    NoRoom,
    /// A block with this chain value holds other tokens (a 64-bit collision): never cached.
    Collision,
    /// `commit` got blocks other than the candidate's missing ones.
    Mismatch,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Consider {
    /// A node for exactly this prefix exists (it was touched).
    Exists,
    Rejected(Reject),
    /// Room was made; build the payloads and `commit`.
    Admit(Candidate),
}

/// An admitted insertion waiting for its payloads.
#[derive(Debug, PartialEq, Eq)]
pub struct Candidate {
    key: u64,
    path: Vec<u64>,
    /// Tokens after the last full block (0 for a grid node).
    tail_len: usize,
    /// Block indices (0-based) whose payload the store does not hold yet.
    pub missing: Vec<usize>,
    frontier: bool,
    /// The session this node belongs to.
    session: u64,
    /// The live floor of the request that made this candidate (see [`PrefixStore::live_floor`]): the clock a victim's
    /// session must have been used at for its state to be worth keeping.
    floor: u64,
}

/// The payloads of a node being inserted: its recurrent state and the blocks the store did not hold yet.
pub struct NodePayload<N, B> {
    pub state: N,
    pub blocks: Vec<(usize, B)>,
}

/// The tail of a tail node: the cells after the last full block, and the end (in tokens) of the tail node that must
/// stay standing when this one supersedes the others of its history (`None`: none is kept).
pub struct KeptTail<B> {
    pub tail: B,
    pub keep_end: Option<usize>,
}

struct Scored {
    key: u64,
    /// Expected tokens saved per byte freed (the order victims are taken in).
    score: f64,
    /// Expected tokens saved (probability of a hit x tokens only this node saves).
    value: f64,
    freed: usize,
}

pub struct PrefixStore<N, B> {
    cfg: StoreConfig,
    blocks: HashMap<u64, Block<B>>,
    nodes: HashMap<u64, Node<N, B>>,
    /// Tail nodes by the chain value of the last full block they extend.
    tails: HashMap<u64, Vec<u64>>,
    /// The sessions the store has seen, by session id: every session that holds a node, plus the ones that lost their
    /// last node to the budget and have not yet left the live window. This is what the live window counts.
    sessions: HashMap<u64, SessionUse>,
    /// The next fresh session id.
    next_session: u64,
    clock: u64,
    /// Wall time in milliseconds as of the last `tick_at` / `set_now`; supplied by the caller so the policy is
    /// deterministic.
    now_ms: u64,
    node_bytes: usize,
    block_bytes: usize,
    stats: Stats,
    /// Blocks of an admitted candidate's path whose last node was evicted to make room for it: kept (the candidate
    /// is about to cover them again) until `commit` or `abort`.
    orphans: HashSet<u64>,
}

#[cfg(test)]
mod tests;

mod decayed;
mod policy_params_default;
mod prefix_store;
use decayed::decayed;
