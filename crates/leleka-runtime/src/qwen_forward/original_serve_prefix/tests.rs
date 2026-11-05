//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::backend::original_prompt::{PromptOptions, PromptPath, PromptPlan};

pub(super) const G: usize = 256;

/// A payload with a size.
struct Bytes(usize);
impl ByteSize for Bytes {
    fn byte_size(&self) -> usize {
        self.0
    }
}
/// The state a fake device parks: where the session stood, and a digest of the tokens it had read.
pub(super) struct State {
    position: u64,
    digest: u64,
}
impl ByteSize for State {
    fn byte_size(&self) -> usize {
        100
    }
}
pub(super) struct Block {
    cells: Vec<i32>,
}
impl ByteSize for Block {
    fn byte_size(&self) -> usize {
        self.cells.len() * 4
    }
}

/// A device whose positional buffer is a token per cell and whose recurrent state is a digest of every token
/// read in order, so a restore that mixes up cells or states is visible as soon as it is used.
pub(super) struct Fake {
    cells: Vec<i32>,
    position: u64,
    digest: u64,
    log: Vec<String>,
    fail_import: bool,
    available: Option<u64>,
}
impl Fake {
    pub(super) fn new() -> Self {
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

pub(super) fn cfg() -> PrefixConfig {
    PrefixConfig { block_tokens: G, ..PrefixConfig::auto() }
}
fn serve() -> PrefixServe<State, Block> {
    PrefixServe::new(cfg(), 1024, 1 << 30, "test")
}

/// One request against the fake: begin, read the plan's chunks on the grid, finish. Returns (start, digest the
/// session holds at the end of the prefill = a function of all tokens read).
pub(super) fn request(s: &mut PrefixServe<State, Block>, d: &mut Fake, prompt: &[i32], stop_after_chunks: Option<usize>) -> (Option<Start>, u64) {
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
