//! Test fixture of the stack prefix cache: a fake device with parked state and blocks, prompt and session generators
//! and helpers that drive a request through `PrefixServe` (begin, read chunks, turn). The scenarios are submodules.

use super::{ByteSize, ChunkOutcome, Error, PrefixBudget, PrefixConfig, PrefixDevice, PrefixServe, Start, TailMode};
use crate::backend::original_prompt::{PlanLimits, PromptOptions, PromptPath, PromptPlan, ResumePoint};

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
        Self {
            cells: vec![-1; 1 << 16],
            position: 0,
            digest: 0,
            log: Vec::new(),
            fail_import: false,
            available: Some(1 << 40),
        }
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
pub(super) fn request(
    s: &mut PrefixServe<State, Block>,
    d: &mut Fake,
    prompt: &[i32],
    stop_after_chunks: Option<usize>,
) -> (Option<Start>, u64) {
    let (start, resume) = begin_request(s, d, prompt);
    if read_chunks(s, d, prompt, (resume, stop_after_chunks)) {
        // cancelled before a chunk
        s.finish(true);
        return (start, d.digest);
    }
    assert_eq!(d.position as usize, prompt.len() - 1);
    // the invariant that matters: the cells the session reads are this prompt's
    assert_eq!(&d.cells[..prompt.len() - 1], &prompt[..prompt.len() - 1]);
    s.after_prefill(d, prompt).unwrap();
    s.finish(true);
    (start, d.digest)
}

/// `begin` of one request; the position the prompt resumes at (0 without a hit, the owners are reset).
fn begin_request(s: &mut PrefixServe<State, Block>, d: &mut Fake, prompt: &[i32]) -> (Option<Start>, usize) {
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
    (start, resume)
}

fn grid_options(s: &PrefixServe<State, Block>, resume: usize) -> PromptOptions {
    // like the stack: a request that resumed between two grid points reads the way a full read of its own would
    let grid = if resume.rem_euclid(s.block_tokens()) == 0 { s.block_tokens() } else { 0 };
    PromptOptions {
        grid,
        prompt_cache: false,
        turn_token: None,
        root_min: 0,
        force_batched: true,
        ..PromptOptions::original_mode17(1 << 16)
    }
}

/// Read the chunks of the prompt plan from `resume` (the first of `at`) on the grid; `true`: the request was
/// cancelled before the chunk after which the second of `at` says to stop.
fn read_chunks(s: &mut PrefixServe<State, Block>, d: &mut Fake, prompt: &[i32], at: (usize, Option<usize>)) -> bool {
    let (resume, stop_after_chunks) = at;
    let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    let options = grid_options(s, resume);
    let mut chunks = 0;
    for action in PromptPlan::new(&tokens, ResumePoint::at(resume), None, PlanLimits::new(options, 1024)).unwrap() {
        if action.path == PromptPath::FinalSeed {
            break;
        }
        if stop_after_chunks == Some(chunks) {
            return true;
        }
        s.before_chunk(action.first);
        // a chunk interrupted half way would have written part of its cells: model it by a failing chunk
        d.read(&prompt[action.first..action.first + action.count], action.first);
        s.after_chunk(d, prompt, action.first + action.count).unwrap();
        chunks += 1;
    }
    false
}

/// An agent turn: `request`, then the decode of `reply` (the session consumes the last prompt token and every reply
/// token but the
/// last, which is the pending input) and the request-end checkpoint of `TailMode::Reply`. Returns (start, digest after
/// the
/// prefill, the consumed tokens).
fn turn(
    s: &mut PrefixServe<State, Block>,
    d: &mut Fake,
    prompt: &[i32],
    reply: &[i32],
) -> (Option<Start>, u64, Vec<i32>) {
    let (start, resume) = begin_request(s, d, prompt);
    read_chunks(s, d, prompt, (resume, None));
    s.after_prefill(d, prompt).unwrap();
    let digest = d.digest;
    let mut consumed = prompt[..prompt.len() - 1].to_vec();
    let decoded: Vec<i32> =
        std::iter::once(prompt[prompt.len() - 1]).chain(reply[..reply.len() - 1].iter().copied()).collect();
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

fn tail_serve(mode: TailMode) -> PrefixServe<State, Block> {
    PrefixServe::new(PrefixConfig { tail: mode, ..cfg() }, 1024, 1 << 30, "test")
}

fn governor() -> leleka_memory::Governor {
    let mut cfg = leleka_memory::GovernorConfig::new(leleka_memory::Policy::for_host(121 << 30, false));
    cfg.log = false;
    leleka_memory::Governor::new(cfg, std::sync::Arc::new(leleka_memory::FakeProc::default()))
}

mod deferred_decode_tail;
mod one_token_prompt_reads;
mod second_session;
