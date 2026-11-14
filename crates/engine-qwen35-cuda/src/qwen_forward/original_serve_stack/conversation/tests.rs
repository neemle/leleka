//! Pins the serve conversation policy over a fake stack: a continuing request resumes at its last turn, a settled
//! session continues live, cancel and failure keep or drop checkpoints, the chain is bounded and reread mode works.

use super::{ConversationConfig, Error, PromptOptions, RequestStart, ResumeDevice, ServeConversation, TURN_TOKEN};
use crate::backend::original_prompt::{PlanLimits, PromptPath, PromptPlan, ResumePoint};

/// A device whose state is the token list it holds; points are copies of it. A restore is only possible
/// to a point that is a prefix of what the device holds (the positional-cell rule).
#[derive(Default)]
struct Fake {
    held: Vec<i32>,
    draft_at: Option<usize>,
    log: Vec<String>,
    fail_restore: bool,
    settled: bool,
}
impl ResumeDevice for Fake {
    type Point = (Vec<i32>, usize);
    fn zero(&mut self) -> Result<(), Error> {
        self.log.push("zero".into());
        self.held.clear();
        self.draft_at = Some(0);
        self.settled = true;
        Ok(())
    }
    fn position(&self) -> Result<u64, Error> {
        Ok(self.held.len() as u64)
    }
    fn save(&mut self) -> Result<Self::Point, Error> {
        self.log.push(format!("save {}", self.held.len()));
        Ok((self.held.clone(), self.draft_at.ok_or(Error::IdentityMismatch)?))
    }
    fn point_position(point: &Self::Point) -> u64 {
        point.0.len() as u64
    }
    fn restore(&mut self, point: &Self::Point) -> Result<(), Error> {
        self.log.push(format!("restore {}", point.0.len()));
        if self.fail_restore || !self.held.starts_with(&point.0) {
            return Err(Error::IdentityMismatch);
        }
        self.held = point.0.clone();
        self.draft_at = None;
        self.settled = true;
        Ok(())
    }
    fn restore_draft(&mut self, point: &Self::Point, resume: usize) -> Result<(), Error> {
        self.log.push(format!("draft {resume}"));
        if point.1 != resume || self.held.len() != resume {
            return Err(Error::IdentityMismatch);
        }
        self.draft_at = Some(point.1);
        Ok(())
    }
    fn live_in_step(&self) -> bool {
        self.settled && self.draft_at == Some(self.held.len())
    }
}

fn config() -> ConversationConfig {
    ConversationConfig { reread_checkpoints: false, prompt_cache_root: 8, ..ConversationConfig::original() }
}

/// One request against the fake: begin, read the plan's batched chunks (the device then holds them),
/// and finish as a decode that committed `reply` (live only when `live`).
fn serve(
    c: &mut ServeConversation<(Vec<i32>, usize)>,
    d: &mut Fake,
    prompt: &[i32],
    reply: &[i32],
    live: bool,
) -> RequestStart {
    let start = c.begin(d, prompt).unwrap();
    assert_eq!(d.held.len(), start.read_from);
    read_batched_chunks(c, d, prompt, &start);
    assert_eq!(d.held.len(), prompt.len() - 1);
    decode_reply(c, d, prompt, reply, live);
    c.finish(true);
    start
}

/// Read every batched chunk of the plan of `prompt` after `begin` (up to the final seed).
fn read_batched_chunks(
    c: &mut ServeConversation<(Vec<i32>, usize)>,
    d: &mut Fake,
    prompt: &[i32],
    start: &RequestStart,
) {
    let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    let options =
        c.config().plan_options(PromptOptions { force_batched: true, ..PromptOptions::original_mode17(1 << 16) });
    let plan = PromptPlan::new(
        &tokens,
        ResumePoint { resume: start.resume, reread_to: start.reread_to },
        None,
        PlanLimits::new(options, 256),
    )
    .unwrap();
    for action in plan {
        if action.path == PromptPath::FinalSeed {
            break;
        }
        assert_eq!(d.held.len(), action.first);
        d.held.extend_from_slice(&prompt[action.first..action.first + action.count]);
        d.draft_at = Some(d.held.len());
        c.after_action(d, prompt, &action).unwrap();
    }
}

/// The decode of a request: the last prompt token and the reply join the session; the ring lags unless `live`.
fn decode_reply(c: &mut ServeConversation<(Vec<i32>, usize)>, d: &mut Fake, prompt: &[i32], reply: &[i32], live: bool) {
    d.held.push(prompt[prompt.len() - 1]);
    d.held.extend_from_slice(reply);
    d.settled = live;
    d.draft_at = live.then_some(d.held.len());
    if live {
        c.note_live(d.held.clone());
    }
}

fn chat(system: usize, turns: &[usize]) -> Vec<i32> {
    let t = TURN_TOKEN as i32;
    let mut ids = vec![1];
    ids.extend((0..system).map(|i| 1000 + i as i32));
    for (k, &n) in turns.iter().enumerate() {
        ids.push(t);
        ids.extend((0..n).map(|i| 5000 + (k * 100 + i) as i32));
    }
    ids.extend([t, 77, 10]);
    ids
}

#[test]
fn a_request_that_extends_the_previous_one_resumes_at_its_last_turn_and_reads_only_the_suffix() {
    let mut c = ServeConversation::new(config());
    let mut d = Fake::default();
    let first = chat(20, &[5]);
    let start = serve(&mut c, &mut d, &first, &[42, 43], false);
    assert_eq!((start.resume, start.read_from), (0, 0));
    assert_eq!(d.log[0], "zero");
    // root (first turn boundary, >= 8 tokens in) and the last turn boundary were checkpointed
    let root = 21;
    let turn = first.len() - 3;
    assert_eq!(c.checkpoint_lengths(), vec![root, turn]);
    // the second request carries the first prompt, the reply and a new user turn
    let mut second = first.clone();
    second.extend([42, 43]);
    second.extend(chat(0, &[4])[1..].iter().copied());
    d.log.clear();
    let start = serve(&mut c, &mut d, &second, &[44], false);
    assert_eq!((start.resume, start.from_live, start.read_from), (turn, false, turn));
    assert_eq!(d.log[..2], [format!("restore {turn}"), format!("draft {turn}")]);
    assert!(c.checkpoint_lengths().contains(&root), "the root is kept");
}

#[test]
fn a_settled_in_step_session_continues_live_without_a_restore() {
    let mut c = ServeConversation::new(config());
    let mut d = Fake::default();
    let first = chat(20, &[5]);
    serve(&mut c, &mut d, &first, &[42, 43], true);
    let held = d.held.clone();
    let mut second = held.clone();
    second.extend([7, 8, 9]);
    d.log.clear();
    let start = serve(&mut c, &mut d, &second, &[1], false);
    assert_eq!((start.resume, start.from_live), (held.len(), true));
    assert!(d.log.iter().all(|l| !l.starts_with("restore") && l != "zero"), "{:?}", d.log);
}

/// Read the first `chunks` batched chunks of the plan of `prompt` after `begin` (the device then holds them, the ring
/// in step).
fn read_chunks(
    c: &mut ServeConversation<(Vec<i32>, usize)>,
    d: &mut Fake,
    prompt: &[i32],
    start: &RequestStart,
    chunks: usize,
) {
    let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    let options =
        c.config().plan_options(PromptOptions { force_batched: true, ..PromptOptions::original_mode17(1 << 16) });
    let plan = PromptPlan::new(
        &tokens,
        ResumePoint { resume: start.resume, reread_to: start.reread_to },
        None,
        PlanLimits::new(options, 256),
    )
    .unwrap();
    for action in plan.take(chunks) {
        assert_eq!(d.held.len(), action.first);
        d.held.extend_from_slice(&prompt[action.first..action.first + action.count]);
        d.draft_at = Some(d.held.len());
        c.after_action(d, prompt, &action).unwrap();
    }
}

/// The same state without the fix: the cancel finishes with nothing noted.
fn assert_cancel_without_the_fix_restores_a_checkpoint(first: &[i32], second: &[i32], reached: usize) {
    let (mut lost, mut lost_d) = (ServeConversation::new(config()), Fake::default());
    serve(&mut lost, &mut lost_d, first, &[42, 43], true);
    let s = lost.begin(&mut lost_d, second).unwrap();
    read_chunks(&mut lost, &mut lost_d, second, &s, 2);
    lost.finish(true);
    let mut third = second[..reached].to_vec();
    third.extend([1, 2, 3]);
    let s = lost.begin(&mut lost_d, &third).unwrap();
    assert!(!s.from_live && s.resume < reached, "without the claim the request restores a checkpoint: {s:?}");
}

/// Upstream 41cf05a0 `8824e217` (generate.cpp #1620): a request cancelled between two prompt windows lost the
/// conversation it had restored. Here the request's start clears the live claim; a cancel in the prompt must give
/// back what the session holds (the restored tokens plus the published chunks), and the conversation's next request
/// continues from it.
#[test]
fn a_request_cancelled_between_prompt_chunks_leaves_its_conversation_live() {
    let mut c = ServeConversation::new(config());
    let mut d = Fake::default();
    let first = chat(20, &[5]);
    serve(&mut c, &mut d, &first, &[42, 43], true);
    let held = d.held.clone();
    let mut second = held.clone();
    second.extend((0..700).map(|i| 6000 + i));
    second.push(10);
    // before: cancelled after two chunks and the claim was gone, so the next request restored the last checkpoint
    let start = c.begin(&mut d, &second).unwrap();
    assert_eq!((start.resume, start.from_live), (held.len(), true));
    read_chunks(&mut c, &mut d, &second, &start, 2);
    let reached = d.held.len();
    assert_eq!(reached, held.len() + 512);
    assert_cancel_without_the_fix_restores_a_checkpoint(&first, &second, reached);
    assert!(c.note_cancelled_prefill(&second, d.position().unwrap(), d.live_in_step()));
    c.finish(true);
    let mut third = second[..reached].to_vec();
    third.extend([1, 2, 3]);
    d.log.clear();
    let start = c.begin(&mut d, &third).unwrap();
    assert_eq!((start.resume, start.from_live, start.read_from), (reached, true, reached));
    assert!(d.log.iter().all(|l| !l.starts_with("restore") && l != "zero"), "{:?}", d.log);
    // the checkpoints the request took before the cancel are kept as prefixes of the live tokens
    assert!(c.checkpoint_lengths().iter().all(|&l| l <= reached));
}

#[test]
fn a_cancel_before_the_first_chunk_keeps_the_restored_session_and_a_session_that_is_not_in_step_keeps_nothing() {
    let mut c = ServeConversation::new(config());
    let mut d = Fake::default();
    let first = chat(20, &[5]);
    serve(&mut c, &mut d, &first, &[42, 43], true);
    let held = d.held.clone();
    let mut second = held.clone();
    second.extend((0..300).map(|i| 6000 + i));
    second.push(10);
    // cancelled before the first chunk: the session stands exactly where the request found it
    let start = c.begin(&mut d, &second).unwrap();
    assert_eq!(start.resume, held.len());
    assert!(c.note_cancelled_prefill(&second, d.position().unwrap(), d.live_in_step()));
    c.finish(true);
    let start = c.begin(&mut d, &second).unwrap();
    assert_eq!((start.resume, start.from_live), (held.len(), true));
    // the draft ring does not stand at the session's position: nothing is claimed (the next request restores a
    // checkpoint)
    read_chunks(&mut c, &mut d, &second, &start, 1);
    d.draft_at = Some(held.len());
    assert!(!d.live_in_step());
    assert!(!c.note_cancelled_prefill(&second, d.position().unwrap(), d.live_in_step()));
    c.finish(true);
    let start = c.begin(&mut d, &second).unwrap();
    assert!(!start.from_live && start.resume < held.len() + 256, "{start:?}");
    assert_no_claim_for_a_position_that_is_not_a_prompt_prefix(&mut c, &second);
}

/// Never a claim for a position that is not a prompt prefix: zero, the whole prompt, or a request that was not placed.
fn assert_no_claim_for_a_position_that_is_not_a_prompt_prefix(
    c: &mut ServeConversation<(Vec<i32>, usize)>,
    second: &[i32],
) {
    assert!(!c.note_cancelled_prefill(second, 0, true));
    assert!(!c.note_cancelled_prefill(second, second.len() as u64, true));
    assert!(!c.note_cancelled_prefill(second, u64::MAX, true));
    c.finish(true);
    assert!(!c.note_cancelled_prefill(second, 10, true), "no request in progress");
}

/// Upstream 41cf05a0 `aece46db`: a prompt of one token is entirely the first verify input; nothing is read, restored
/// or checkpointed, whatever the cache holds (the buffer is zeroed for it, which drops the cells the old checkpoints
/// name).
#[test]
fn a_one_token_prompt_starts_empty_reads_nothing_and_checkpoints_nothing() {
    let mut c = ServeConversation::new(config());
    let mut d = Fake::default();
    let first = chat(20, &[5]);
    serve(&mut c, &mut d, &first, &[42, 43], true);
    let chain = c.checkpoint_lengths();
    assert!(!chain.is_empty());
    let start = c.begin(&mut d, &[first[0]]).unwrap();
    assert_eq!((start.resume, start.from_live, start.read_from), (0, false, 0));
    assert_eq!(d.log.last().map(String::as_str), Some("zero"));
    assert_eq!(d.held.len(), 0);
    // the plan of a 1-token prompt is the final seed alone: no chunk, no checkpoint
    let tokens = [first[0] as u32];
    let options =
        c.config().plan_options(PromptOptions { force_batched: true, ..PromptOptions::original_mode17(1 << 16) });
    let plan = PromptPlan::new(&tokens, ResumePoint::START, None, PlanLimits::new(options, 256)).unwrap();
    assert!(plan.into_iter().all(|a| a.path == PromptPath::FinalSeed));
    c.finish(true);
    // the buffer was zeroed for it, so the displaced conversation's checkpoints (cells that are gone) are dropped
    // with it
    assert!(c.checkpoint_lengths().is_empty());
}

#[test]
fn an_unrelated_prompt_starts_empty_and_a_shared_system_prompt_reuses_the_root() {
    let mut c = ServeConversation::new(config());
    let mut d = Fake::default();
    serve(&mut c, &mut d, &chat(20, &[5]), &[42], false);
    // same system prompt, another chat (its first user turn differs at once): the root checkpoint
    let mut other = chat(20, &[9, 3]);
    other[22] = 9999;
    d.log.clear();
    let start = serve(&mut c, &mut d, &other, &[1], false);
    assert_eq!(start.resume, 21);
    assert_eq!(d.log[0], "restore 21");
    // nothing in common: the empty prompt, and the chain is rebuilt from scratch
    let mut unrelated = chat(3, &[2]);
    unrelated[0] = 2;
    d.log.clear();
    let start = serve(&mut c, &mut d, &unrelated, &[1], false);
    assert_eq!(start.resume, 0);
    assert_eq!(d.log[0], "zero");
    assert!(c.checkpoint_lengths().iter().all(|&l| l < unrelated.len()));
}

#[test]
fn a_failed_request_drops_every_checkpoint_and_a_failed_restore_is_an_error_for_the_caller() {
    let mut c = ServeConversation::new(config());
    let mut d = Fake::default();
    let first = chat(20, &[5]);
    serve(&mut c, &mut d, &first, &[42], false);
    let mut second = first.clone();
    second.extend([42, 9, 9]);
    d.fail_restore = true;
    assert!(c.begin(&mut d, &second).is_err());
    c.invalidate();
    assert!(c.checkpoint_lengths().is_empty());
    d.fail_restore = false;
    let start = serve(&mut c, &mut d, &second, &[1], false);
    assert_eq!(start.resume, 0, "after an invalidation the next request reads from the start");
    // a request that fails mid-way leaves nothing to resume from
    c.begin(&mut d, &second).unwrap();
    c.finish(false);
    assert!(c.checkpoint_lengths().is_empty());
}

#[test]
fn the_chain_is_bounded_and_the_saved_points_follow_it() {
    let mut c = ServeConversation::new(ConversationConfig { prompt_cache: 2, ..config() });
    let mut d = Fake::default();
    let mut prompt = chat(20, &[5]);
    for k in 0..5 {
        serve(&mut c, &mut d, &prompt, &[40 + k], false);
        assert!(c.checkpoint_lengths().len() <= 2);
        assert_eq!(c.saved.len(), c.checkpoint_lengths().len());
        prompt.extend([40 + k]);
        prompt.extend(chat(0, &[3])[1..].iter().copied());
    }
}

#[test]
fn reread_mode_reads_the_checkpoint_again_instead_of_restoring_it() {
    let mut c = ServeConversation::new(ConversationConfig { reread_checkpoints: true, ..config() });
    let mut d = Fake::default();
    let first = chat(20, &[5]);
    serve(&mut c, &mut d, &first, &[42], false);
    let mut second = first.clone();
    second.extend([42, 9, 9]);
    d.log.clear();
    let start = serve(&mut c, &mut d, &second, &[1], false);
    assert_eq!((start.read_from, start.reread_to), (0, Some(first.len() - 3)));
    assert_eq!(d.log[0], "zero");
    assert!(d.log.iter().all(|l| !l.starts_with("restore")));
}

#[test]
fn the_config_follows_the_original_defaults_and_refuses_nonsense() {
    let o = ConversationConfig::original();
    assert_eq!(
        (o.prompt_cache, o.prompt_cache_every, o.prompt_cache_root, o.turn_token),
        (6, 16_384, 2048, Some(248_045))
    );
    assert!(o.validate().is_ok());
    assert!(ConversationConfig { prompt_cache: 0, ..o.clone() }.validate().is_err());
    assert!(ConversationConfig { turn_token: Some(248_320), ..o.clone() }.validate().is_err());
    let plan = o.plan_options(PromptOptions {
        prompt_cache: false,
        turn_token: None,
        root_min: 0,
        ..PromptOptions::original_mode17(4096)
    });
    assert!(plan.prompt_cache && plan.turn_token == Some(248_045) && plan.root_min == 2048);
    assert_eq!(o.options().conversation_cache_bytes, 0, "parking stays off");
}
