//! `generate.cpp --serve`'s conversation cache bound to the Original serve stack.
//!
//! An agent resends the whole conversation with every request. The policy that decides where a request starts
//! reading (continue the live session, restore the deepest checkpoint that is a prefix of the prompt, or start
//! empty), when checkpoints are taken (the last turn boundary, the first turn boundary of a long system prompt,
//! every `--prompt-cache-every` fresh tokens) and which are kept (`--prompt-cache` of them, root pinned, LRU) is
//! the golden-tested port in `crate::conversation::manager`. This module is its device side for a stack that
//! drives a `QwenSession`:
//!
//! * a checkpoint is the session's own Original checkpoint (immutable GDN/PLE host priors, the twelve resident
//!   QSA witnesses = index checkpoint + mapped K/V prefix) plus the MTP draft ring's immutable snapshot, both
//!   taken at a published prompt-chunk boundary. The positional K/V stays where it is, exactly as in the
//!   Original ("a checkpoint is only valid while the positional cells below it still hold ITS tokens");
//! * restoring one re-stamps it onto the session's current branch generation and rolls the session and the
//!   resident layers back (`restore_original_checkpoint`), then re-anchors the draft ring at the paired
//!   snapshot and runs the drafter's `kv_restore(resume)` (`mtp.kv_restore` in generate.cpp);
//! * `zero_session` is the stack's reset to the empty prompt.
//!
//! Not bound (refused, so the policy skips them): parking whole conversations in host RAM
//! (`--conversation-cache-mib`, opt-in and off by default in the Original too). Live continuation is used only
//! when the draft ring stands at the session's position after the decode phase; the Original also continues
//! when the last window was never drafted (EOS/length skip the draft), leaving a gap in the ring that this
//! port's draft lineage does not admit, so such a request resumes from its last turn checkpoint instead.
use super::super::contract::Error;
use crate::backend::original_prompt::{PromptAction, PromptOptions};
use crate::conversation::{
    cache::{ConversationCheckpoint, ConversationKvReuse, SavedConversation},
    manager::{ConversationManager, ConversationOptions, RequestStart, SessionEngine},
    model::{ConvError, ConvResult},
    snapshot::{ConversationView, RestoreOutcome},
};

/// `--turn-token`: `<|im_start|>`.
pub(crate) const TURN_TOKEN: u32 = 248_045;

/// Operator options of the conversation cache (generate.cpp `--prompt-cache`, `--prompt-cache-every`,
/// `--prompt-cache-root`, `--turn-token`, `STRATA_CKPT_REREAD`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConversationConfig {
    /// Checkpoints kept between requests (Original default 6).
    pub(crate) prompt_cache: usize,
    /// A checkpoint every N freshly read prompt tokens (0 = only at turn boundaries).
    pub(crate) prompt_cache_every: usize,
    /// The first turn boundary of a prompt read from token 0 is checkpointed when at least N tokens in.
    pub(crate) prompt_cache_root: usize,
    pub(crate) turn_token: Option<u32>,
    /// `STRATA_CKPT_REREAD`: read a restorable checkpoint's tokens again instead of restoring it (the check
    /// of the checkpoint: the answer must match the restored one token for token).
    pub(crate) reread_checkpoints: bool,
}
impl ConversationConfig {
    /// The Original's defaults.
    pub(crate) fn original() -> Self {
        Self {
            prompt_cache: 6,
            prompt_cache_every: 16_384,
            prompt_cache_root: 2048,
            turn_token: Some(TURN_TOKEN),
            reread_checkpoints: std::env::var_os("STRATA_CKPT_REREAD").is_some(),
        }
    }
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.prompt_cache == 0 || self.prompt_cache > 64 || self.turn_token.is_some_and(|t| t >= 248_320) {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn options(&self) -> ConversationOptions {
        ConversationOptions {
            prompt_cache: self.prompt_cache as i64,
            prompt_cache_every: self.prompt_cache_every as i64,
            // parking is not bound to this stack (see the module note)
            conversation_cache_bytes: 0,
            reread_checkpoints: self.reread_checkpoints,
            ..ConversationOptions::default()
        }
    }
    /// The prompt-plan knobs of a request read with the cache on.
    pub(crate) fn plan_options(&self, mut options: PromptOptions) -> PromptOptions {
        options.prompt_cache = true;
        options.turn_token = self.turn_token;
        options.root_min = self.prompt_cache_root;
        options
    }
}

/// What the binding needs from the stack's owners. `Point` is one saved checkpoint of the session and the draft
/// ring, taken together where both stand.
pub(super) trait ResumeDevice {
    type Point;
    /// The stack's reset to the empty prompt (session, draft ring, resident layers).
    fn zero(&mut self) -> Result<(), Error>;
    /// Prompt tokens the session holds.
    fn position(&self) -> Result<u64, Error>;
    /// Checkpoint the session and the draft ring where they stand (a published prompt-chunk boundary).
    fn save(&mut self) -> Result<Self::Point, Error>;
    /// The position a saved point restores to.
    fn point_position(point: &Self::Point) -> u64;
    /// Roll the session and the resident layers back to `point` (target side).
    fn restore(&mut self, point: &Self::Point) -> Result<(), Error>;
    /// After `restore`: re-anchor the draft ring at the point's snapshot and resynchronise the drafter.
    fn restore_draft(&mut self, point: &Self::Point, resume: usize) -> Result<(), Error>;
    /// Live continuation: the session's recurrent state is settled and the draft ring stands at its position.
    fn live_in_step(&self) -> bool;
}

struct Saved<P> {
    ids: Vec<i32>,
    point: P,
}

/// The policy plus the device-side checkpoints it names (by token prefix).
pub(super) struct ServeConversation<P> {
    config: ConversationConfig,
    manager: ConversationManager,
    saved: Vec<Saved<P>>,
    /// This request's start, between `begin` and `finish`.
    start: Option<RequestStart>,
    /// What the session holds after the decode phase when it can be continued as is.
    live: Option<Vec<i32>>,
}

/// The `SessionEngine` the policy drives, over the stack and the saved points.
struct Engine<'a, D: ResumeDevice> {
    device: &'a mut D,
    saved: &'a mut Vec<Saved<D::Point>>,
    /// The point `checkpoint_restore` restored in this `begin_request` (its draft half follows).
    restored: Option<usize>,
}

fn conv(what: &str, error: Error) -> ConvError {
    ConvError(format!("{what}: {error:?}"))
}
const NO_PARKING: &str = "parking whole conversations is not bound to the Original serve stack";

impl<D: ResumeDevice> SessionEngine for Engine<'_, D> {
    fn snapshot_bytes(&mut self, _: &ConversationView<'_>) -> ConvResult<usize> {
        Err(ConvError(NO_PARKING.into()))
    }
    fn snapshot_capture_bytes(&mut self, _: &ConversationKvReuse, _: &ConversationView<'_>) -> ConvResult<usize> {
        Err(ConvError(NO_PARKING.into()))
    }
    fn snapshot_save(
        &mut self,
        _: &ConversationView<'_>,
        _: ConversationKvReuse,
        _: &mut usize,
    ) -> ConvResult<SavedConversation> {
        Err(ConvError(NO_PARKING.into()))
    }
    fn snapshot_validate(&mut self, _: &SavedConversation) -> ConvResult<()> {
        Err(ConvError(NO_PARKING.into()))
    }
    fn snapshot_restore(&mut self, _: &SavedConversation) -> RestoreOutcome {
        RestoreOutcome::Invalid(NO_PARKING.into())
    }
    fn checkpoint_save(&mut self, c: &mut ConversationCheckpoint) -> ConvResult<()> {
        let position = self.device.position().map_err(|e| conv("checkpoint position", e))?;
        if position != c.ids.len() as u64 || !c.imgs.is_empty() {
            return Err(ConvError("a conversation checkpoint must be taken where the session stands".into()));
        }
        let point = self.device.save().map_err(|e| conv("checkpoint save", e))?;
        if D::point_position(&point) != position {
            return Err(ConvError("checkpoint save: the saved point names another position".into()));
        }
        self.saved.retain(|s| s.ids.len() != c.ids.len());
        self.saved.push(Saved { ids: c.ids.clone(), point });
        Ok(())
    }
    fn checkpoint_restore(&mut self, c: &ConversationCheckpoint) -> ConvResult<()> {
        let index = self
            .saved
            .iter()
            .position(|s| s.ids == c.ids)
            .ok_or_else(|| ConvError("no saved point for the conversation checkpoint".into()))?;
        self.device.restore(&self.saved[index].point).map_err(|e| conv("checkpoint restore", e))?;
        self.restored = Some(index);
        Ok(())
    }
    fn synchronize(&mut self) -> ConvResult<()> {
        // every save/restore completes its own device work before it returns
        Ok(())
    }
    fn zero_session(&mut self) -> ConvResult<()> {
        self.restored = None;
        self.saved.clear();
        self.device.zero().map_err(|e| conv("zeroing the session", e))
    }
    fn restore_draft(&mut self, resume: usize) -> ConvResult<()> {
        match self.restored.take() {
            Some(index) => {
                let saved = &self.saved[index];
                if saved.ids.len() != resume {
                    return Err(ConvError("restoring the draft ring: the restored checkpoint is not the resume point".into()));
                }
                self.device.restore_draft(&saved.point, resume).map_err(|e| conv("restoring the draft ring", e))
            }
            // from the live session: nothing was restored, the ring must already stand there
            None if self.device.live_in_step() && self.device.position().is_ok_and(|p| p == resume as u64) => Ok(()),
            None => Err(ConvError("restoring the draft ring: the live session is not in step".into())),
        }
    }
    fn set_steering(&mut self, _enabled: bool) {}
    fn available_memory(&mut self) -> Option<u64> {
        crate::conversation::memory::available_memory()
    }
}

impl<P> ServeConversation<P> {
    pub(super) fn new(config: ConversationConfig) -> Self {
        let manager = ConversationManager::new(config.options());
        Self { config, manager, saved: Vec::new(), start: None, live: None }
    }
    pub(super) fn config(&self) -> &ConversationConfig {
        &self.config
    }
    /// Drop every checkpoint and the live state (a failed request, a reset outside the policy).
    pub(super) fn invalidate(&mut self) {
        self.manager.invalidate();
        self.saved.clear();
        self.start = None;
        self.live = None;
    }
    /// The saved points follow the policy's chain (eviction, rewind) after every call into it.
    fn prune(&mut self) {
        let checks = self.manager.checkpoints();
        self.saved.retain(|s| checks.iter().any(|c| c.ids == s.ids));
    }
    fn log_events(&mut self) {
        for line in self.manager.take_events() {
            operator_line(&line);
        }
    }
    /// `reread_to` of the current request (`STRATA_CKPT_REREAD`).
    pub(super) fn reread_to(&self) -> Option<usize> {
        self.start.as_ref().and_then(|s| s.reread_to)
    }
    /// The decode phase left the session continuable: it holds exactly `consumed`.
    pub(super) fn note_live(&mut self, consumed: Vec<i32>) {
        self.live = Some(consumed);
    }
    /// A request cancelled while its prompt was read (between two chunks, or before the first one): the session stands at
    /// `reached` published prompt tokens and, when `in_step`, the draft ring with it. The conversation the request restored
    /// stays the live one (upstream 41cf05a0 `8824e217`, generate.cpp #1620: "a cancelled request that had restored a parked
    /// conversation dropped it"); before this the request's start had cleared the live claim and nothing gave it back, so the
    /// next request of the conversation read from its last checkpoint. Returns whether the claim was kept.
    pub(super) fn note_cancelled_prefill(&mut self, prompt: &[i32], reached: u64, in_step: bool) -> bool {
        let Ok(reached) = usize::try_from(reached) else { return false };
        // the cells below `reached` are this prompt's (a restored point is a prefix of it and every published chunk wrote the
        // next ones); the last prompt token always starts the first verify window
        if !in_step || self.start.is_none() || reached == 0 || reached >= prompt.len() {
            return false;
        }
        self.live = Some(prompt[..reached].to_vec());
        true
    }
    /// How many checkpoints the policy currently keeps (the memory inventory's conversation class).
    pub(super) fn checkpoint_count(&self) -> usize {
        self.manager.checkpoints().len()
    }
    /// Checkpoints the policy currently keeps, by length (tests).
    #[cfg(test)]
    pub(super) fn checkpoint_lengths(&self) -> Vec<usize> {
        self.manager.checkpoints().iter().map(|c| c.ids.len()).collect()
    }
}

impl<P> ServeConversation<P> {
    /// generate.cpp at the head of a request: decide where `prompt` starts reading and put the owners there.
    /// An error leaves the owners in an unknown place; the caller drops the cache and resets.
    pub(super) fn begin<D: ResumeDevice<Point = P>>(&mut self, device: &mut D, prompt: &[i32]) -> ConvResult<RequestStart> {
        self.start = None;
        self.live = None;
        let mut engine = Engine { device, saved: &mut self.saved, restored: None };
        let started = self.manager.begin_request(&mut engine, prompt, &[], true);
        self.log_events();
        self.prune();
        let start = started?;
        self.start = Some(start.clone());
        Ok(start)
    }
    /// After the caller published one action of the request's prompt plan: the periodic checkpoint after a
    /// batched chunk, the turn/root checkpoint at a segment end.
    pub(super) fn after_action<D: ResumeDevice<Point = P>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
        action: &PromptAction,
    ) -> ConvResult<()> {
        if self.start.is_none() {
            // this request was not placed by `begin` (the cache was dropped): nothing to bookkeep
            return Ok(());
        }
        let mut engine = Engine { device, saved: &mut self.saved, restored: None };
        let result = self.manager.after_prompt_action(&mut engine, prompt, &[], action);
        self.log_events();
        self.prune();
        result
    }
    /// The request is over. `completed` is false for a request that failed (its checkpoints may name state a
    /// failed transaction left behind): everything is dropped. Otherwise the live state is what the decode
    /// phase noted, if anything.
    pub(super) fn finish(&mut self, completed: bool) {
        let placed = self.start.take().is_some();
        if !completed {
            self.invalidate();
            return;
        }
        if !placed {
            self.live = None;
            return;
        }
        match self.live.take() {
            Some(consumed) => self.manager.finish_request(consumed, &[], false),
            None => self.manager.finish_request(Vec::new(), &[], true),
        }
    }
}

fn operator_line(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {line}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::original_prompt::{PromptPath, PromptPlan};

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
    fn serve(c: &mut ServeConversation<(Vec<i32>, usize)>, d: &mut Fake, prompt: &[i32], reply: &[i32], live: bool) -> RequestStart {
        let start = c.begin(d, prompt).unwrap();
        assert_eq!(d.held.len(), start.read_from);
        let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
        let options = c.config().plan_options(PromptOptions { force_batched: true, ..PromptOptions::original_mode17(1 << 16) });
        let plan = PromptPlan::new(&tokens, start.resume, start.reread_to, None, options, 256).unwrap();
        for action in plan {
            if action.path == PromptPath::FinalSeed {
                break;
            }
            assert_eq!(d.held.len(), action.first);
            d.held.extend_from_slice(&prompt[action.first..action.first + action.count]);
            d.draft_at = Some(d.held.len());
            c.after_action(d, prompt, &action).unwrap();
        }
        assert_eq!(d.held.len(), prompt.len() - 1);
        // decode: the last prompt token and the reply join the session; the ring lags unless `live`
        d.held.push(prompt[prompt.len() - 1]);
        d.held.extend_from_slice(reply);
        d.settled = live;
        d.draft_at = live.then_some(d.held.len());
        if live {
            c.note_live(d.held.clone());
        }
        c.finish(true);
        start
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

    /// Read the first `chunks` batched chunks of the plan of `prompt` after `begin` (the device then holds them, the ring in step).
    fn read_chunks(c: &mut ServeConversation<(Vec<i32>, usize)>, d: &mut Fake, prompt: &[i32], start: &RequestStart, chunks: usize) {
        let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
        let options = c.config().plan_options(PromptOptions { force_batched: true, ..PromptOptions::original_mode17(1 << 16) });
        let plan = PromptPlan::new(&tokens, start.resume, start.reread_to, None, options, 256).unwrap();
        for action in plan.take(chunks) {
            assert_eq!(d.held.len(), action.first);
            d.held.extend_from_slice(&prompt[action.first..action.first + action.count]);
            d.draft_at = Some(d.held.len());
            c.after_action(d, prompt, &action).unwrap();
        }
    }

    /// Upstream 41cf05a0 `8824e217` (generate.cpp #1620): a request cancelled between two prompt windows lost the conversation
    /// it had restored. Here the request's start clears the live claim; a cancel in the prompt must give back what the
    /// session holds (the restored tokens plus the published chunks), and the conversation's next request continues from it.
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
        let (mut lost, mut lost_d) = (ServeConversation::new(config()), Fake::default());
        {
            // the same state without the fix: the cancel finishes with nothing noted
            serve(&mut lost, &mut lost_d, &first, &[42, 43], true);
            let s = lost.begin(&mut lost_d, &second).unwrap();
            read_chunks(&mut lost, &mut lost_d, &second, &s, 2);
            lost.finish(true);
            let mut third = second[..reached].to_vec();
            third.extend([1, 2, 3]);
            let s = lost.begin(&mut lost_d, &third).unwrap();
            assert!(!s.from_live && s.resume < reached, "without the claim the request restores a checkpoint: {s:?}");
        }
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
        // the draft ring does not stand at the session's position: nothing is claimed (the next request restores a checkpoint)
        read_chunks(&mut c, &mut d, &second, &start, 1);
        d.draft_at = Some(held.len());
        assert!(!d.live_in_step());
        assert!(!c.note_cancelled_prefill(&second, d.position().unwrap(), d.live_in_step()));
        c.finish(true);
        let start = c.begin(&mut d, &second).unwrap();
        assert!(!start.from_live && start.resume < held.len() + 256, "{start:?}");
        // never a claim for a position that is not a prompt prefix: zero, the whole prompt, or a request that was not placed
        assert!(!c.note_cancelled_prefill(&second, 0, true));
        assert!(!c.note_cancelled_prefill(&second, second.len() as u64, true));
        assert!(!c.note_cancelled_prefill(&second, u64::MAX, true));
        c.finish(true);
        assert!(!c.note_cancelled_prefill(&second, 10, true), "no request in progress");
    }

    /// Upstream 41cf05a0 `aece46db`: a prompt of one token is entirely the first verify input; nothing is read, restored or
    /// checkpointed, whatever the cache holds (the buffer is zeroed for it, which drops the cells the old checkpoints name).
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
        let options = c.config().plan_options(PromptOptions { force_batched: true, ..PromptOptions::original_mode17(1 << 16) });
        let plan = PromptPlan::new(&tokens, 0, None, None, options, 256).unwrap();
        assert!(plan.into_iter().all(|a| a.path == PromptPath::FinalSeed));
        c.finish(true);
        // the buffer was zeroed for it, so the displaced conversation's checkpoints (cells that are gone) are dropped with it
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
        assert_eq!((o.prompt_cache, o.prompt_cache_every, o.prompt_cache_root, o.turn_token), (6, 16_384, 2048, Some(248_045)));
        assert!(o.validate().is_ok());
        assert!(ConversationConfig { prompt_cache: 0, ..o.clone() }.validate().is_err());
        assert!(ConversationConfig { turn_token: Some(248_320), ..o.clone() }.validate().is_err());
        let plan = o.plan_options(PromptOptions { prompt_cache: false, turn_token: None, root_min: 0, ..PromptOptions::original_mode17(4096) });
        assert!(plan.prompt_cache && plan.turn_token == Some(248_045) && plan.root_min == 2048);
        assert_eq!(o.options().conversation_cache_bytes, 0, "parking stays off");
    }
}
