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
/// `--prompt-cache-root`, `--turn-token`, `LELEKA_CKPT_REREAD`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConversationConfig {
    /// Checkpoints kept between requests (Original default 6).
    pub(crate) prompt_cache: usize,
    /// A checkpoint every N freshly read prompt tokens (0 = only at turn boundaries).
    pub(crate) prompt_cache_every: usize,
    /// The first turn boundary of a prompt read from token 0 is checkpointed when at least N tokens in.
    pub(crate) prompt_cache_root: usize,
    pub(crate) turn_token: Option<u32>,
    /// `LELEKA_CKPT_REREAD`: read a restorable checkpoint's tokens again instead of restoring it (the check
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
            reread_checkpoints: false,
        }
    }
    /// `LELEKA_CKPT_REREAD` (`kv.ckpt_reread`): read a restorable checkpoint again instead of restoring it.
    pub(crate) fn with_reread(mut self, reread: bool) -> Self {
        self.reread_checkpoints = reread;
        self
    }
    /// The Original's defaults with the operator's real environment: the tools and tests that are their own root.
    #[cfg(test)]
    pub(crate) fn original_from_environment() -> Self {
        Self::original().with_reread(crate::settings::Settings::from_environment().kv.ckpt_reread)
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
    /// Host memory available now; unknown (`None`) unless the device reads it, and an unknown reading fails closed.
    fn available_memory(&self) -> Option<u64> {
        None
    }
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
                    return Err(ConvError(
                        "restoring the draft ring: the restored checkpoint is not the resume point".into(),
                    ));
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
        self.device.available_memory()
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
    /// `reread_to` of the current request (`LELEKA_CKPT_REREAD`).
    pub(super) fn reread_to(&self) -> Option<usize> {
        self.start.as_ref().and_then(|s| s.reread_to)
    }
    /// The decode phase left the session continuable: it holds exactly `consumed`.
    pub(super) fn note_live(&mut self, consumed: Vec<i32>) {
        self.live = Some(consumed);
    }
    /// A request cancelled while its prompt was read (between two chunks, or before the first one): the session stands
    /// at
    /// `reached` published prompt tokens and, when `in_step`, the draft ring with it. The conversation the request
    /// restored
    /// stays the live one (upstream 41cf05a0 `8824e217`, generate.cpp #1620: "a cancelled request that had restored a
    /// parked
    /// conversation dropped it"); before this the request's start had cleared the live claim and nothing gave it back,
    /// so the
    /// next request of the conversation read from its last checkpoint. Returns whether the claim was kept.
    pub(super) fn note_cancelled_prefill(&mut self, prompt: &[i32], reached: u64, in_step: bool) -> bool {
        let Ok(reached) = usize::try_from(reached) else { return false };
        // the cells below `reached` are this prompt's (a restored point is a prefix of it and every published chunk
        // wrote the next ones); the last prompt token always starts the first verify window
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
    pub(super) fn begin<D: ResumeDevice<Point = P>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
    ) -> ConvResult<RequestStart> {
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
mod tests;
