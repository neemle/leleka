//! Moved out of the parent module by STRA-338: impl ConversationManager (2).

#[allow(unused_imports)]
use super::*;



impl ConversationManager {

    /// Decide where `ids` starts reading and put the device in that state:
    /// continue the live session, restore a checkpoint, restore a parked
    /// conversation (parking the outgoing one first), or start empty. Any
    /// error is fatal for the request and the device state is then undefined.
    pub fn begin_request(
        &mut self,
        engine: &mut dyn SessionEngine,
        ids: &[i32],
        req_imgs: &[ConversationImageKey],
        want_cvec: bool,
    ) -> ConvResult<RequestStart> {
        let prompt_cache = self.options.prompt_cache > 0;
        let mut resume = 0usize;
        let mut from_live = false;
        if prompt_cache && want_cvec == self.cvec_cached {
            if self.live_ok && starts_with(&self.live, &self.live_imgs, ids, req_imgs) {
                resume = self.live.len();
                from_live = true;
            }
            for c in &self.checks {
                if c.ids.len() > resume && starts_with(&c.ids, &c.imgs, ids, req_imgs) {
                    resume = c.ids.len();
                    from_live = false;
                }
            }
        }
        let parked = self.cache.best(ids, req_imgs, want_cvec);
        let mut incoming = if parked.tokens as usize > resume {
            self.cache.take(parked.index)
        } else {
            None
        };
        // Reject the entire image before parking/overwriting the outgoing
        // state. Invalid entries can safely fall back to the existing prefix.
        if let Some(image) = &incoming
            && let Err(e) = engine.snapshot_validate(image)
        {
            self.events.push(format!(
                "conversation cache: discard invalid snapshot ({e})"
            ));
            incoming = None;
        }
        // Preserve the outgoing branch before any checkpoint rewind, reset or
        // incoming restore overwrites the positional state it requires.
        if !from_live || incoming.is_some() {
            let held = incoming.as_ref().map_or(0, SavedConversation::bytes);
            self.park_current(engine, held)?;
        }
        let mut restored = None;
        if let Some(mut image) = incoming {
            match engine.snapshot_restore(&image) {
                RestoreOutcome::Restored => {}
                // Already prevalidated: a failure here is fatal, never
                // permission to decode from a partially restored session.
                RestoreOutcome::Invalid(e) | RestoreOutcome::TransferFailed(e) => {
                    return Err(ConvError(format!("restoring parked conversation: {e}")));
                }
            }
            self.live = std::mem::take(&mut image.live.ids);
            self.live_imgs = std::mem::take(&mut image.live.imgs);
            self.checks = std::mem::take(&mut image.checkpoints);
            self.cvec_cached = image.cvec;
            resume = parked.tokens as usize;
            from_live = parked.live;
            restored = Some((resume, from_live));
            if self.options.incremental_capture {
                self.cache
                    .retain(std::mem::take(&mut image.kv), self.live.len() as i64);
            }
            self.events.push(format!(
                "conversation cache: restored {resume} tokens ({}); parked={} bytes={}",
                if from_live { "live" } else { "checkpoint" },
                self.cache.size(),
                self.cache.bytes()
            ));
        }
        if want_cvec != self.cvec_cached {
            self.live_ok = false;
            self.checks.clear();
            self.cvec_cached = want_cvec;
        }
        engine.set_steering(want_cvec);
        // This request rewrites every cell from `resume` on, so a checkpoint
        // past it (or not on this prompt's path) no longer has its cells; the
        // ones kept are prefixes of both the old tokens and the new.
        self.checks
            .retain(|c| c.ids.len() <= resume && starts_with(&c.ids, &c.imgs, ids, req_imgs));
        self.live_ok = false; // until this request has finished, the session is in between
        let mut reread_to = None;
        if resume == 0 {
            engine.zero_session()?;
            self.checks.clear();
        } else if !from_live {
            let Some(index) = self.checks.iter().rposition(|k| k.ids.len() == resume) else {
                return Err(ConvError(
                    "restoring a conversation checkpoint failed".into(),
                ));
            };
            self.check_clock += 1;
            self.checks[index].used = self.check_clock;
            if self.options.reread_checkpoints {
                // THE CHECK OF THE CHECKPOINT: read its tokens again from
                // position 0 instead of restoring it; with the expert set
                // fixed the answer must match the restored one token for token.
                engine.zero_session()?;
                reread_to = Some(resume);
                self.events.push(format!(
                    "STRATA_CKPT_REREAD: reading {resume} tokens again instead of restoring"
                ));
            } else {
                let c = &self.checks[index];
                if !c.stage_parts.is_empty() || engine.checkpoint_restore(c).is_err() {
                    return Err(ConvError(
                        "restoring a conversation checkpoint failed".into(),
                    ));
                }
            }
        }
        // KV streaming: the drafter's ring may hold cells past `resume` from a
        // longer turn; the main layers' host copies and slots are always
        // current (every writer writes both), so they need nothing.
        if resume > 0 && reread_to.is_none() {
            engine.restore_draft(resume)?;
        }
        let read_from = if reread_to.is_some() { 0 } else { resume };
        self.cache.limit_reuse(read_from as i64);
        self.pp_next_check = if reread_to.is_some() {
            i64::MAX
        } else {
            resume as i64 + self.options.prompt_cache_every
        };
        Ok(RequestStart {
            resume,
            from_live,
            restored,
            reread_to,
            read_from,
        })
    }

    /// A checkpoint of the state after `ids[..position]`. `Ok` also when
    /// checkpoints are off. An existing checkpoint at the position just
    /// becomes the most recently used.
    pub fn checkpoint_at(
        &mut self,
        engine: &mut dyn SessionEngine,
        ids: &[i32],
        req_imgs: &[ConversationImageKey],
        position: usize,
    ) -> ConvResult<()> {
        if self.options.prompt_cache <= 0 || position < 1 {
            return Ok(());
        }
        if position > ids.len() {
            return Err(ConvError(
                "conversation checkpoint beyond the prompt".into(),
            ));
        }
        if let Some(existing) = self.checks.iter_mut().find(|c| c.ids.len() == position) {
            self.check_clock += 1;
            existing.used = self.check_clock;
            return Ok(());
        }
        let mut c = ConversationCheckpoint {
            ids: ids[..position].to_vec(),
            imgs: images_below(req_imgs, position),
            ..ConversationCheckpoint::default()
        };
        engine.synchronize()?;
        engine.checkpoint_save(&mut c)?;
        self.check_clock += 1;
        c.used = self.check_clock;
        self.checks.push(c);
        while self.checks.len() as i64 > self.options.prompt_cache {
            let stamps: Vec<u64> = self.checks.iter().map(|k| k.used).collect();
            let victim = eviction_victim(&stamps, self.options.prompt_cache);
            self.checks.remove(victim);
        }
        Ok(())
    }

    /// A batched prompt chunk finished and the prompt is read up to `done`:
    /// take the periodic checkpoint when it is due.
    pub fn chunk_done(
        &mut self,
        engine: &mut dyn SessionEngine,
        ids: &[i32],
        req_imgs: &[ConversationImageKey],
        done: usize,
    ) -> ConvResult<()> {
        if self.options.prompt_cache_every > 0 && done as i64 >= self.pp_next_check {
            self.checkpoint_at(engine, ids, req_imgs, done)
                .map_err(|_| ConvError("saving a conversation checkpoint failed".into()))?;
            self.pp_next_check = done as i64 + self.options.prompt_cache_every;
        }
        Ok(())
    }

    /// Bookkeeping after the caller executed one [`PromptAction`] of the
    /// request's prompt plan: the periodic checkpoint after a batched chunk,
    /// and the turn/root checkpoint when the action ends its segment.
    // Used by the Original-path prompt driver (the plan type is crate-private).
    #[allow(dead_code)]
    pub(crate) fn after_prompt_action(
        &mut self,
        engine: &mut dyn SessionEngine,
        ids: &[i32],
        req_imgs: &[ConversationImageKey],
        action: &PromptAction,
    ) -> ConvResult<()> {
        let end = action.first + action.count;
        if matches!(action.path, PromptPath::Batched { .. }) {
            self.chunk_done(engine, ids, req_imgs, end)?;
        }
        if action.checkpoint_after {
            self.checkpoint_at(engine, ids, req_imgs, end)
                .map_err(|_| ConvError("saving a conversation checkpoint failed".into()))?;
        }
        Ok(())
    }

    /// The request is over. `consumed` is what the session now holds: the
    /// prompt read so far, then every committed token. A request stopped
    /// while reading the prompt leaves the session between two chunks, with
    /// nothing to continue from (the checkpoints taken meanwhile are good).
    pub fn finish_request(
        &mut self,
        consumed: Vec<i32>,
        req_imgs: &[ConversationImageKey],
        cancelled: bool,
    ) {
        if !cancelled {
            self.live_imgs = images_below(req_imgs, consumed.len());
            self.live = consumed;
            self.live_ok = self.options.prompt_cache > 0;
        }
    }
}
