//! Moved out of the parent module by STRA-338: impl OriginalSpecController.

#[allow(unused_imports)]
use super::*;

impl OriginalSpecController {
    /// Conservative preallocation ledger for Root before construction. Actual
    /// allocator capacities are checked by host_bytes() before publication.
    pub(crate) fn planned_host_bytes(config:&SpecConfig,prompt_len:usize,max_new:usize,eos_count:usize)->Result<usize> {
        if prompt_len==0||prompt_len>config.max_context as usize {return Err(Error::InvalidDimension);}
        let h=(config.max_context as usize).checked_add(4096).ok_or(Error::Overflow)?;
        let table=h.checked_mul(2).and_then(usize::checked_next_power_of_two).ok_or(Error::Overflow)?;
        let history=prompt_len.checked_add(max_new).and_then(|n|n.checked_add(config.max_t)).ok_or(Error::Overflow)?
            .min(config.max_context as usize+MAX_T);
        table.checked_mul(32).and_then(|n|n.checked_add(h.checked_mul(4)?))
            .and_then(|n|n.checked_add(history.checked_mul(4)?))
            .and_then(|n|n.checked_add(eos_count.checked_mul(4)?))
            .and_then(|n|n.checked_add(std::mem::size_of::<Self>()+256)).ok_or(Error::Overflow)
    }
    pub(crate) fn new(config:SpecConfig)->Result<Self> {
        let cap=(config.max_context as usize).checked_add(4096).ok_or(Error::Overflow)?;
        let suffix=SuffixDrafter::new(config.suffix_min_match.max(1),64,cap)?;
        let policy=DraftPolicy::new(config.max_t,0.03)?;
        let adaptive=config.adaptive.map(AdaptivePolicy::new);
        Ok(Self{config,policy,suffix,request:None,rounds:0,failed:false,owner:Rc::new(()),final_draft:false,adaptive,plan:None,stats:SpecStats::default(),chain_clamped:false,windows_checked:0})
    }
    /// See `final_draft`; set before `begin_request`.
    pub(crate) fn set_final_draft(&mut self,on:bool) {self.final_draft=on;}
    /// Policy and adaptive round cadence survive requests, exactly like serve.
    /// Prompt suffix/history is reset for each request, including resumed ones.
    /// Root reads the prompt only through n-2; row n-1 is first verify input.
    pub(crate) fn begin_request(&mut self,prompt:&[i32],max_new:usize,min_p:f32,eos_ids:&[i32])->Result<()> {
        if self.failed {return Err(Error::IdentityMismatch);}
        if self.request.as_ref().is_some_and(|r|!r.finished||r.pending_draft) {return Err(Error::IdentityMismatch);}
        if prompt.is_empty()||prompt.len()>self.config.max_context as usize||!min_p.is_finite() {return Err(Error::InvalidDimension);}
        let valid=|v:i32|v>=0&&(v as u32)<self.config.vocabulary;
        if prompt.iter().chain(eos_ids).any(|&v|!valid(v)) {return Err(Error::InvalidToken);}
        // Precharge all append capacity BEFORE actual inference. Original
        // reserves n+max_new+S; max-context+S also bounds accepted overshoot.
        let cap=prompt.len().checked_add(max_new).and_then(|n|n.checked_add(self.config.max_t)).ok_or(Error::Overflow)?
            .min((self.config.max_context as usize).checked_add(MAX_T).ok_or(Error::Overflow)?);
        let mut consumed=Vec::new();consumed.try_reserve_exact(cap).map_err(|_|Error::InputAllocation)?;
        consumed.extend_from_slice(&prompt[..prompt.len()-1]);
        let mut eos=Vec::new();eos.try_reserve_exact(eos_ids.len()).map_err(|_|Error::InputAllocation)?;eos.extend_from_slice(eos_ids);
        // Reserve/admit before resetting the previous suffix state.
        self.suffix.reserve_reset(prompt.len())?;
        self.suffix.reset();if self.config.suffix_min_match>0 {self.suffix.append(prompt)?;}
        self.plan=None;
        if let Some(pol)=self.adaptive.as_mut() {
            pol.begin_request(min_p);
            self.plan=Some(pol.draft_plan());
        }
        self.request=Some(Request{consumed,input:prompt[prompt.len()-1],position:prompt.len() as i64-1,
            first_window:true,produced:0,max_new,min_p,eos,drafts:DraftBatch::empty(),pending_draft:false,finished:max_new==0,vetted:PrefixMemo::new()});
        Ok(())
    }
    pub(crate) fn host_bytes(&self)->Result<usize> {
        let mut bytes=self.suffix.metadata_bytes()?.checked_add(std::mem::size_of::<Self>()+64).ok_or(Error::Overflow)?;
        if let Some(r)=&self.request {
            bytes=bytes.checked_add(r.consumed.capacity().checked_mul(4).ok_or(Error::Overflow)?).ok_or(Error::Overflow)?;
            bytes=bytes.checked_add(r.eos.capacity().checked_mul(4).ok_or(Error::Overflow)?).ok_or(Error::Overflow)?;
        }Ok(bytes)
    }
    pub(crate) fn consumed(&self)->Result<&[i32]> {Ok(&self.request.as_ref().ok_or(Error::IdentityMismatch)?.consumed)}
    pub(crate) fn finished(&self)->bool {self.request.as_ref().is_none_or(|r|r.finished)}
    pub(crate) fn policy(&self)->&DraftPolicy {&self.policy}
    pub(crate) fn adaptive(&self)->Option<&AdaptivePolicy> {self.adaptive.as_ref()}
    /// The round counters since the last call (per request in the serve loop), for every window policy.
    pub(crate) fn take_stats(&mut self)->SpecStats {std::mem::take(&mut self.stats)}
    pub(crate) fn is_failed(&self)->bool {self.failed}

    pub(super) fn abort<E:OriginalSpecEngine>(&mut self,engine:&mut E,target:&E::TargetCheckpoint,draft:&E::DraftCheckpoint,primary:SpecError)->SpecError {
        // Always attempt BOTH. Actual adapters fence poison and retain unknown
        // completion even if the callback primary remains the returned error.
        let target_restore=engine.restore_target(target);let draft_restore=engine.restore_draft(draft);
        self.failed|=target_restore.is_err()||draft_restore.is_err();
        if let Some(r)=self.request.as_mut() {r.finished=true;}primary
    }
    pub(crate) fn verify_commit<E:OriginalSpecEngine>(&mut self,engine:&mut E,mut cancel:impl FnMut()->bool)->SpecResult<Option<CommittedRound<E::Verified,E::AdaptiveWork>>> {
        if self.failed {return Err(Error::IdentityMismatch.into());}
        let r=self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        if r.finished {return Ok(None);}if r.pending_draft {return Err(Error::IdentityMismatch.into());}
        if cancel() {return Err(SpecError::Cancelled);}
        engine.validate_current(&r.consumed,r.input,r.position)?;
        let mut t=self.config.mtp_t;
        if r.min_p>0.0 {t=1;while t<self.config.mtp_t&&r.drafts.probabilities()[t-1]>=r.min_p {t+=1;}}
        if r.first_window {t=1;}
        let mut suffix_tokens=[0;MAX_T];let(mut lookup,mut matched)=(false,0);
        let mut choice=None;
        if let Some(pol)=self.adaptive.as_mut() {
            // Adaptive window: every offered row (MTP chain up to its plan, suffix continuation of any agreement) is a
            // candidate; the policy verifies the prefix with the best expected tokens per ms.
            t=1;
            if !r.first_window {
                let (mut k,mut agrees)=(0,false);
                if self.config.suffix_min_match>0 {
                    k=self.suffix.propose(&mut suffix_tokens[..self.config.max_t-1]);matched=self.suffix.last_match();
                    agrees=k>0&&r.drafts.produced()>0&&suffix_tokens[0]==r.drafts.ids()[0];
                }
                let n=r.drafts.produced().min(self.config.max_t-1);
                let c=pol.choose(&Offer{mtp_probs:&r.drafts.probabilities()[..n],suffix_k:k,suffix_match:matched,suffix_agrees:agrees});
                t=c.t;lookup=c.origin==Origin::Suffix&&t>1;choice=Some(c);
            }
        } else if self.config.suffix_min_match>0&&!r.first_window {
            let k=self.suffix.propose(&mut suffix_tokens[..self.config.max_t-1]);matched=self.suffix.last_match();
            if k>0&&suffix_tokens[0]==r.drafts.ids()[0] {
                let pick=self.policy.choose(t,k,matched);if pick.lookup {t=pick.t;lookup=true;}
            }
        }
        let r=self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        let p=r.position;
        // Rows p .. p+t-1 each need a cell: past `max_context` there is none. Upstream 41cf05a0 (`e85567b6`, generate.cpp
        // `room`): near the context's end the window takes only the rows that fit (the admission checked the prompt, `max_new`
        // and 8 cells of margin, which a full window of up to 8 rows can overrun). No room at all ends the request as length.
        let room=self.config.max_context.checked_sub(p).ok_or(Error::Overflow)?;
        if room<1 {
            self.request.as_mut().ok_or(Error::IdentityMismatch)?.finished=true;return Ok(None);
        }
        if (t as i64)>room {
            // A shrunk window is not the policy's offer: its observation would teach the wrong width.
            t=room as usize;choice=None;if t==1 {lookup=false;}
        }
        if r.consumed.len().checked_add(t).ok_or(Error::Overflow)?>r.consumed.capacity() {return Err(Error::InputAllocation.into());}
        if self.config.suffix_min_match>0 {self.suffix.reserve_append(t)?;}
        let mut inputs=[0;MAX_T];inputs[0]=r.input;
        for i in 1..t {inputs[i]=if lookup {suffix_tokens[i-1]} else {r.drafts.ids()[i-1]};}
        let next_round=self.rounds.checked_add(1).ok_or(Error::Overflow)?;
        let target=engine.checkpoint_target()?;let draft=engine.checkpoint_draft()?;
        // NaN guard (upstream STRATA_NAN_GUARD, f332a855 / 894f133b): a window whose logits or stage outputs are not finite is run again from
        // this round's checkpoints instead of failing the request. Nothing of the window is committed or emitted before it passed, and the
        // restore is the one `abort` does. Off: the first failure aborts, exactly as before.
        let guard=self.config.nan_guard;
        self.windows_checked=self.windows_checked.saturating_add(1);
        let mut attempt=0u32;
        let mut verified=loop {
            let prepared=(||{engine.apply_pending()?;engine.verify(p,&inputs[..t],&r.consumed)})();
            let judged=match prepared {
                Err(e)=>Err((e,None)),
                Ok(v)=>{
                    let admission=(|| {
                        engine.validate_verified(&v,p,&inputs[..t])?;
                        let out=engine.outputs(&v);
                        if out.len()!=t {return Err(Error::IdentityMismatch);}
                        if out.iter().any(|&x|x<0||x as u32>=self.config.vocabulary) {return Err(Error::InvalidToken);}Ok(())
                    })();
                    match admission {
                        Err(e)=>Err((e,Some(v))),
                        // the debug injection of upstream's STRATA_NAN_INJECT: the n-th checked window (first `times` attempts) reads as non-finite
                        Ok(())=>if guard.injects(self.windows_checked,attempt) {Err((Error::NonFinite,Some(v)))} else {Ok(v)},
                    }
                }
            };
            match judged {
                Ok(v)=>break v,
                Err((e,leftover))=>{
                    if let Some(v)=leftover {let _=engine.drain_verified(v);}
                    let what=format!("position {p}, {t} rows, attempt {} of {}: {e:?}",attempt+1,guard.retries);
                    if guard.retries>attempt&&matches!(e,Error::NonFinite)&&!cancel() {
                        // The window ran on the device and nothing was committed: restoring the checkpoints puts the lineage back, taking the
                        // window back lets the verifier stage the same rows again (a completed, uncommitted window refuses the next one).
                        let restored=(engine.restore_target(&target),engine.restore_draft(&draft));
                        let taken_back=if restored.0.is_ok()&&restored.1.is_ok() {engine.discard_window()} else {Ok(())};
                        if restored.0.is_ok()&&restored.1.is_ok()&&taken_back.is_ok() {
                            attempt+=1;
                            eprintln!("leleka-serve nan-guard: a non-finite window ({what}); the round restarts from its checkpoint");
                            continue;
                        }
                        // the checkpoint could not be restored or the window not taken back: the state is unknown, nothing to retry on
                        self.failed=true;
                        if let Some(rq)=self.request.as_mut() {rq.finished=true;}
                        leleka_memory::telemetry::nan_guard_unhealed(&format!("{what}; the round could not be undone"));
                        eprintln!("leleka-serve nan-guard: a non-finite window ({what}) and the round could not be undone (restore target {:?}, restore draft {:?}, take back {:?})",restored.0,restored.1,taken_back);
                        return Err(e.into());
                    }
                    if guard.retries>0&&matches!(e,Error::NonFinite) {
                        leleka_memory::telemetry::nan_guard_unhealed(&what);
                        eprintln!("leleka-serve nan-guard: a non-finite window ({what}) was not healed; the request fails");
                    }
                    return Err(self.abort(engine,&target,&draft,e.into()));
                }
            }
        };
        if attempt>0 {
            self.stats.healed+=1;
            leleka_memory::telemetry::nan_guard_healed(&format!("position {p}, {t} rows, after {attempt} restart(s)"));
            eprintln!("leleka-serve nan-guard: healed the window at position {p} ({t} rows) after {attempt} restart(s)");
        }
        if cancel() {let _=engine.drain_verified(verified);return Err(self.abort(engine,&target,&draft,SpecError::Cancelled));}
        let mut outputs=[0;MAX_T];outputs[..t].copy_from_slice(engine.outputs(&verified));
        let mut accepted=0;while accepted<t-1&&inputs[accepted+1]==outputs[accepted] {accepted+=1;}
        let next=p.checked_add(accepted as i64+1).ok_or(Error::Overflow)?;
        super::super::original_serve_profile::add("round.T",t as f64);
        super::super::original_serve_profile::add("round.acc",accepted as f64);
        if lookup {super::super::original_serve_profile::add("round.lookupT",t as f64);}
        let work=match engine.begin_adaptation(next_round) {
            Ok(v)=>v,Err(e)=>{let _=engine.drain_verified(verified);return Err(self.abort(engine,&target,&draft,e.into()));}
        };
        if let Err(e)=engine.commit_verified(&mut verified,accepted+1) {
            let _=engine.join_adaptation(work);let _=engine.drain_verified(verified);
            return Err(self.abort(engine,&target,&draft,e.into()));
        }
        // Actual prefix commit is now authoritative. Adaptation remains beside
        // draft via a receipt owned by the engine; finish_round joins it. No
        // borrowed stack worker or unobserved async boolean cert is retained.
        let r=self.request.as_mut().ok_or(Error::IdentityMismatch)?;
        let timed=!r.first_window;
        r.consumed.extend_from_slice(&inputs[..accepted+1]);r.first_window=false;
        let mut emitted=0;let mut eos=false;
        while emitted<=accepted&&r.produced<r.max_new&&!eos {
            eos=r.eos.contains(&outputs[emitted]);emitted+=1;r.produced+=1;
        }
        let bookkeeping_error=if self.config.suffix_min_match>0 {self.suffix.append(&outputs[..emitted]).err()} else {None};
        r.input=outputs[accepted];r.position=next;r.pending_draft=true;r.finished=eos||r.produced>=r.max_new;
        self.rounds=next_round;
        // Store the actual pending adaptive owner with the committed receipt.
        Ok(Some(CommittedRound{verified,outputs,emitted,t,accepted,position:p,from_lookup:lookup,matched,timed,eos,choice,
            next_position:next,round_number:next_round,work:Some(work),owner:Rc::clone(&self.owner),bookkeeping_error}))
    }
}
