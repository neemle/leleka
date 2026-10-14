//! Original generate.cpp serve verification loop. The engine adapter owns all
//! actual target/draft capabilities; scheduling metadata never certifies math.
use super::contract::{Error,Result};
use std::rc::Rc;
use super::original_spec_draft::{DraftBatch,DraftPreparation,OriginalDraftEngine};
use super::original_spec_policy::{DraftPolicy,MAX_T};
use super::original_spec_suffix::SuffixDrafter;

#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(crate) enum SpecError {Cancelled,Forward(Error)}
impl From<Error> for SpecError {fn from(e:Error)->Self {Self::Forward(e)}}
type SpecResult<T>=std::result::Result<T,SpecError>;

/// Root's sole actual session/executor implementation supplies these receipts.
/// No implementation accepts arbitrary floats/position-only checkpoints.
/// Verification must process every actual row/head/state and preserve row T's
/// real residual even when that suffix is rejected; commit keeps exactly n
/// input rows. A sampled pick is verified by equality, exactly like a greedy
/// pick: the sampler owns the real Philox/penalty chain (not this controller).
pub(crate) trait OriginalSpecEngine:OriginalDraftEngine<Self::Verified> {
    type Verified;
    type TargetCheckpoint;
    type DraftCheckpoint;
    fn validate_current(&self,consumed:&[i32],input:i32,position:i64)->Result<()>;
    fn checkpoint_target(&self)->Result<Self::TargetCheckpoint>;
    fn checkpoint_draft(&self)->Result<Self::DraftCheckpoint>;
    fn restore_target(&mut self,checkpoint:&Self::TargetCheckpoint)->Result<()>;
    fn restore_draft(&mut self,checkpoint:&Self::DraftCheckpoint)->Result<()>;
    /// Applies genuinely completed adaptive transfers before verification;
    /// does not infer residency from pending copy submission.
    fn apply_pending(&mut self)->Result<()>;
    /// Stages literal per-row penalty histories, then all actual verify rows.
    fn verify(&mut self,position:i64,inputs:&[i32],consumed:&[i32])->Result<Self::Verified>;
    fn validate_verified(&self,verified:&Self::Verified,position:i64,inputs:&[i32])->Result<()>;
    fn outputs<'a>(&self,verified:&'a Self::Verified)->&'a[i32];
    /// Real verified-prefix replay/publication; no position-only truncation.
    fn commit_verified(&mut self,verified:&mut Self::Verified,input_rows:usize)->Result<()>;
    fn drain_verified(&mut self,verified:Self::Verified)->Result<()>;
    /// Starts host adaptive work beside commit/draft at actual completed-round
    /// cadence. Return a real pending owner even for an empty/no-work round.
    type AdaptiveWork;
    fn begin_adaptation(&mut self,next_round:u64)->Result<Self::AdaptiveWork>;
    fn join_adaptation(&mut self,work:Self::AdaptiveWork)->Result<()>;
    fn wait_commit(&mut self)->Result<()>;
}

pub(crate) struct SpecConfig {
    max_t:usize,mtp_t:usize,max_context:i64,vocabulary:u32,
    suffix_min_match:usize,coupled:bool,
}
impl SpecConfig {
    pub(crate) fn new(max_t:usize,mtp_max_t:usize,max_context:i64,vocabulary:u32,suffix_min_match:usize,coupled:bool)->Result<Self> {
        if !(1..=MAX_T).contains(&max_t)||max_context<1||max_context>crate::qwen_forward::contract::serving_cells() as i64||vocabulary==0||vocabulary>262144 {return Err(Error::InvalidDimension);}
        // Original --mtp-max-t<=0 means S; public usize zero carries that case.
        let mtp_t=if mtp_max_t==0 {max_t} else {mtp_max_t.min(max_t)};
        Ok(Self{max_t,mtp_t,max_context,vocabulary,suffix_min_match,coupled})
    }
}
struct Request {
    consumed:Vec<i32>,input:i32,position:i64,first_window:bool,
    produced:usize,max_new:usize,min_p:f32,eos:Vec<i32>,drafts:DraftBatch,
    pending_draft:bool,finished:bool,
}
pub(crate) struct OriginalSpecController {
    config:SpecConfig,policy:DraftPolicy,suffix:SuffixDrafter,request:Option<Request>,rounds:u64,failed:bool,owner:Rc<()>,
}
/// Holds the authentic complete verification receipt until MTP catch-up has
/// consumed all T residuals. It cannot be cloned or used as a state checkpoint.
/// The caller emits only tokens() AFTER verify_commit returned successfully.
pub(crate) struct CommittedRound<V,A> {
    verified:V,outputs:[i32;MAX_T],emitted:usize,t:usize,accepted:usize,
    position:i64,from_lookup:bool,matched:usize,timed:bool,eos:bool,
    next_position:i64,round_number:u64,work:Option<A>,owner:Rc<()>,bookkeeping_error:Option<Error>,
}
impl<V,A> CommittedRound<V,A> {
    pub(crate) fn tokens(&self)->&[i32] {&self.outputs[..self.emitted]}
    pub(crate) fn offered(&self)->usize {self.t-1}
    pub(crate) fn accepted(&self)->usize {self.accepted}
    pub(crate) fn committed_input_rows(&self)->usize {self.accepted+1}
    pub(crate) fn used_lookup(&self)->bool {self.from_lookup}
    pub(crate) fn stopped_on_eos(&self)->bool {self.eos}
    pub(crate) fn position(&self)->i64 {self.position}
}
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
        Ok(Self{config,policy,suffix,request:None,rounds:0,failed:false,owner:Rc::new(())})
    }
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
        self.request=Some(Request{consumed,input:prompt[prompt.len()-1],position:prompt.len() as i64-1,
            first_window:true,produced:0,max_new,min_p,eos,drafts:DraftBatch::empty(),pending_draft:false,finished:max_new==0});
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
    pub(crate) fn is_failed(&self)->bool {self.failed}

    fn abort<E:OriginalSpecEngine>(&mut self,engine:&mut E,target:&E::TargetCheckpoint,draft:&E::DraftCheckpoint,primary:SpecError)->SpecError {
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
        if self.config.suffix_min_match>0&&!r.first_window {
            let k=self.suffix.propose(&mut suffix_tokens[..self.config.max_t-1]);matched=self.suffix.last_match();
            if k>0&&suffix_tokens[0]==r.drafts.ids()[0] {
                let pick=self.policy.choose(t,k,matched);if pick.lookup {t=pick.t;lookup=true;}
            }
        }
        let r=self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        let p=r.position;
        if p.checked_add(t as i64).ok_or(Error::Overflow)?>self.config.max_context {
            // Original serve breaks its loop as length; it never silently
            // shrinks the configured verify window to fit remaining context.
            self.request.as_mut().ok_or(Error::IdentityMismatch)?.finished=true;return Ok(None);
        }
        if r.consumed.len().checked_add(t).ok_or(Error::Overflow)?>r.consumed.capacity() {return Err(Error::InputAllocation.into());}
        if self.config.suffix_min_match>0 {self.suffix.reserve_append(t)?;}
        let mut inputs=[0;MAX_T];inputs[0]=r.input;
        for i in 1..t {inputs[i]=if lookup {suffix_tokens[i-1]} else {r.drafts.ids()[i-1]};}
        let next_round=self.rounds.checked_add(1).ok_or(Error::Overflow)?;
        let target=engine.checkpoint_target()?;let draft=engine.checkpoint_draft()?;
        let prepare=(||{engine.apply_pending()?;engine.verify(p,&inputs[..t],&r.consumed)})();
        let mut verified=match prepare {Ok(v)=>v,Err(e)=>return Err(self.abort(engine,&target,&draft,e.into()))};
        let admission=(|| {
            engine.validate_verified(&verified,p,&inputs[..t])?;
            let out=engine.outputs(&verified);
            if out.len()!=t {return Err(Error::IdentityMismatch);}
            if out.iter().any(|&v|v<0||v as u32>=self.config.vocabulary) {return Err(Error::InvalidToken);}Ok(())
        })();
        if let Err(e)=admission {let _=engine.drain_verified(verified);return Err(self.abort(engine,&target,&draft,e.into()));}
        if cancel() {let _=engine.drain_verified(verified);return Err(self.abort(engine,&target,&draft,SpecError::Cancelled));}
        let mut outputs=[0;MAX_T];outputs[..t].copy_from_slice(engine.outputs(&verified));
        let mut accepted=0;while accepted<t-1&&inputs[accepted+1]==outputs[accepted] {accepted+=1;}
        let next=p.checked_add(accepted as i64+1).ok_or(Error::Overflow)?;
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
        Ok(Some(CommittedRound{verified,outputs,emitted,t,accepted,position:p,from_lookup:lookup,matched,timed,eos,
            next_position:next,round_number:next_round,work:Some(work),owner:Rc::clone(&self.owner),bookkeeping_error}))
    }
}
impl OriginalSpecController {
    /// Call AFTER the committed tokens have been emitted. Exactly like serve,
    /// EOS/length skip drafting; a later draft error never pretends the already
    /// committed/emitted prefix disappeared. Pending work always joins and the
    /// complete verified owner always drains, including error/cancel paths.
    /// round_ms is measured by Root across verify+commit+emit+draft+adaptive join.
    pub(crate) fn finish_round<E:OriginalSpecEngine>(&mut self,engine:&mut E,
        mut round:CommittedRound<E::Verified,E::AdaptiveWork>,round_ms:impl FnOnce()->f64,
        mut cancel:impl FnMut()->bool)->SpecResult<()> {
        let admission=(|| {
            let r=self.request.as_ref().ok_or(Error::IdentityMismatch)?;
            if !Rc::ptr_eq(&self.owner,&round.owner)||!r.pending_draft||self.rounds!=round.round_number||r.position!=round.next_position||r.input!=round.outputs[round.accepted] {
                return Err(Error::IdentityMismatch);
            }Ok(())
        })();
        // Original serve checks the completed adaptive refill before drafted.
        // Earlier authority/bookkeeping refusals still preserve their primary.
        let draft_stage_admitted=admission.is_ok()&&round.bookkeeping_error.is_none();
        let result:SpecResult<Option<DraftBatch>>=match admission {
            Err(e)=>Err(e.into()),
            Ok(())=> {
                let r=self.request.as_ref().ok_or(Error::IdentityMismatch)?;
                if let Some(e)=round.bookkeeping_error {Err(e.into())}
                else if r.finished {Ok(None)}
                else {
                    let preparation=DraftPreparation::new(self.config.max_t,self.config.mtp_t-1,self.config.vocabulary);
                    match preparation {
                        Err(e)=>Err(e.into()),
                        Ok(preparation)=>preparation.after_verified(engine,&round.verified,round.position,round.accepted,
                            &round.outputs[..round.t],&r.consumed,r.min_p,self.config.coupled).map(Some).map_err(Into::into),
                    }
                }
            }
        };
        let join=match round.work.take() {Some(work)=>engine.join_adaptation(work),None=>Err(Error::IdentityMismatch)};
        let drain=engine.drain_verified(round.verified);
        let result=match (result,join) {
            (_,Err(e)) if draft_stage_admitted=>Err(e.into()),
            (Err(e),_)=>Err(e),
            (Ok(_),Err(e))=>Err(e.into()),
            (Ok(next),Ok(()))=>match drain {Err(e)=>Err(e.into()),Ok(())=>Ok(next)},
        };
        match result {
            Err(e)=> {
                // Commit remains real, but this failed request cannot continue
                // with stale draft logits or an unknown completed source.
                self.failed=true;if let Some(r)=self.request.as_mut() {r.pending_draft=false;r.finished=true;}Err(e)
            }
            Ok(next)=> {
                let r=self.request.as_mut().ok_or(Error::IdentityMismatch)?;
                if let Some(batch)=next {r.drafts=batch;}
                r.pending_draft=false;
                let ms=round_ms();
                if round.timed&&!round.eos {
                    if let Err(e)=self.policy.observe(round.from_lookup,round.t,round.accepted,round.matched,ms) {r.finished=true;return Err(e.into());}
                }
                if cancel() {r.finished=true;return Err(SpecError::Cancelled);}
                Ok(())
            }
        }
    }
    /// Original wait_commit occurs before any session checkpoint/reuse reads.
    pub(crate) fn finish_request<E:OriginalSpecEngine>(&mut self,engine:&mut E)->Result<()> {
        let r=self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        if r.pending_draft {return Err(Error::IdentityMismatch);}
        if let Err(e)=engine.wait_commit() {self.failed=true;return Err(e);}
        self.request.as_mut().ok_or(Error::IdentityMismatch)?.finished=true;Ok(())
    }
}
