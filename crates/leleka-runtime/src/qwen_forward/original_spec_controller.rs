//! Original generate.cpp serve verification loop. The engine adapter owns all
//! actual target/draft capabilities; scheduling metadata never certifies math.
use super::contract::{Error,Result};
use std::rc::Rc;
use super::original_spec_draft::{DraftBatch,DraftPreparation,OriginalDraftEngine};
use super::original_spec_adaptive::{AdaptiveConfig,AdaptivePolicy,Choice,DraftPlan,Offer,Origin,SpecStats};
use super::original_spec_policy::{DraftPolicy,MAX_T};
use super::original_spec_suffix::SuffixDrafter;
use super::token_memo::PrefixMemo;

/// `LELEKA_SPEC_TRACE`: one `DBG spec-trace` line per timed round (width, source, accepted, round ms, the policy's expectation).
pub(crate) fn trace_enabled()->bool {
    static ON:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ON.get_or_init(||std::env::var("LELEKA_SPEC_TRACE").is_ok_and(|v|!v.is_empty()&&v!="0"))
}
/// `LELEKA_SPEC_STATS`: one `DBG spec-stats` line per request (rounds, tokens per round, T and accepted histograms, ms per T).
pub(crate) fn stats_enabled()->bool {
    static ON:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ON.get_or_init(||std::env::var("LELEKA_SPEC_STATS").is_ok_and(|v|!v.is_empty()&&v!="0"))
}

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
    /// Take back the physical effects of a window that was drained without a commit (and whose checkpoints were restored), so that
    /// `verify` accepts the same position again. Nothing outstanding is not an error. Only the NaN guard's retry calls it.
    fn discard_window(&mut self)->Result<()>;
    /// Starts host adaptive work beside commit/draft at actual completed-round
    /// cadence. Return a real pending owner even for an empty/no-work round.
    type AdaptiveWork;
    fn begin_adaptation(&mut self,next_round:u64)->Result<Self::AdaptiveWork>;
    fn join_adaptation(&mut self,work:Self::AdaptiveWork)->Result<()>;
    fn wait_commit(&mut self)->Result<()>;
}

/// Upstream's NaN guard with self-healing (`STRATA_NAN_GUARD`, f332a855 / 894f133b): how many times a verify window whose logits or stage
/// outputs are not finite (`Error::NonFinite`) is run again from its round's checkpoint before the request fails. Upstream ends the request
/// and lets its gateway send it again from token 0; here the window itself is repeated, which costs one window and keeps the request.
/// `LELEKA_ORIGINAL_SERVE_NAN_GUARD=on|off` (a profile `engine_env` key), `..._NAN_GUARD_RETRIES=N` (default 2),
/// `..._NAN_INJECT=n[xK]` (debug: the n-th checked window reads as non-finite K times, default 1, to exercise the path).
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(crate) struct NanGuard {pub(crate) retries:u32,inject_at:u64,inject_times:u32}
impl NanGuard {
    /// Whether an unset switch means on. Off until the replay with the guard on showed no change of normal output.
    pub(crate) const DEFAULT_ON:bool=false;
    pub(crate) const DEFAULT_RETRIES:u32=2;
    pub(crate) const fn off()->Self {Self{retries:0,inject_at:0,inject_times:0}}
    pub(crate) const fn with_retries(retries:u32)->Self {Self{retries,inject_at:0,inject_times:0}}
    /// The injection (tests and the live proof): the `at`-th checked window fails `times` times in a row.
    pub(crate) const fn with_injection(mut self,at:u64,times:u32)->Self {self.inject_at=at;self.inject_times=times;self}
    /// From the three values; a malformed one is refused with its name (a guard that silently differs from what the operator wrote is worse than none).
    pub(crate) fn parse(switch:Option<&str>,retries:Option<&str>,inject:Option<&str>)->std::result::Result<Self,String> {
        let on=match switch.map(|v|v.trim().to_ascii_lowercase()).as_deref() {
            None|Some("")=>Self::DEFAULT_ON,
            Some("on"|"1"|"yes"|"true")=>true,
            Some("off"|"0"|"no"|"false")=>false,
            Some(other)=>return Err(format!("LELEKA_ORIGINAL_SERVE_NAN_GUARD={other}: expected on or off")),
        };
        let retries=match retries.map(str::trim).filter(|v|!v.is_empty()) {
            None=>Self::DEFAULT_RETRIES,
            Some(v)=>v.parse::<u32>().ok().filter(|&n|n<=8).ok_or_else(||format!("LELEKA_ORIGINAL_SERVE_NAN_GUARD_RETRIES={v}: expected 0..=8"))?,
        };
        let mut guard=if on {Self::with_retries(retries)} else {Self::off()};
        if let Some(v)=inject.map(str::trim).filter(|v|!v.is_empty()) {
            let (at,times)=match v.split_once('x') {Some((a,k))=>(a,k),None=>(v,"1")};
            let bad=||format!("LELEKA_ORIGINAL_SERVE_NAN_INJECT={v}: expected n or nxK");
            let (at,times)=(at.parse::<u64>().ok().filter(|&n|n>0).ok_or_else(bad)?,times.parse::<u32>().ok().filter(|&n|n>0).ok_or_else(bad)?);
            guard=guard.with_injection(at,times);
        }
        Ok(guard)
    }
    /// Read once per stack from the process environment; a malformed value is reported and the guard stays at its default.
    pub(crate) fn from_environment()->Self {
        let get=|k:&str|std::env::var(k).ok();
        Self::parse(get("LELEKA_ORIGINAL_SERVE_NAN_GUARD").as_deref(),get("LELEKA_ORIGINAL_SERVE_NAN_GUARD_RETRIES").as_deref(),get("LELEKA_ORIGINAL_SERVE_NAN_INJECT").as_deref())
            .unwrap_or_else(|why|{eprintln!("leleka-serve nan-guard: {why}; the guard keeps its default");if Self::DEFAULT_ON {Self::with_retries(Self::DEFAULT_RETRIES)} else {Self::off()}})
    }
    /// The injected failure applies to window number `window` (1-based, per controller) on attempt `attempt` (0-based).
    fn injects(&self,window:u64,attempt:u32)->bool {self.retries>0&&self.inject_at==window&&attempt<self.inject_times}
}
pub(crate) struct SpecConfig {
    max_t:usize,mtp_t:usize,max_context:i64,vocabulary:u32,
    suffix_min_match:usize,coupled:bool,
    /// `LELEKA_SPEC_ADAPTIVE`: the adaptive window policy replaces the fixed `mtp_t` / min_p / DraftPolicy choice.
    adaptive:Option<AdaptiveConfig>,
    /// See [`NanGuard`]; off unless the caller asks (the controller's own tests rely on the first failure aborting).
    nan_guard:NanGuard,
}
impl SpecConfig {
    pub(crate) fn new(max_t:usize,mtp_max_t:usize,max_context:i64,vocabulary:u32,suffix_min_match:usize,coupled:bool)->Result<Self> {
        if !(1..=MAX_T).contains(&max_t)||max_context<1||max_context>crate::qwen_forward::contract::serving_cells() as i64||vocabulary==0||vocabulary>262144 {return Err(Error::InvalidDimension);}
        // Original --mtp-max-t<=0 means S; public usize zero carries that case.
        let mtp_t=if mtp_max_t==0 {max_t} else {mtp_max_t.min(max_t)};
        Ok(Self{max_t,mtp_t,max_context,vocabulary,suffix_min_match,coupled,adaptive:None,nan_guard:NanGuard::off()})
    }
    pub(crate) fn with_nan_guard(mut self,guard:NanGuard)->Self {self.nan_guard=guard;self}
    /// Select the adaptive window policy (`max_t` is the widest verify window, `mtp_t - 1` the longest MTP chain).
    pub(crate) fn with_adaptive(mut self,adaptive:Option<AdaptiveConfig>)->Self {
        self.adaptive=adaptive.map(|mut a|{a.max_t=a.max_t.min(self.max_t);a.max_drafts=a.max_drafts.min(self.mtp_t.saturating_sub(1)).min(a.max_t.saturating_sub(1));a});
        self
    }
}
struct Request {
    consumed:Vec<i32>,input:i32,position:i64,first_window:bool,
    produced:usize,max_new:usize,min_p:f32,eos:Vec<i32>,drafts:DraftBatch,
    pending_draft:bool,finished:bool,
    /// The part of `consumed` the draft stage already range-checked (`consumed` only grows within a request; see `token_memo`).
    vetted:PrefixMemo,
}
pub(crate) struct OriginalSpecController {
    config:SpecConfig,policy:DraftPolicy,suffix:SuffixDrafter,request:Option<Request>,rounds:u64,failed:bool,owner:Rc<()>,
    /// Draft the window after the LAST round too (generate.cpp skips it on EOS/length), so the draft ring stands at the session's
    /// position when the request ends and a checkpoint of both can be taken there. Off unless the caller asks, per request.
    final_draft:bool,
    adaptive:Option<AdaptivePolicy>,plan:Option<DraftPlan>,stats:SpecStats,
    /// The last draft stage ran a chain shortened by the context's end: the next stage restores the full chain in the engine's plan.
    chain_clamped:bool,
    /// Verify windows checked by the NaN guard so far (the injection counts them).
    windows_checked:u64,
}
/// Holds the authentic complete verification receipt until MTP catch-up has
/// consumed all T residuals. It cannot be cloned or used as a state checkpoint.
/// The caller emits only tokens() AFTER verify_commit returned successfully.
pub(crate) struct CommittedRound<V,A> {
    verified:V,outputs:[i32;MAX_T],emitted:usize,t:usize,accepted:usize,
    position:i64,from_lookup:bool,matched:usize,timed:bool,eos:bool,choice:Option<Choice>,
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
        super::original_serve_profile::add("round.T",t as f64);
        super::original_serve_profile::add("round.acc",accepted as f64);
        if lookup {super::original_serve_profile::add("round.lookupT",t as f64);}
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
                let r=self.request.as_mut().ok_or(Error::IdentityMismatch)?;
                if let Some(e)=round.bookkeeping_error {Err(e.into())}
                else if r.finished&&!self.final_draft {Ok(None)}
                else {
                    // the chain of this round: the request's (`mtp_t - 1` drafts down to `min_p`) or the adaptive plan
                    let (chain,floor)=match self.plan {Some(p)=>(p.max_drafts,p.min_p),None=>(self.config.mtp_t-1,r.min_p)};
                    // Draft j writes its K/V at the cell p+a+j, and cells end at `max_context`: near the context's end the
                    // round drafts only the cells that exist (upstream `max_steps = min(.., max_cells - (p + a))`, mtp.cpp).
                    // Draft 0 always fits: the window's rows did, and a < t.
                    let cell=round.position.saturating_add(round.accepted as i64);
                    let room=usize::try_from(self.config.max_context.saturating_sub(cell)).unwrap_or(0).max(1);
                    let clamped=chain>room;
                    let chain=chain.min(room);
                    // A fixed chain never needed a plan; a clamped one does (and restores the full chain on the next round).
                    let planned=if self.plan.is_some()||clamped||self.chain_clamped {engine.set_draft_plan(chain,floor)} else {Ok(())};
                    self.chain_clamped=clamped;
                    let preparation=DraftPreparation::new(self.config.max_t,chain,self.config.vocabulary);
                    match (planned,preparation) {
                        (Err(e),_)|(_,Err(e))=>Err(e.into()),
                        (Ok(()),Ok(preparation))=>preparation.after_verified(engine,&round.verified,round.position,round.accepted,
                            &round.outputs[..round.t],&r.consumed,&mut r.vetted,floor,self.config.coupled).map(Some).map_err(Into::into),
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
                let drafts_after=next.as_ref().map_or(0,|b|b.produced());
                if let Some(batch)=next {r.drafts=batch;}
                r.pending_draft=false;
                let ms=round_ms();
                if round.timed&&!round.eos {
                    match (self.adaptive.as_mut(),round.choice.as_ref()) {
                        (Some(pol),Some(c))=>{
                            pol.observe(c,round.accepted,ms,drafts_after);
                            self.plan=Some(pol.draft_plan());
                            if trace_enabled() {
                                let plan=self.plan.unwrap_or(DraftPlan{max_drafts:0,min_p:0.0});
                                eprintln!("DBG spec-trace r={} t={} src={:?} acc={} ms={:.2} E={:.2} rate={:.4} explored={} drafts={} next_plan={}/{:.2} bar={:.3} slope={:.2}",
                                    round.round_number,round.t,c.origin,round.accepted,ms,c.expected,c.rate,c.explored as u8,drafts_after,plan.max_drafts,plan.min_p,pol.bar(),pol.row_slope_ms());
                            }
                        }
                        _=>{
                            if self.adaptive.is_none() {
                                if let Err(e)=self.policy.observe(round.from_lookup,round.t,round.accepted,round.matched,ms) {r.finished=true;return Err(e.into());}
                            }
                            if trace_enabled() {
                                eprintln!("DBG spec-trace r={} t={} src={} acc={} ms={:.2} drafts={}",round.round_number,round.t,if round.from_lookup {"Lookup"} else {"Mtp"},round.accepted,ms,drafts_after);
                            }
                        }
                    }
                    self.stats.record(round.t,round.accepted,round.from_lookup,round.choice.is_some_and(|c|c.explored),ms);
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

#[cfg(test)]
mod tests;
