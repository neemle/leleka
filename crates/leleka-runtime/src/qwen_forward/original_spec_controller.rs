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
mod tests {
    use super::*;
    use super::super::original_spec_draft::{DraftPick,OriginalFirstDraftEngine};

    const VOCAB:u32=1000;
    /// The fake target model: greedy continuation depends only on the last token.
    fn next(x:i32)->i32 {(x*5+1)%997}
    #[derive(Debug)]
    struct Verif {inputs:Vec<i32>,outputs:Vec<i32>,position:i64}
    #[derive(Default)]
    struct Fake {
        log:Vec<String>,committed:Vec<i32>,fail:Option<(&'static str,Error)>,
        bad_draft:Option<usize>,probs:Vec<f32>,drafted:usize,
        bad_output:Option<(usize,i32)>,cancel_after_verify:bool,
        /// the highest cell a window row or a draft touched (+1), and the chain lengths the controller asked for
        max_end:i64,plans:Vec<(usize,f32)>,
        /// how many times the named failure repeats (0 = once)
        fail_n:u32,
        /// every restore of the target fails (the checkpoint cannot be reached)
        fail_restore_target:bool,
        /// a window completed and nothing was committed for it yet: like the driver's `window_ready`, it refuses the next window until
        /// the commit or `discard_window` takes it back (the live stack answered `InvalidDimension`)
        open:bool,
    }
    impl Fake {
        fn new(prompt_prefix:&[i32])->Self {Self{committed:prompt_prefix.to_vec(),probs:vec![0.9;8],..Default::default()}}
        fn trip(&mut self,op:&'static str)->Result<()> {
            self.log.push(op.to_string());
            if let Some((name,e))=self.fail {if name==op {if self.fail_n>1 {self.fail_n-=1;} else {self.fail=None;}return Err(e);}}
            Ok(())
        }
        fn count(&self,op:&str)->usize {self.log.iter().filter(|l|l.as_str()==op).count()}
        fn pick(&mut self,j:usize,token:i32)->DraftPick {
            self.drafted+=1;
            let t=if self.bad_draft==Some(j) {token+1} else {token};
            DraftPick{token:t,probability:self.probs[j]}
        }
    }
    impl OriginalDraftEngine<Verif> for Fake {
        fn replay_target_kv(&mut self,v:&Verif,p:i64,outputs:&[i32])->Result<()> {
            self.trip("replay")?;assert_eq!(v.position,p);assert_eq!(v.outputs,outputs);Ok(())
        }
        fn set_draft_plan(&mut self,max_drafts:usize,min_p:f32)->Result<()> {self.plans.push((max_drafts,min_p));Ok(())}
        fn full_target_seed(&mut self,v:&Verif,row:usize,cell:i64,token:i32,_coupled:bool)->Result<DraftPick> {
            self.trip("seed")?;assert_eq!(cell,v.position+row as i64);assert_eq!(token,v.outputs[row]);
            self.max_end=self.max_end.max(cell+1);
            Ok(self.pick(0,next(token)))
        }
        fn full_chain_step(&mut self,cell:i64,j:usize,previous_token:i32,_coupled:bool)->Result<DraftPick> {
            self.trip("chain")?;assert!(cell>0);self.max_end=self.max_end.max(cell+1);Ok(self.pick(j,next(previous_token)))
        }
        fn stage_coupled_history(&mut self,_:&[i32],_:i32)->Result<()> {self.trip("stage_history")}
        fn drain_draft(&mut self)->Result<()> {self.trip("drain_draft")}
    }
    impl OriginalSpecEngine for Fake {
        type Verified=Verif;type TargetCheckpoint=usize;type DraftCheckpoint=u8;type AdaptiveWork=u64;
        fn validate_current(&self,consumed:&[i32],_input:i32,position:i64)->Result<()> {
            if consumed!=self.committed.as_slice()||position!=self.committed.len() as i64 {return Err(Error::IdentityMismatch);}Ok(())
        }
        fn checkpoint_target(&self)->Result<usize> {Ok(self.committed.len())}
        fn checkpoint_draft(&self)->Result<u8> {Ok(7)}
        fn restore_target(&mut self,c:&usize)->Result<()> {self.trip("restore_target")?;if self.fail_restore_target {return Err(Error::CudaExecution);}self.committed.truncate(*c);Ok(())}
        fn restore_draft(&mut self,c:&u8)->Result<()> {assert_eq!(*c,7);self.trip("restore_draft")}
        fn apply_pending(&mut self)->Result<()> {self.trip("apply_pending")}
        fn verify(&mut self,position:i64,inputs:&[i32],consumed:&[i32])->Result<Verif> {
            self.trip("verify")?;assert_eq!(consumed,self.committed.as_slice());
            if self.open {return Err(Error::InvalidDimension);}self.open=true;
            self.max_end=self.max_end.max(position+inputs.len() as i64);
            let mut outputs:Vec<i32>=inputs.iter().map(|&x|next(x)).collect();
            if let Some((i,v))=self.bad_output {if i<outputs.len() {outputs[i]=v;}}
            Ok(Verif{inputs:inputs.to_vec(),outputs,position})
        }
        fn validate_verified(&self,v:&Verif,position:i64,inputs:&[i32])->Result<()> {
            self.log_len();if v.position!=position||v.inputs!=inputs {return Err(Error::IdentityMismatch);}Ok(())
        }
        fn outputs<'a>(&self,v:&'a Verif)->&'a[i32] {&v.outputs}
        fn commit_verified(&mut self,v:&mut Verif,rows:usize)->Result<()> {
            self.trip("commit")?;self.committed.extend_from_slice(&v.inputs[..rows]);self.open=false;Ok(())
        }
        fn drain_verified(&mut self,_v:Verif)->Result<()> {self.trip("drain_verified")}
        fn discard_window(&mut self)->Result<()> {self.trip("discard_window")?;self.open=false;Ok(())}
        fn begin_adaptation(&mut self,round:u64)->Result<u64> {self.trip("begin_adaptation")?;Ok(round)}
        fn join_adaptation(&mut self,work:u64)->Result<()> {self.trip("join_adaptation")?;assert!(work>0);Ok(())}
        fn wait_commit(&mut self)->Result<()> {self.trip("wait_commit")}
    }
    impl Fake {fn log_len(&self){}}

    fn config(max_t:usize,mtp:usize,suffix:usize)->SpecConfig {SpecConfig::new(max_t,mtp,4096,VOCAB,suffix,false).unwrap()}
    fn prompt(n:usize)->Vec<i32> {let mut v=vec![11];for i in 1..n {v.push(next(v[i-1]));}v}
    /// Whole request: verify+commit, emit, finish_round until the controller stops.
    fn drive(c:&mut OriginalSpecController,e:&mut Fake,cancel:&mut dyn FnMut()->bool)->std::result::Result<Vec<i32>,SpecError> {
        let mut out=Vec::new();
        while let Some(round)=c.verify_commit(e,&mut *cancel)? {
            out.extend_from_slice(round.tokens());
            c.finish_round(e,round,||1.0,&mut *cancel)?;
        }
        Ok(out)
    }
    fn expected(prompt:&[i32],n:usize)->Vec<i32> {
        let mut x=*prompt.last().unwrap();let mut v=Vec::new();for _ in 0..n {x=next(x);v.push(x);}v
    }
    fn begin(c:&mut OriginalSpecController,p:&[i32],max_new:usize,eos:&[i32]) {c.begin_request(p,max_new,0.0,eos).unwrap();}

    #[test]
    fn config_rejects_out_of_range_and_mtp_zero_means_max_t() {
        assert!(SpecConfig::new(0,0,4096,VOCAB,0,false).is_err());
        assert!(SpecConfig::new(9,0,4096,VOCAB,0,false).is_err());
        assert!(SpecConfig::new(4,0,0,VOCAB,0,false).is_err());
        assert!(SpecConfig::new(4,0,262145,VOCAB,0,false).is_err());
        assert!(SpecConfig::new(4,0,4096,0,0,false).is_err());
        assert_eq!(SpecConfig::new(4,0,4096,VOCAB,0,false).unwrap().mtp_t,4);
        assert_eq!(SpecConfig::new(4,9,4096,VOCAB,0,false).unwrap().mtp_t,4);
        assert_eq!(SpecConfig::new(4,2,4096,VOCAB,0,false).unwrap().mtp_t,2);
    }

    #[test]
    fn host_budget_is_checked_and_grows_with_the_request() {
        let c=config(4,4,0);
        let a=OriginalSpecController::planned_host_bytes(&c,10,10,1).unwrap();
        let b=OriginalSpecController::planned_host_bytes(&c,100,10,1).unwrap();
        assert!(b>a);
        assert!(OriginalSpecController::planned_host_bytes(&c,0,10,1).is_err());
        assert!(OriginalSpecController::planned_host_bytes(&c,5000,10,1).is_err());
        assert!(OriginalSpecController::planned_host_bytes(&c,10,usize::MAX,1).is_err());
    }

    #[test]
    fn begin_request_validates_tokens_and_rejects_a_live_request() {
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        assert_eq!(c.begin_request(&[],4,0.0,&[]),Err(Error::InvalidDimension));
        assert_eq!(c.begin_request(&[1,2000],4,0.0,&[]),Err(Error::InvalidToken));
        assert_eq!(c.begin_request(&[1,2],4,f32::NAN,&[]),Err(Error::InvalidDimension));
        assert_eq!(c.begin_request(&[1,2],4,0.0,&[VOCAB as i32]),Err(Error::InvalidToken));
        begin(&mut c,&[1,2,3],4,&[]);
        // the final prompt token is the first verify input, not yet consumed
        assert_eq!(c.consumed().unwrap(),&[1,2]);
        assert_eq!(c.begin_request(&[1],4,0.0,&[]),Err(Error::IdentityMismatch));
    }

    #[test]
    fn the_adaptive_window_emits_the_same_text_as_a_fixed_one_under_any_drafter() {
        use super::super::original_spec_adaptive::AdaptiveConfig;
        for bad in [None,Some(0),Some(1),Some(3)] {
            for probs in [vec![0.95;8],vec![0.3;8],vec![0.9,0.8,0.6,0.5,0.4,0.9,0.9,0.9]] {
                for suffix in [0usize,3] {
                    let p=prompt(6);let mut e=Fake::new(&p[..5]);
                    e.bad_draft=bad;e.probs=probs.clone();
                    let mut c=OriginalSpecController::new(config(6,6,suffix).with_adaptive(Some(AdaptiveConfig::new(6,5)))).unwrap();
                    begin(&mut c,&p,70,&[]);
                    let out=drive(&mut c,&mut e,&mut||false).unwrap();
                    c.finish_request(&mut e).unwrap();
                    assert_eq!(out,expected(&p,70),"bad {bad:?} probs {probs:?} suffix {suffix}");
                    let stats=c.take_stats();
                    assert!(stats.rounds>=2&&stats.tokens as usize>=stats.rounds as usize,"{}",stats.line());
                    assert!(c.adaptive().is_some_and(|a|a.rounds()>=stats.rounds-1));
                }
            }
        }
    }

    #[test]
    fn the_adaptive_window_learns_to_verify_wide_when_the_drafter_is_perfect() {
        use super::super::original_spec_adaptive::AdaptiveConfig;
        let p=prompt(6);let mut e=Fake::new(&p[..5]);
        let mut c=OriginalSpecController::new(config(6,6,0).with_adaptive(Some(AdaptiveConfig::new(6,5)))).unwrap();
        begin(&mut c,&p,200,&[]);
        let mut widths=Vec::new();
        while let Some(round)=c.verify_commit(&mut e,&mut||false).unwrap() {
            widths.push(round.offered()+1);
            // a wider window costs a little more in this fake clock
            let ms=30.0+1.0*(round.offered() as f64);
            c.finish_round(&mut e,round,move||ms,&mut||false).unwrap();
        }
        c.finish_request(&mut e).unwrap();
        let tail=&widths[widths.len()-8..];
        assert!(tail.iter().all(|&t|t>=5),"{widths:?}");
    }

    #[test]
    fn perfect_drafter_accepts_whole_windows_and_emits_greedy_text() {
        let p=prompt(6);let mut e=Fake::new(&p[..5]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,12,&[]);
        let out=drive(&mut c,&mut e,&mut||false).unwrap();
        c.finish_request(&mut e).unwrap();
        assert_eq!(out,expected(&p,12));
        assert!(c.finished());
        // first window is T=1 (nothing drafted yet); later windows verify 3 drafts + the input
        assert_eq!(e.committed.len(),5+1+4+4+4,"windows commit input rows: 1 then 4 each");
        assert_eq!(e.count("verify"),1+(12-1+3)/4);
        assert_eq!(e.count("wait_commit"),1);
        // each committed round took a target AND a draft checkpoint restore-free path
        assert_eq!(e.count("restore_target")+e.count("restore_draft"),0);
        assert_eq!(e.count("begin_adaptation"),e.count("join_adaptation"));
        assert_eq!(e.count("drain_verified"),e.count("verify"));
        assert_eq!(e.count("drain_draft"),e.count("seed"));
    }

    #[test]
    fn rejected_draft_commits_only_the_accepted_prefix() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        e.bad_draft=Some(1);   // the second draft token is wrong
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,9,&[]);
        let r1=c.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        assert_eq!((r1.offered(),r1.accepted(),r1.committed_input_rows()),(0,0,1));
        c.finish_round(&mut e,r1,||1.0,&mut||false).unwrap();
        let r2=c.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        // inputs: x, d0 (right), d1 (wrong), d2 -> one draft accepted
        assert_eq!((r2.offered(),r2.accepted(),r2.committed_input_rows()),(3,1,2));
        assert_eq!(r2.tokens().len(),2);
        assert!(!r2.used_lookup());
        c.finish_round(&mut e,r2,||1.0,&mut||false).unwrap();
        // after any prefix the session holds exactly the consumed tokens
        assert_eq!(c.consumed().unwrap(),e.committed.as_slice());
    }

    #[test]
    fn min_p_shrinks_the_window_and_the_draft_chain() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        e.probs=vec![0.9,0.1,0.9,0.9,0.9,0.9,0.9,0.9];
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        c.begin_request(&p,20,0.5,&[]).unwrap();
        let r1=c.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        c.finish_round(&mut e,r1,||1.0,&mut||false).unwrap();
        // the chain stopped after draft 1 (0.1 < min_p): seed + one chain step only
        assert_eq!(e.drafted,2);
        let r2=c.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        // draft 0 passes min_p, draft 1 does not: T = 2
        assert_eq!(r2.offered(),1);
        c.finish_round(&mut e,r2,||1.0,&mut||false).unwrap();
    }

    #[test]
    fn eos_stops_emission_skips_drafting_and_keeps_the_commit() {
        let p=prompt(5);let want=expected(&p,12);
        let eos=want[5];
        let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,30,&[eos]);
        let out=drive(&mut c,&mut e,&mut||false).unwrap();
        assert_eq!(out,want[..6].to_vec());
        assert!(c.finished());
        let before=e.count("seed");
        // last round hit EOS: no draft was prepared for it
        assert!(e.count("verify")>=2&&before<e.count("verify"));
        assert_eq!(e.count("begin_adaptation"),e.count("join_adaptation"));
        assert_eq!(e.count("drain_verified"),e.count("verify"));
    }

    #[test]
    fn max_new_ends_inside_a_window_without_overshooting_output() {
        let p=prompt(4);let mut e=Fake::new(&p[..3]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,2,&[]);
        let out=drive(&mut c,&mut e,&mut||false).unwrap();
        assert_eq!(out.len(),2);
        // zero new tokens means no work at all
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,0,&[]);
        assert!(c.finished());
        assert!(c.verify_commit(&mut e,&mut||false).unwrap().is_none());
    }

    /// Upstream 41cf05a0 `e85567b6`: the window and the MTP chain near the context's end must stay inside `max_context` cells
    /// (before: the whole request died with "ran out of context", or the draft wrote cells that do not exist).
    fn run_to_the_end(max_context:i64,prompt_len:usize,max_new:usize,max_t:usize,mtp:usize,suffix:usize,min_p:f32,adaptive:bool)->(Fake,Vec<i32>,OriginalSpecController) {
        use super::super::original_spec_adaptive::AdaptiveConfig;
        let p=prompt(prompt_len);let mut e=Fake::new(&p[..prompt_len-1]);
        let mut cfg=SpecConfig::new(max_t,mtp,64,VOCAB,suffix,false).unwrap();cfg.max_context=max_context;
        if adaptive {cfg=cfg.with_adaptive(Some(AdaptiveConfig::new(max_t,max_t-1)));}
        let mut c=OriginalSpecController::new(cfg).unwrap();
        c.begin_request(&p,max_new,min_p,&[]).unwrap();
        let out=drive(&mut c,&mut e,&mut||false).unwrap();
        c.finish_request(&mut e).unwrap();
        (e,out,c)
    }

    #[test]
    fn a_window_near_the_context_end_takes_only_the_rows_that_fit() {
        let p=prompt(4);let mut e=Fake::new(&p[..3]);
        let mut cfg=SpecConfig::new(4,4,6,VOCAB,0,false).unwrap();cfg.max_context=6;
        let mut c=OriginalSpecController::new(cfg).unwrap();
        begin(&mut c,&p,100,&[]);
        let out=drive(&mut c,&mut e,&mut||false).unwrap();
        // position 3: T=1; position 4: T=4 does not fit (4 + 4 > 6), so the window shrinks to the 2 rows left, not to "length"
        assert!(c.finished());
        assert_eq!(e.committed.len(),6,"every cell of the context is used");
        assert_eq!(out,expected(&p,3),"the tokens of rows 3, 4 and 5 are all emitted");
        assert!(e.max_end<=6,"no row or draft past the context: {}",e.max_end);
    }

    #[test]
    fn spec_windows_and_drafts_never_pass_max_context_at_any_distance_from_the_end() {
        // every distance k of the first window from the end, every window shape: fixed, min_p, suffix lookup, adaptive
        for max_t in [2usize,4,6,8] {
            for k in 1..=(max_t as i64+3) {
                for (suffix,min_p,adaptive) in [(0usize,0.0f32,false),(3,0.0,false),(0,0.5,false),(3,0.5,true),(0,0.0,true)] {
                    let prompt_len=10usize;
                    let max_context=prompt_len as i64-1+k;
                    let (e,out,c)=run_to_the_end(max_context,prompt_len,1000,max_t,max_t,suffix,min_p,adaptive);
                    let tag=format!("max_t {max_t} k {k} suffix {suffix} min_p {min_p} adaptive {adaptive}");
                    assert!(e.max_end<=max_context,"{tag}: touched cell {} of {max_context}",e.max_end);
                    // the request ended because the context is full, with the greedy text of every row that fits
                    assert_eq!(e.committed.len() as i64,max_context,"{tag}");
                    assert_eq!(out,expected(&prompt(prompt_len),k as usize),"{tag}");
                    assert!(c.finished()&&!c.is_failed(),"{tag}");
                    assert_eq!(e.count("begin_adaptation"),e.count("join_adaptation"),"{tag}");
                    assert_eq!(e.count("drain_verified"),e.count("verify"),"{tag}");
                }
            }
        }
    }

    #[test]
    fn the_chain_is_shortened_near_the_end_and_restored_after_it() {
        // fixed window, perfect drafter: 4-wide windows, 3 drafts. The last round before the end drafts only the cells left.
        let (e,_,_)=run_to_the_end(30,10,1000,4,4,0,0.0,false);
        assert!(e.max_end<=30);
        // plans: a clamped chain is asked for explicitly, never longer than the cells left
        assert!(e.plans.iter().all(|&(n,_)|(1..=3).contains(&n)),"{:?}",e.plans);
        assert!(e.plans.iter().any(|&(n,_)|n<3),"the last rounds draft fewer than the full chain: {:?}",e.plans);
        // a request that never gets near the end never sets a plan (the fixed chain needs none)
        let (e,_,_)=run_to_the_end(4096,10,40,4,4,0,0.0,false);
        assert!(e.plans.is_empty(),"{:?}",e.plans);
    }

    #[test]
    fn a_chain_clamped_by_one_request_is_restored_for_the_next() {
        let p=prompt(10);
        let mut e=Fake::new(&p[..9]);
        let mut cfg=SpecConfig::new(4,4,64,VOCAB,0,false).unwrap();cfg.max_context=20;
        let mut c=OriginalSpecController::new(cfg).unwrap();
        c.begin_request(&p,1000,0.0,&[]).unwrap();
        drive(&mut c,&mut e,&mut||false).unwrap();c.finish_request(&mut e).unwrap();
        assert!(e.plans.last().is_some_and(|&(n,_)|n<3),"the request ended on a clamped chain: {:?}",e.plans);
        // a short request on the same controller: its first drafting round puts the full chain back
        let mut e2=Fake::new(&p[..9]);
        c.begin_request(&p,3,0.0,&[]).unwrap();
        drive(&mut c,&mut e2,&mut||false).unwrap();
        assert_eq!(e2.plans.first().map(|x|x.0),Some(3),"{:?}",e2.plans);
    }

    /// Upstream 41cf05a0 `aece46db`: position 0 was the CLI's "speculation not started" value, so a 1-token prompt on a native pack
    /// (its only token is the first verify input, at position 0) never speculated. Here position 0 is a real start.
    #[test]
    fn a_one_token_prompt_speculates_from_position_zero() {
        for (suffix,adaptive) in [(0usize,false),(3,false),(0,true)] {
            use super::super::original_spec_adaptive::AdaptiveConfig;
            let p=prompt(1);
            let mut e=Fake::new(&[]);
            let mut cfg=config(4,4,suffix);
            if adaptive {cfg=cfg.with_adaptive(Some(AdaptiveConfig::new(4,3)));}
            let mut c=OriginalSpecController::new(cfg).unwrap();
            begin(&mut c,&p,40,&[]);
            assert_eq!(c.consumed().unwrap().len(),0);
            let mut widths=Vec::new();
            while let Some(round)=c.verify_commit(&mut e,&mut||false).unwrap() {
                widths.push(round.offered()+1);
                c.finish_round(&mut e,round,||1.0,&mut||false).unwrap();
            }
            c.finish_request(&mut e).unwrap();
            assert_eq!(widths[0],1,"the first window has nothing drafted yet");
            assert!(widths[1..].iter().any(|&t|t>1),"suffix {suffix} adaptive {adaptive}: no window ever speculated: {widths:?}");
            assert!(e.count("verify")<40,"suffix {suffix} adaptive {adaptive}: one window per token: {widths:?}");
            assert_eq!(e.committed.len(),widths.iter().sum::<usize>(),"every round committed its accepted rows only: windows {widths:?}");
        }
        let p=prompt(1);let mut e=Fake::new(&[]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,40,&[]);
        let out=drive(&mut c,&mut e,&mut||false).unwrap();
        assert_eq!(out,expected(&p,40));
    }

    /// Upstream 41cf05a0 `f332a855` / `894f133b` (STRATA_NAN_GUARD, #879): a window whose output is not finite is not emitted; upstream ends the
    /// request and its gateway repeats it. Here the window itself is run again from its round's checkpoint.
    fn guarded(guard:NanGuard,max_new:usize)->(Fake,OriginalSpecController,Vec<i32>) {
        let p=prompt(6);let e=Fake::new(&p[..5]);
        let c=OriginalSpecController::new(config(4,4,0).with_nan_guard(guard)).unwrap();
        let _=max_new;
        (e,c,p)
    }

    #[test]
    fn the_guard_reads_its_three_switches_and_refuses_a_malformed_one() {
        assert_eq!(NanGuard::parse(None,None,None),Ok(if NanGuard::DEFAULT_ON {NanGuard::with_retries(NanGuard::DEFAULT_RETRIES)} else {NanGuard::off()}));
        assert_eq!(NanGuard::parse(Some("on"),None,None),Ok(NanGuard::with_retries(2)));
        assert_eq!(NanGuard::parse(Some(" ON "),Some("5"),None),Ok(NanGuard::with_retries(5)));
        assert_eq!(NanGuard::parse(Some("off"),Some("5"),None),Ok(NanGuard::off()));
        assert_eq!(NanGuard::parse(Some("1"),Some("0"),None),Ok(NanGuard::with_retries(0)));
        assert_eq!(NanGuard::parse(Some("on"),None,Some("3")),Ok(NanGuard::with_retries(2).with_injection(3,1)));
        assert_eq!(NanGuard::parse(Some("on"),None,Some("4x2")),Ok(NanGuard::with_retries(2).with_injection(4,2)));
        for bad in [(Some("maybe"),None,None),(Some("on"),Some("9"),None),(Some("on"),Some("x"),None),(Some("on"),None,Some("0")),(Some("on"),None,Some("2x0")),(Some("on"),None,Some("a"))] {
            assert!(NanGuard::parse(bad.0,bad.1,bad.2).is_err(),"{bad:?}");
        }
        // an injection under a guard that is off does nothing: the guard has to be on to heal what it injects
        let off=NanGuard::parse(Some("off"),None,Some("2")).unwrap();
        assert!(!off.injects(2,0));
        assert!(NanGuard::with_retries(2).with_injection(2,1).injects(2,0));
        assert!(!NanGuard::with_retries(2).with_injection(2,1).injects(2,1),"only the first attempt");
        assert!(!NanGuard::with_retries(2).with_injection(2,1).injects(3,0));
    }

    #[test]
    fn a_non_finite_window_is_run_again_from_its_checkpoint_and_the_request_completes() {
        let want=expected(&prompt(6),20);
        for retries in [1u32,2,5] {
            let (mut e,mut c,p)=guarded(NanGuard::with_retries(retries),20);
            e.fail=Some(("verify",Error::NonFinite));
            c.begin_request(&p,20,0.0,&[]).unwrap();
            let out=drive(&mut c,&mut e,&mut||false).unwrap();
            c.finish_request(&mut e).unwrap();
            assert_eq!(out,want,"retries {retries}: the text is the greedy one, nothing lost or repeated");
            assert!(!c.is_failed()&&c.finished());
            // one restore of each checkpoint, and the window was run twice: one more verify than a clean run
            assert_eq!((e.count("restore_target"),e.count("restore_draft")),(1,1));
            let (mut clean,mut cc,p2)=guarded(NanGuard::with_retries(retries),20);
            cc.begin_request(&p2,20,0.0,&[]).unwrap();
            drive(&mut cc,&mut clean,&mut||false).unwrap();
            assert_eq!(e.count("verify"),clean.count("verify")+1);
            assert_eq!(c.take_stats().healed,1);
            // what the session committed is exactly what the clean run committed
            assert_eq!(e.committed,clean.committed);
        }
    }

    #[test]
    fn the_guard_costs_nothing_when_nothing_is_wrong() {
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(2),30);
        c.begin_request(&p,30,0.0,&[]).unwrap();
        let out=drive(&mut c,&mut e,&mut||false).unwrap();
        assert_eq!(out,expected(&prompt(6),30));
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(0,0));
        assert_eq!(c.take_stats().healed,0);
        // and the same request with the guard off runs the identical sequence of engine calls
        let mut off=Fake::new(&prompt(6)[..5]);
        let mut co=OriginalSpecController::new(config(4,4,0)).unwrap();
        co.begin_request(&prompt(6),30,0.0,&[]).unwrap();
        drive(&mut co,&mut off,&mut||false).unwrap();
        assert_eq!(e.log,off.log);
    }

    #[test]
    fn a_window_that_stays_non_finite_fails_the_request_after_the_retries() {
        for retries in [1u32,2] {
            let (mut e,mut c,p)=guarded(NanGuard::with_retries(retries),20);
            e.fail=Some(("verify",Error::NonFinite));e.fail_n=retries+1;
            c.begin_request(&p,20,0.0,&[]).unwrap();
            let err=c.verify_commit(&mut e,&mut||false).err().unwrap();
            assert_eq!(err,SpecError::Forward(Error::NonFinite));
            assert!(c.finished()&&!c.is_failed(),"the request ends, the controller stays usable (the checkpoints were restored)");
            // retries restores for the retries, one more for the abort that gives up
            assert_eq!((e.count("restore_target"),e.count("restore_draft")),(retries as usize+1,retries as usize+1));
            assert_eq!(e.count("verify"),retries as usize+1);
        }
    }

    #[test]
    fn only_a_non_finite_failure_is_retried_and_a_guard_that_is_off_retries_nothing() {
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(3),20);
        e.fail=Some(("verify",Error::CudaExecution));
        c.begin_request(&p,20,0.0,&[]).unwrap();
        assert_eq!(c.verify_commit(&mut e,&mut||false).err(),Some(SpecError::Forward(Error::CudaExecution)));
        assert_eq!((e.count("verify"),e.count("restore_target")),(1,1),"not retried");
        let (mut e,mut c,p)=guarded(NanGuard::off(),20);
        e.fail=Some(("verify",Error::NonFinite));
        c.begin_request(&p,20,0.0,&[]).unwrap();
        assert_eq!(c.verify_commit(&mut e,&mut||false).err(),Some(SpecError::Forward(Error::NonFinite)));
        assert_eq!((e.count("verify"),e.count("restore_target")),(1,1),"guard off: the first failure aborts as before");
        // a failed apply_pending of the adaptive tier is not a window either
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(3),20);
        e.fail=Some(("apply_pending",Error::CudaExecution));
        c.begin_request(&p,20,0.0,&[]).unwrap();
        assert!(c.verify_commit(&mut e,&mut||false).is_err());
        assert_eq!(e.count("verify"),0);
    }

    #[test]
    fn a_checkpoint_that_cannot_be_restored_ends_the_healing_with_the_original_error() {
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(3),20);
        e.fail=Some(("verify",Error::NonFinite));
        c.begin_request(&p,20,0.0,&[]).unwrap();
        // the restore the guard asks for fails: the state is unknown
        e.fail_restore_target=true;
        let err=c.verify_commit(&mut e,&mut||false).err().unwrap();
        assert_eq!(err,SpecError::Forward(Error::NonFinite),"the primary error is kept");
        assert!(c.is_failed()&&c.finished(),"the controller is unusable: its state is unknown");
        assert_eq!(e.count("verify"),1);
    }

    #[test]
    fn the_injection_exercises_the_same_path_on_a_good_window_and_counts_windows_across_requests() {
        // the 3rd checked window fails once: healed, text unchanged
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(2).with_injection(3,1),20);
        c.begin_request(&p,20,0.0,&[]).unwrap();
        let out=drive(&mut c,&mut e,&mut||false).unwrap();
        assert_eq!(out,expected(&prompt(6),20));
        assert_eq!(c.take_stats().healed,1);
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(1,1));
        assert_eq!(e.count("discard_window"),1,"the injected window was taken back once");
        // the window that was injected was a real, good one: it was drained before the retry
        assert_eq!(e.count("drain_verified"),e.count("verify"));
        // two failures in a row on one window, two retries: healed after two restarts
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(2).with_injection(2,2),20);
        c.begin_request(&p,20,0.0,&[]).unwrap();
        assert_eq!(drive(&mut c,&mut e,&mut||false).unwrap(),expected(&prompt(6),20));
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(2,2));
        // three failures, two retries: the request fails and says why
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(2).with_injection(2,3),20);
        c.begin_request(&p,20,0.0,&[]).unwrap();
        assert_eq!(drive(&mut c,&mut e,&mut||false).err(),Some(SpecError::Forward(Error::NonFinite)));
        // windows are counted across the requests of one controller
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(2).with_injection(4,1),6);
        c.begin_request(&p,6,0.0,&[]).unwrap();
        drive(&mut c,&mut e,&mut||false).unwrap();
        c.finish_request(&mut e).unwrap();
        let first_request_windows=e.count("verify");
        assert!(first_request_windows<4,"{first_request_windows}");
        let mut e2=Fake::new(&p[..5]);
        c.begin_request(&p,20,0.0,&[]).unwrap();
        assert_eq!(drive(&mut c,&mut e2,&mut||false).unwrap(),expected(&p,20));
        assert_eq!(e2.count("restore_target"),1,"the injected window was one of the second request's");
    }

    #[test]
    fn the_retry_takes_the_refused_window_back_before_it_stages_the_rows_again() {
        // the live stack's first failure: a completed window that nothing was committed for refuses the next one (InvalidDimension)
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(2).with_injection(1,1),20);
        c.begin_request(&p,20,0.0,&[]).unwrap();
        let _first=c.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        assert!(!e.open,"the retried window was committed");
        assert_eq!(c.take_stats().healed,1);
        // drain, restore both checkpoints, take the window back, then the same rows again
        let at=e.log.iter().position(|l|l=="drain_verified").unwrap();
        let order:Vec<&str>=e.log[at..at+6].iter().map(String::as_str).collect();
        assert_eq!(order,["drain_verified","restore_target","restore_draft","discard_window","apply_pending","verify"]);
        assert_eq!(e.count("discard_window"),1);
        // a clean request never takes anything back
        let (mut clean,mut cc,p2)=guarded(NanGuard::with_retries(2),20);
        cc.begin_request(&p2,20,0.0,&[]).unwrap();
        drive(&mut cc,&mut clean,&mut||false).unwrap();
        assert_eq!(clean.count("discard_window"),0);
    }

    #[test]
    fn a_window_that_cannot_be_taken_back_ends_the_healing_with_the_original_error() {
        let (mut e,mut c,p)=guarded(NanGuard::with_retries(3).with_injection(1,1),20);
        e.fail=Some(("discard_window",Error::CudaExecution));
        c.begin_request(&p,20,0.0,&[]).unwrap();
        let err=c.verify_commit(&mut e,&mut||false).err().unwrap();
        assert_eq!(err,SpecError::Forward(Error::NonFinite),"the primary error is kept");
        assert!(c.is_failed()&&c.finished(),"the controller is unusable: the verifier still holds the window");
        assert_eq!((e.count("verify"),e.count("discard_window")),(1,1),"no second attempt on a verifier that still holds the window");
    }

    #[test]
    fn verify_failure_restores_both_checkpoints_and_poisons_nothing_else() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        e.fail=Some(("verify",Error::CudaExecution));
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let err=c.verify_commit(&mut e,&mut||false).err().unwrap();
        assert_eq!(err,SpecError::Forward(Error::CudaExecution));
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(1,1));
        assert!(c.finished()&&!c.is_failed());
        assert_eq!(e.committed.len(),4);
    }

    #[test]
    fn a_failed_window_preparation_also_restores_both_checkpoints() {
        let p=prompt(5);
        let mut e=Fake::new(&p[..4]);
        e.fail=Some(("apply_pending",Error::CudaExecution));
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let err=c.verify_commit(&mut e,&mut||false).err().unwrap();
        assert_eq!(err,SpecError::Forward(Error::CudaExecution));
        assert_eq!(e.count("verify"),0);
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(1,1));
        assert!(!c.is_failed());
    }

    #[test]
    fn restore_failure_makes_the_controller_unusable_but_keeps_the_primary_error() {
        let p=prompt(5);
        let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let target=e.checkpoint_target().unwrap();let draft=e.checkpoint_draft().unwrap();
        // the target restore fails: the draft restore must still be attempted
        e.fail=Some(("restore_target",Error::CudaExecution));
        let primary=c.abort(&mut e,&target,&draft,SpecError::Forward(Error::InputRead));
        assert_eq!(primary,SpecError::Forward(Error::InputRead));
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(1,1));
        assert!(c.is_failed());
        assert_eq!(c.verify_commit(&mut e,&mut||false).err(),Some(SpecError::Forward(Error::IdentityMismatch)));
        // and a failing draft restore is equally fatal
        let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        e.fail=Some(("restore_draft",Error::CudaExecution));
        let _=c.abort(&mut e,&target,&draft,SpecError::Cancelled);
        assert!(c.is_failed());
    }

    #[test]
    fn commit_failure_joins_adaptation_drains_and_restores() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        e.fail=Some(("commit",Error::CudaExecution));
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let err=c.verify_commit(&mut e,&mut||false).err().unwrap();
        assert_eq!(err,SpecError::Forward(Error::CudaExecution));
        assert_eq!((e.count("begin_adaptation"),e.count("join_adaptation")),(1,1));
        assert_eq!(e.count("drain_verified"),1);
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(1,1));
        assert_eq!(e.committed.len(),4);
    }

    #[test]
    fn begin_adaptation_failure_drains_and_restores_without_committing() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        e.fail=Some(("begin_adaptation",Error::CudaExecution));
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        assert!(c.verify_commit(&mut e,&mut||false).is_err());
        assert_eq!(e.count("commit"),0);
        assert_eq!(e.count("join_adaptation"),0);
        assert_eq!(e.count("drain_verified"),1);
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(1,1));
    }

    #[test]
    fn invalid_verified_output_is_refused_before_anything_commits() {
        let p=prompt(5);
        let mut e=Fake::new(&p[..4]);e.bad_output=Some((0,VOCAB as i32+5));
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let err=c.verify_commit(&mut e,&mut||false).err().unwrap();
        assert_eq!(err,SpecError::Forward(Error::InvalidToken));
        assert_eq!((e.count("commit"),e.count("drain_verified"),e.count("restore_target")),(0,1,1));
    }

    #[test]
    fn cancellation_before_verify_touches_nothing_and_after_verify_rolls_back() {
        let p=prompt(5);
        let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        assert_eq!(c.verify_commit(&mut e,&mut||true).err(),Some(SpecError::Cancelled));
        assert_eq!(e.count("verify"),0);
        assert_eq!(e.count("restore_target"),0);
        // cancelled after the window ran: drained, both restored, no commit
        let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let mut calls=0;
        let r=c.verify_commit(&mut e,&mut||{calls+=1;calls==2});
        assert_eq!(r.err(),Some(SpecError::Cancelled));
        assert_eq!((e.count("verify"),e.count("commit"),e.count("drain_verified")),(1,0,1));
        assert_eq!((e.count("restore_target"),e.count("restore_draft")),(1,1));
        assert_eq!(e.committed.len(),4);
    }

    #[test]
    fn draft_failure_after_commit_keeps_the_commit_joins_and_fails_the_request() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let round=c.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        let tokens=round.tokens().to_vec();
        e.fail=Some(("seed",Error::CudaExecution));
        let err=c.finish_round(&mut e,round,||1.0,&mut||false).err().unwrap();
        assert_eq!(err,SpecError::Forward(Error::CudaExecution));
        // the emitted prefix is real; pending adaptation was joined and the receipt drained
        assert_eq!(tokens.len(),1);
        assert_eq!(e.committed.len(),5);
        assert_eq!((e.count("join_adaptation"),e.count("drain_verified"),e.count("drain_draft")),(1,1,1));
        assert!(c.is_failed()&&c.finished());
    }

    #[test]
    fn adaptation_join_failure_is_reported_even_after_a_good_draft() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let round=c.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        e.fail=Some(("join_adaptation",Error::CudaExecution));
        assert_eq!(c.finish_round(&mut e,round,||1.0,&mut||false).err(),Some(SpecError::Forward(Error::CudaExecution)));
        assert_eq!(e.count("drain_verified"),1);
        assert!(c.is_failed());
    }

    #[test]
    fn finish_round_refuses_a_receipt_from_another_controller() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        let mut a=OriginalSpecController::new(config(4,4,0)).unwrap();
        let mut b=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut a,&p,8,&[]);begin(&mut b,&p,8,&[]);
        let round=a.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        assert_eq!(b.finish_round(&mut e,round,||1.0,&mut||false).err(),Some(SpecError::Forward(Error::IdentityMismatch)));
        // the receipt was still drained and joined
        assert_eq!((e.count("join_adaptation"),e.count("drain_verified")),(1,1));
    }

    #[test]
    fn a_request_cannot_restart_while_a_draft_is_pending() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,8,&[]);
        let round=c.verify_commit(&mut e,&mut||false).unwrap().unwrap();
        assert_eq!(c.verify_commit(&mut e,&mut||false).err(),Some(SpecError::Forward(Error::IdentityMismatch)));
        assert_eq!(c.finish_request(&mut e),Err(Error::IdentityMismatch));
        c.finish_round(&mut e,round,||1.0,&mut||false).unwrap();
        c.finish_request(&mut e).unwrap();
    }

    #[test]
    fn policy_and_adaptive_cadence_survive_across_requests() {
        let p=prompt(5);let mut e=Fake::new(&p[..4]);
        let mut c=OriginalSpecController::new(config(4,4,0)).unwrap();
        begin(&mut c,&p,6,&[]);
        drive(&mut c,&mut e,&mut||false).unwrap();
        c.finish_request(&mut e).unwrap();
        let rounds_first=e.count("begin_adaptation");
        let mut e2=Fake::new(&p[..4]);
        begin(&mut c,&p,6,&[]);
        drive(&mut c,&mut e2,&mut||false).unwrap();
        // the adaptive round numbers keep counting (Original `rounds`), the engine sees them
        assert!(rounds_first>0&&e2.count("begin_adaptation")>0);
        // the first window of a new request is again T=1: one input row committed
        assert_eq!(e2.committed.len(),4+1+4+4,"windows of 1, 4, 4 input rows for max_new=6");
    }

    #[test]
    fn suffix_lookup_takes_a_longer_window_when_it_agrees_with_the_first_draft() {
        // the fake model's orbit is a cycle: the suffix index proposes the continuation the MTP also drafts
        let mut x=11;let mut seq=vec![x];
        let mut seen=std::collections::HashMap::new();
        let cycle=loop {if let Some(&at)=seen.get(&x) {break seq[at..seq.len()-1].to_vec();}seen.insert(x,seq.len()-1);x=next(x);seq.push(x);};
        assert!(cycle.len()>=3);
        let mut seq=Vec::new();while seq.len()<1200 {seq.extend_from_slice(&cycle);}
        let prompt=seq;
        let mut e=Fake::new(&prompt[..prompt.len()-1]);
        let mut c=OriginalSpecController::new(config(8,2,3)).unwrap();
        begin(&mut c,&prompt,40,&[]);
        let mut windows=Vec::new();
        while let Some(round)=c.verify_commit(&mut e,&mut||false).unwrap() {
            windows.push((round.offered()+1,round.used_lookup()));
            c.finish_round(&mut e,round,||1.0,&mut||false).unwrap();
        }
        // first window T=1; a lookup then widens the window beyond the MTP's T=2
        assert_eq!(windows[0],(1,false));
        assert!(windows.iter().skip(1).any(|&(t,lookup)|lookup&&t>2),"{windows:?}");
    }

    #[test]
    fn output_is_the_greedy_text_for_every_window_shape_noise_and_stop_rule() {
        // Output invariance: whatever the window sizes, the draft noise, the confidence floor, the suffix
        // lookup, EOS and max_new do, the emitted tokens are the greedy continuation (cut at the first EOS or
        // max_new) and the session ends up holding exactly the consumed tokens.
        let p=prompt(40);
        let full=expected(&p,64);
        let noisy=[None,Some(0),Some(1),Some(2),Some(5)];
        let probs:[[f32;8];3]=[[0.9;8],[0.9,0.1,0.9,0.9,0.9,0.9,0.9,0.9],[0.02;8]];
        for max_t in 1..=8usize { for mtp in [0usize,1,2,max_t,9] { for suffix in [0usize,3] {
            for bad in noisy { for pr in probs { for min_p in [0.0f32,0.5] { for max_new in [0usize,1,3,17] {
                for eos_at in [None,Some(2usize),Some(9)] {
                    let eos:Vec<i32>=eos_at.map(|i|full[i]).into_iter().collect();
                    let mut e=Fake::new(&p[..p.len()-1]);e.bad_draft=bad;e.probs=pr.to_vec();
                    let mut c=OriginalSpecController::new(SpecConfig::new(max_t,mtp,4096,VOCAB,suffix,false).unwrap()).unwrap();
                    c.begin_request(&p,max_new,min_p,&eos).unwrap();
                    let out=drive(&mut c,&mut e,&mut||false).unwrap();
                    c.finish_request(&mut e).unwrap();
                    let mut want=full[..max_new].to_vec();
                    if let Some(i)=eos_at {if i<max_new {want.truncate(i+1);}}
                    let ctx=format!("max_t {max_t} mtp {mtp} suffix {suffix} bad {bad:?} probs {:?} min_p {min_p} max_new {max_new} eos {eos_at:?}",&pr[..3]);
                    assert_eq!(out,want,"{ctx}");
                    assert_eq!(c.consumed().unwrap(),e.committed.as_slice(),"{ctx}");
                    assert_eq!(e.count("begin_adaptation"),e.count("join_adaptation"),"{ctx}");
                    assert_eq!(e.count("drain_verified"),e.count("verify"),"{ctx}");
                    assert_eq!(e.count("drain_draft"),e.count("seed"),"{ctx}");
                    assert_eq!(e.count("restore_target")+e.count("restore_draft"),0,"{ctx}");
                }
            }}}}}}
        }
    }

    #[test]
    fn draft_first_entry_is_a_separate_literal_path_and_drains() {
        struct First{log:Vec<&'static str>,fail:bool}
        impl OriginalFirstDraftEngine<u8> for First {
            fn replay_first_seed_kv(&mut self,_:&u8,t:usize,cell:i64,token:i32)->Result<()> {
                self.log.push("replay");assert_eq!((t,cell,token),(4,9,5));Ok(())
            }
            fn full_first_seed(&mut self,_:&u8,_cell:i64,token:i32,_c:bool)->Result<DraftPick> {
                self.log.push("seed");if self.fail {return Err(Error::CudaExecution);}Ok(DraftPick{token:next(token),probability:0.9})
            }
            fn first_chain_step(&mut self,_cell:i64,_j:usize,prev:i32,_c:bool)->Result<DraftPick> {
                self.log.push("chain");Ok(DraftPick{token:next(prev),probability:0.9})
            }
            fn drain_first_seed(&mut self)->Result<()> {self.log.push("drain");Ok(())}
        }
        let prep=DraftPreparation::new(4,3,VOCAB).unwrap();
        let mut f=First{log:Vec::new(),fail:false};
        let b=prep.from_committed_seed(&mut f,&0u8,9,5,0.0,false).unwrap();
        assert_eq!(b.produced(),3);
        assert_eq!(f.log,["replay","seed","chain","chain","drain"]);
        let mut f=First{log:Vec::new(),fail:true};
        assert_eq!(prep.from_committed_seed(&mut f,&0u8,9,5,0.0,false).err(),Some(Error::CudaExecution));
        assert_eq!(f.log.last(),Some(&"drain"));
    }
}
