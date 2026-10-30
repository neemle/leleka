//! Concrete `OriginalSpecEngine` / `OriginalDraftEngine` / `OriginalFirstDraftEngine`
//! for the Original serve loop. The engine owns only the literal protocol
//! discipline of generate.cpp's serve loop (window lifetime, commit-before-draft,
//! both checkpoint restorations, async commit event, adaptive work pairing,
//! one-shot MTP completion cached for the controller's seed/chain callbacks). All
//! numerics and every physical owner live behind `OriginalServePort`, whose
//! implementation must bind the genuine verifier window, session publication and
//! `OriginalMtpDrafter::draft_from_verifier` owners. No default port exists:
//! a missing owner is `Error::Unsupported`, never a synthesized result.
use super::contract::{Error,Result};
use super::original_spec_controller::{NanGuard,OriginalSpecController,OriginalSpecEngine,SpecConfig,SpecError};
use super::original_spec_draft::{DraftPick,OriginalDraftEngine,OriginalFirstDraftEngine};
use super::original_spec_adaptive::AdaptiveConfig;
use super::original_spec_policy::MAX_T;
use std::rc::Rc;

/// One completed one-shot MTP draft (all-T residual catch-up, ring/full seed and
/// chain), exactly the picks `MtpDrafter::draft` would produce.
#[derive(Clone,Debug,PartialEq)]
pub(crate) struct DraftCompletion {
    pub(crate) ids:Vec<i32>,pub(crate) probabilities:Vec<f32>,
    /// Cell of the seed (`p + accepted_row`); the chain continues at `first_cell + j`.
    pub(crate) first_cell:i64,pub(crate) accepted_row:usize,
}
impl DraftCompletion {
    fn validate(&self,vocabulary:u32,max_picks:usize,cell:i64,row:usize)->Result<()> {
        let n=self.ids.len();
        if n==0||n>max_picks||n!=self.probabilities.len()||self.first_cell!=cell||self.accepted_row!=row {return Err(Error::IdentityMismatch);}
        if self.ids.iter().any(|&v|v<0||v as u32>=vocabulary) {return Err(Error::InvalidToken);}
        if self.probabilities.iter().any(|p|!p.is_finite()||!(0.0..=1.0).contains(p)) {return Err(Error::NonFinite);}
        Ok(())
    }
}

/// The genuine physical owners behind the serve loop. Every method that touches
/// the GPU or a session must complete (or fence) its real commands before
/// returning an error, and a failed restore must poison the owner it touched.
pub(crate) trait OriginalServePort {
    /// A completed `Verifier::run` window retaining ALL T residual rows and head
    /// rows (never a capture-only graph), plus the committed-prefix evidence.
    type Window;
    /// Seed for the CLI draft_first entry (current committed residual).
    type Seed;
    type TargetCheckpoint;
    type DraftCheckpoint;
    type Adaptive;
    /// The committed target prefix is exactly `consumed + input` at `position`.
    fn validate_current(&self,consumed:&[i32],input:i32,position:i64)->Result<()>;
    /// Reads session state: the engine has already waited the commit event.
    fn checkpoint_target(&self)->Result<Self::TargetCheckpoint>;
    fn checkpoint_draft(&self)->Result<Self::DraftCheckpoint>;
    fn restore_target(&mut self,checkpoint:&Self::TargetCheckpoint)->Result<()>;
    fn restore_draft(&mut self,checkpoint:&Self::DraftCheckpoint)->Result<()>;
    fn apply_pending(&mut self)->Result<()>;
    /// Stage the literal per-row penalty histories (sampler counter is the cell,
    /// preserved across rollback) and run the genuine verifier window.
    fn run_window(&mut self,position:i64,inputs:&[i32],consumed:&[i32])->Result<Self::Window>;
    fn validate_window(&self,window:&Self::Window,position:i64,inputs:&[i32])->Result<()>;
    fn window_outputs<'a>(&self,window:&'a Self::Window)->&'a[i32];
    /// Enqueue the asynchronous commit of the first `keep` input rows (replays the
    /// accepted prefix, publishes QSA/PLE/GDN state). The completion event is
    /// observed only by `wait_commit`.
    fn commit_window(&mut self,window:&mut Self::Window,keep:usize)->Result<()>;
    /// Wait the commit event and publish the session. Idempotent when nothing is pending.
    fn wait_commit(&mut self)->Result<()>;
    fn drain_window(&mut self,window:Self::Window)->Result<()>;
    /// Take back the physical effects of a window nothing was committed for (it was drained, both checkpoints restored): afterwards
    /// `run_window` can stage rows at the same position again. Nothing outstanding is not an error. The NaN guard's retry needs it.
    fn discard_window(&mut self)->Result<()>;
    fn begin_adaptation(&mut self,next_round:u64)->Result<Self::Adaptive>;
    fn join_adaptation(&mut self,work:Self::Adaptive)->Result<()>;
    /// Stage the coupled draft sampler's history (`set_draft_history`).
    fn stage_draft_history(&mut self,consumed:&[i32],next:i32)->Result<()>;
    /// Literal `draft_from_verifier`: needs the committed window (commit already
    /// enqueued, event dependency honored by the owner) and all T real rows.
    #[allow(clippy::too_many_arguments)]
    fn draft_committed(&mut self,window:&Self::Window,position:i64,accepted_row:usize,outputs:&[i32],
        max_drafts:usize,min_p:f32,coupled:bool)->Result<DraftCompletion>;
    fn drain_draft(&mut self)->Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn draft_first(&mut self,seed:&Self::Seed,t:usize,cell:i64,token:i32,max_drafts:usize,min_p:f32,coupled:bool)->Result<DraftCompletion>;
    fn drain_first(&mut self)->Result<()>;
}

/// The window receipt handed to the controller. It owns the port's window and
/// the host copies the controller needs; only this engine can drain it.
pub(crate) struct ServedWindow<W> {
    window:W,owner:Rc<()>,serial:u64,position:i64,inputs:[i32;MAX_T],outputs:[i32;MAX_T],t:usize,committed:Option<usize>,
}
impl<W> ServedWindow<W> {
    pub(crate) fn rows(&self)->usize {self.t}
    pub(crate) fn committed_rows(&self)->Option<usize> {self.committed}
}

enum DraftStage {Idle,Replayed{serial:u64},Seeded{completion:DraftCompletion,next:usize},}
enum FirstStage {Idle,Seeded{completion:DraftCompletion,next:usize,cell:i64},}

pub(crate) struct OriginalServeEngine<P:OriginalServePort> {
    port:P,owner:Rc<()>,vocabulary:u32,max_t:usize,max_drafts:usize,min_p:f32,
    /// The chain length of the NEXT draft stage (<= `max_drafts`, the cap); equal to the cap unless an adaptive plan lowers it.
    plan_drafts:usize,
    serial:u64,live_windows:usize,commit_pending:bool,adaptive_pending:bool,
    history_staged:Option<u64>,draft:DraftStage,first:FirstStage,poisoned:bool,
}
impl<P:OriginalServePort> OriginalServeEngine<P> {
    pub(crate) fn new(port:P,vocabulary:u32,max_t:usize,max_drafts:usize)->Result<Self> {
        if vocabulary==0||vocabulary>262144||!(1..=MAX_T).contains(&max_t)||max_drafts>max_t-1 {return Err(Error::InvalidDimension);}
        Ok(Self{port,owner:Rc::new(()),vocabulary,max_t,max_drafts,min_p:0.0,plan_drafts:max_drafts,serial:0,live_windows:0,commit_pending:false,
            adaptive_pending:false,history_staged:None,draft:DraftStage::Idle,first:FirstStage::Idle,poisoned:false})
    }
    /// The request's draft confidence floor; the controller uses the same value
    /// when it stops the chain, and `drain_draft` cross-checks the two.
    pub(crate) fn set_min_p(&mut self,min_p:f32)->Result<()> {
        if !min_p.is_finite()||min_p<0.0 {return Err(Error::InvalidDimension);}
        if self.live_windows!=0||self.commit_pending {return Err(Error::IdentityMismatch);}
        self.min_p=min_p;Ok(())
    }
    pub(crate) fn port(&self)->&P {&self.port}
    pub(crate) fn port_mut(&mut self)->&mut P {&mut self.port}
    pub(crate) fn is_poisoned(&self)->bool {self.poisoned}
    pub(crate) fn commit_pending(&self)->bool {self.commit_pending}
    pub(crate) fn into_port(self)->P {self.port}
    fn usable(&self)->Result<()> {if self.poisoned {Err(Error::IdentityMismatch)} else {Ok(())}}
    fn window_ok(&self,w:&ServedWindow<P::Window>)->Result<()> {
        if !Rc::ptr_eq(&self.owner,&w.owner)||w.serial!=self.serial {return Err(Error::IdentityMismatch);}Ok(())
    }
    /// Session reads (checkpoint, validate) require the previous commit's event.
    fn settle_commit(&mut self)->Result<()> {
        if self.commit_pending {
            self.commit_pending=false;
            if let Err(e)=self.port.wait_commit() {self.poisoned=true;return Err(e);}
        }Ok(())
    }
    fn after_restore(&mut self) {
        self.draft=DraftStage::Idle;self.first=FirstStage::Idle;self.history_staged=None;
    }
    fn cached_pick(&self,completion:&DraftCompletion,index:usize)->DraftPick {
        DraftPick{token:completion.ids[index],probability:completion.probabilities[index]}
    }
}

impl<P:OriginalServePort> OriginalDraftEngine<ServedWindow<P::Window>> for OriginalServeEngine<P> {
    fn replay_target_kv(&mut self,verified:&ServedWindow<P::Window>,p:i64,outputs:&[i32])->Result<()> {
        self.usable()?;self.window_ok(verified)?;
        // Literal order: commit is enqueued BEFORE any draft reads the branch.
        if verified.committed.is_none()||!matches!(self.draft,DraftStage::Idle)||p!=verified.position
            ||outputs!=&verified.outputs[..verified.t] {return Err(Error::IdentityMismatch);}
        self.draft=DraftStage::Replayed{serial:verified.serial};Ok(())
    }
    fn full_target_seed(&mut self,verified:&ServedWindow<P::Window>,row:usize,cell:i64,token:i32,coupled:bool)->Result<DraftPick> {
        self.usable()?;self.window_ok(verified)?;
        let keep=verified.committed.ok_or(Error::IdentityMismatch)?;
        match self.draft {DraftStage::Replayed{serial} if serial==verified.serial=>{},_=>return Err(Error::IdentityMismatch)}
        if row+1!=keep||row>=verified.t||cell!=verified.position.checked_add(row as i64).ok_or(Error::Overflow)?
            ||token!=verified.outputs[row] {return Err(Error::IdentityMismatch);}
        // A coupled draft is sampled with the staged history of THIS window.
        if coupled&&self.history_staged!=Some(verified.serial) {return Err(Error::IdentityMismatch);}
        let max_picks=self.plan_drafts.max(1);
        let completion=self.port.draft_committed(&verified.window,verified.position,row,&verified.outputs[..verified.t],
            self.plan_drafts,self.min_p,coupled)?;
        completion.validate(self.vocabulary,max_picks,cell,row)?;
        let pick=self.cached_pick(&completion,0);
        self.draft=DraftStage::Seeded{completion,next:1};Ok(pick)
    }
    fn full_chain_step(&mut self,cell:i64,j:usize,previous_token:i32,_coupled:bool)->Result<DraftPick> {
        self.usable()?;
        let DraftStage::Seeded{completion,next}=&self.draft else {return Err(Error::IdentityMismatch)};
        if j!=*next||j>=completion.ids.len()||cell!=completion.first_cell.checked_add(j as i64).ok_or(Error::Overflow)?
            ||previous_token!=completion.ids[j-1] {return Err(Error::IdentityMismatch);}
        let pick=self.cached_pick(completion,j);
        if let DraftStage::Seeded{next,..}=&mut self.draft {*next+=1;}Ok(pick)
    }
    fn stage_coupled_history(&mut self,consumed:&[i32],next:i32)->Result<()> {
        self.usable()?;
        if next<0||next as u32>=self.vocabulary||consumed.iter().any(|&v|v<0||v as u32>=self.vocabulary) {return Err(Error::InvalidToken);}
        self.port.stage_draft_history(consumed,next)?;
        // The sampled history belongs to the window just verified (serial stays
        // valid until the next verify bumps it).
        self.history_staged=Some(self.serial);Ok(())
    }
    fn set_draft_plan(&mut self,max_drafts:usize,min_p:f32)->Result<()> {
        self.usable()?;
        if max_drafts==0||max_drafts>self.max_drafts||!min_p.is_finite()||min_p<0.0 {return Err(Error::InvalidDimension);}
        if !matches!(self.draft,DraftStage::Idle) {return Err(Error::IdentityMismatch);}
        self.plan_drafts=max_drafts;self.min_p=min_p;Ok(())
    }
    fn drain_draft(&mut self)->Result<()> {
        // Always drain the real owner; then cross-check the controller's chain
        // length against the one-shot completion.
        let drained=self.port.drain_draft();
        let stage=std::mem::replace(&mut self.draft,DraftStage::Idle);
        if drained.is_err() {self.poisoned=true;}
        drained?;
        if let DraftStage::Seeded{completion,next}=stage {
            let n=completion.ids.len();
            if next<n {
                // The controller stopped early: only legal when the literal stop
                // rule fires (confidence below the floor or the draft cap).
                let stopped=completion.probabilities[next-1]<self.min_p||next>=self.plan_drafts.min(self.max_t-1);
                if !stopped {return Err(Error::IdentityMismatch);}
            }
        }
        Ok(())
    }
}

impl<P:OriginalServePort> OriginalSpecEngine for OriginalServeEngine<P> {
    type Verified=ServedWindow<P::Window>;
    type TargetCheckpoint=P::TargetCheckpoint;
    type DraftCheckpoint=P::DraftCheckpoint;
    type AdaptiveWork=P::Adaptive;
    fn validate_current(&self,consumed:&[i32],input:i32,position:i64)->Result<()> {
        self.usable()?;
        if self.commit_pending {return Err(Error::IdentityMismatch);}
        self.port.validate_current(consumed,input,position)
    }
    fn checkpoint_target(&self)->Result<Self::TargetCheckpoint> {
        self.usable()?;
        // The controller checkpoints right after validate_current; the previous
        // commit event must already have been waited (see `apply_pending`).
        if self.commit_pending {return Err(Error::IdentityMismatch);}
        self.port.checkpoint_target()
    }
    fn checkpoint_draft(&self)->Result<Self::DraftCheckpoint> {
        self.usable()?;if self.commit_pending {return Err(Error::IdentityMismatch);}
        self.port.checkpoint_draft()
    }
    fn restore_target(&mut self,checkpoint:&Self::TargetCheckpoint)->Result<()> {
        // A rollback never depends on engine health: it fences, then restores.
        let settled=if self.commit_pending {self.commit_pending=false;self.port.wait_commit()} else {Ok(())};
        let restored=self.port.restore_target(checkpoint);
        self.after_restore();
        if settled.is_err()||restored.is_err() {self.poisoned=true;}
        settled.and(restored)
    }
    fn restore_draft(&mut self,checkpoint:&Self::DraftCheckpoint)->Result<()> {
        let restored=self.port.restore_draft(checkpoint);
        self.after_restore();
        if restored.is_err() {self.poisoned=true;}
        restored
    }
    fn apply_pending(&mut self)->Result<()> {
        self.usable()?;
        // Round-start session reads (and the adaptive refill) need the prior commit.
        self.settle_commit()?;
        self.port.apply_pending()
    }
    fn verify(&mut self,position:i64,inputs:&[i32],consumed:&[i32])->Result<Self::Verified> {
        self.usable()?;
        if inputs.is_empty()||inputs.len()>self.max_t||self.live_windows!=0||self.commit_pending
            ||!matches!(self.draft,DraftStage::Idle) {return Err(Error::IdentityMismatch);}
        if inputs.iter().chain(consumed).any(|&v|v<0||v as u32>=self.vocabulary) {return Err(Error::InvalidToken);}
        let window=self.port.run_window(position,inputs,consumed)?;
        // From here a window exists: any refusal below still has to drain it.
        let t=inputs.len();
        let admission=(||{
            self.port.validate_window(&window,position,inputs)?;
            let out=self.port.window_outputs(&window);
            if out.len()!=t {return Err(Error::IdentityMismatch);}
            let mut copy=[0;MAX_T];copy[..t].copy_from_slice(out);Ok(copy)
        })();
        let outputs=match admission {Ok(o)=>o,Err(e)=>{
            if self.port.drain_window(window).is_err() {self.poisoned=true;}
            return Err(e);
        }};
        self.serial=self.serial.checked_add(1).ok_or(Error::Overflow)?;
        self.live_windows+=1;self.history_staged=None;
        let mut copy_in=[0;MAX_T];copy_in[..t].copy_from_slice(inputs);
        Ok(ServedWindow{window,owner:Rc::clone(&self.owner),serial:self.serial,position,inputs:copy_in,outputs,t,committed:None})
    }
    fn validate_verified(&self,verified:&Self::Verified,position:i64,inputs:&[i32])->Result<()> {
        self.usable()?;self.window_ok(verified)?;
        if verified.position!=position||inputs!=&verified.inputs[..verified.t] {return Err(Error::IdentityMismatch);}
        self.port.validate_window(&verified.window,position,inputs)
    }
    fn outputs<'a>(&self,verified:&'a Self::Verified)->&'a[i32] {&verified.outputs[..verified.t]}
    fn commit_verified(&mut self,verified:&mut Self::Verified,input_rows:usize)->Result<()> {
        self.usable()?;self.window_ok(verified)?;
        if verified.committed.is_some()||self.commit_pending||input_rows==0||input_rows>verified.t {return Err(Error::IdentityMismatch);}
        // Only the accepted prefix is publishable: row k+1's input must equal output k.
        if (1..input_rows).any(|k|verified.inputs[k]!=verified.outputs[k-1]) {return Err(Error::IdentityMismatch);}
        // The commit event is outstanding from the moment it is enqueued, even if
        // the enqueue itself reports uncertainty.
        self.commit_pending=true;
        if let Err(e)=self.port.commit_window(&mut verified.window,input_rows) {self.poisoned=true;return Err(e);}
        verified.committed=Some(input_rows);Ok(())
    }
    fn discard_window(&mut self)->Result<()> {
        // after the drain of the refused window, before the checkpoints' round starts again: no window may be alive, no commit outstanding
        if self.live_windows!=0||self.commit_pending {return Err(Error::IdentityMismatch);}
        let discarded=self.port.discard_window();
        if discarded.is_err() {self.poisoned=true;}
        discarded
    }
    fn drain_verified(&mut self,verified:Self::Verified)->Result<()> {
        if !Rc::ptr_eq(&self.owner,&verified.owner) {return Err(Error::IdentityMismatch);}
        self.live_windows=self.live_windows.saturating_sub(1);
        // The draft that depended on the commit event has finished by now: wait
        // the event (publishing the session) and release the window's resources.
        // Both are always attempted; the first failure is the one reported.
        let settled=self.settle_commit();
        let drained=self.port.drain_window(verified.window);
        if drained.is_err() {self.poisoned=true;}
        settled.and(drained)
    }
    fn begin_adaptation(&mut self,next_round:u64)->Result<Self::AdaptiveWork> {
        self.usable()?;if self.adaptive_pending {return Err(Error::IdentityMismatch);}
        let work=self.port.begin_adaptation(next_round)?;self.adaptive_pending=true;Ok(work)
    }
    fn join_adaptation(&mut self,work:Self::AdaptiveWork)->Result<()> {
        self.adaptive_pending=false;
        let joined=self.port.join_adaptation(work);
        if joined.is_err() {self.poisoned=true;}joined
    }
    fn wait_commit(&mut self)->Result<()> {
        if self.commit_pending {self.settle_commit()} else {Ok(())}
    }
}

/// Seed receipt for the CLI `draft_first` path; same one-shot caching.
impl<P:OriginalServePort> OriginalFirstDraftEngine<P::Seed> for OriginalServeEngine<P> {
    fn replay_first_seed_kv(&mut self,_seed:&P::Seed,t:usize,cell:i64,token:i32)->Result<()> {
        self.usable()?;
        if t!=self.max_t||cell<0||token<0||token as u32>=self.vocabulary||self.commit_pending
            ||!matches!(self.first,FirstStage::Idle)||!matches!(self.draft,DraftStage::Idle)||self.live_windows!=0 {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn full_first_seed(&mut self,seed:&P::Seed,cell:i64,token:i32,coupled:bool)->Result<DraftPick> {
        self.usable()?;
        if !matches!(self.first,FirstStage::Idle) {return Err(Error::IdentityMismatch);}
        let completion=self.port.draft_first(seed,self.max_t,cell,token,self.max_drafts,self.min_p,coupled)?;
        completion.validate(self.vocabulary,self.max_drafts.max(1),cell,0)?;
        let pick=self.cached_pick(&completion,0);
        self.first=FirstStage::Seeded{completion,next:1,cell};Ok(pick)
    }
    fn first_chain_step(&mut self,cell:i64,j:usize,previous_token:i32,_coupled:bool)->Result<DraftPick> {
        self.usable()?;
        let FirstStage::Seeded{completion,next,cell:first}=&self.first else {return Err(Error::IdentityMismatch)};
        if j!=*next||j>=completion.ids.len()||cell!=first.checked_add(j as i64).ok_or(Error::Overflow)?
            ||previous_token!=completion.ids[j-1] {return Err(Error::IdentityMismatch);}
        let pick=self.cached_pick(completion,j);
        if let FirstStage::Seeded{next,..}=&mut self.first {*next+=1;}Ok(pick)
    }
    fn drain_first_seed(&mut self)->Result<()> {
        let drained=self.port.drain_first();self.first=FirstStage::Idle;
        if drained.is_err() {self.poisoned=true;}drained
    }
}


/// Whether the adaptive speculative window is the default of the serve stack (docs/adaptive-spec.md).
pub(crate) const ADAPTIVE_DEFAULT:bool=true;

/// Original `generate` serve settings for mode17: `--spec 4` verify width, prompt lookup on
/// (`--suffix-draft 3`), which makes the MTP keep 4-wide windows (`mtp_max_t = spec`) and the
/// verifier take windows up to `spec + 2` (`kVerifyMaxT` 8), coupled draft sampling per env.
#[derive(Clone,Copy,Debug,PartialEq)]
pub(crate) struct OriginalServeSettings {
    pub(crate) max_t:usize,pub(crate) mtp_max_t:usize,pub(crate) max_context:i64,pub(crate) vocabulary:u32,
    pub(crate) suffix_min_match:usize,pub(crate) coupled:bool,
    /// `LELEKA_SPEC_ADAPTIVE`: the adaptive window policy (`original_spec_adaptive.rs`).
    pub(crate) adaptive:Option<AdaptiveConfig>,
    /// Re-run a verify window with non-finite output from its round's checkpoint (`NanGuard`); off in mode17 itself.
    pub(crate) nan_guard:NanGuard,
    /// An arm's own `spec_min_p` for the requests it serves (`fixed4@0`), overriding the harness default; `None` = the harness's.
    pub(crate) request_min_p:Option<f32>,
}
impl OriginalServeSettings {
    pub(crate) fn mode17(max_context:i64,vocabulary:u32,coupled:bool)->Self {
        const SPEC:usize=4;const SUFFIX:usize=3;
        Self{max_t:(SPEC+2).min(MAX_T),mtp_max_t:SPEC,max_context,vocabulary,suffix_min_match:SUFFIX,coupled,adaptive:None,nan_guard:NanGuard::off(),request_min_p:None}
    }
    /// Mode17 with the operator's overrides from the environment (read once per stack):
    /// `LELEKA_SPEC` (the Original's `--spec`: MTP window, verify windows up to `spec + 2`, at most 8),
    /// `LELEKA_SPEC_MTP_MAX_T` (`--mtp-max-t`, 0 = spec), `LELEKA_SPEC_SUFFIX` (`--suffix-draft`, 0 = off), and
    /// `LELEKA_SPEC_ADAPTIVE=on` (adaptive window; widest window `LELEKA_SPEC_ADAPTIVE_MAX_T`, default 8 rows, MTP chain up
    /// to `max_t - 1` drafts). Unset = mode17 exactly.
    pub(crate) fn from_environment(max_context:i64,vocabulary:u32,coupled:bool)->Self {
        let num=|name:&str|std::env::var(name).ok().and_then(|v|v.trim().parse::<usize>().ok());
        let mut s=Self::mode17(max_context,vocabulary,coupled);
        s.nan_guard=NanGuard::from_environment();
        if let Some(spec)=num("LELEKA_SPEC") {
            let spec=spec.clamp(2,MAX_T);s.max_t=(spec+2).min(MAX_T);s.mtp_max_t=spec;
        }
        if let Some(m)=num("LELEKA_SPEC_MTP_MAX_T") {s.mtp_max_t=if m==0 {s.max_t.min(s.mtp_max_t)} else {m.min(s.max_t)};}
        if let Some(n)=num("LELEKA_SPEC_SUFFIX") {s.suffix_min_match=n;}
        let explicit=std::env::var("LELEKA_SPEC_ADAPTIVE").ok();
        if Self::adaptive_wanted(explicit.as_deref(),std::env::var_os("LELEKA_SPEC").is_some()) {
            let max_t=num("LELEKA_SPEC_ADAPTIVE_MAX_T").unwrap_or(MAX_T).clamp(2,MAX_T);
            s.max_t=max_t;s.mtp_max_t=max_t;
            s.adaptive=Some(AdaptiveConfig::new(max_t,max_t-1).from_environment());
        }
        s
    }
    /// Adaptive window or the fixed mode17 window: an explicit `LELEKA_SPEC_ADAPTIVE` (`on`/`1`/`yes` or `off`/`0`/`no`) decides; otherwise
    /// a fixed `LELEKA_SPEC=N` means the fixed window and nothing set means [`ADAPTIVE_DEFAULT`].
    pub(crate) fn adaptive_wanted(explicit:Option<&str>,fixed_spec_set:bool)->bool {
        match explicit {
            Some("on"|"1"|"yes")=>true,
            Some("off"|"0"|"no")=>false,
            _=>!fixed_spec_set&&ADAPTIVE_DEFAULT,
        }
    }
    /// `STRATA_SPEC_COUPLED`: set, non-empty and not "0" (read once by the operator, not per request).
    pub(crate) fn coupled_from_environment()->bool {
        std::env::var("STRATA_SPEC_COUPLED").is_ok_and(|v|!v.is_empty()&&v!="0")
    }
    /// `LELEKA_SPEC_ARMS=fixed3,fixed4,fixed6,adaptive`: named window policies one process can switch between per request (an
    /// A/B inside one model load, same tier and caches). `fixedN` is the Original's `--spec N` (suffix 3), `adaptive` the
    /// adaptive window; the verifier is built for the widest arm. Empty when unset.
    pub(crate) fn arms_from_environment(max_context:i64,vocabulary:u32,coupled:bool)->Vec<(String,Self)> {
        let Ok(list)=std::env::var("LELEKA_SPEC_ARMS") else {return Vec::new()};
        let base=Self::from_environment(max_context,vocabulary,coupled);
        let mut arms=Vec::new();
        for entry in list.split(',').map(str::trim).filter(|l|!l.is_empty()) {
            // `name@MIN_P` pins the arm's request floor; `+flag` suffixes (`adaptive@0+tail7`) are the replay harness's, the label keeps them
            let main=entry.split_once('+').map_or(entry,|(m,_)|m);
            let (label,min_p)=match main.split_once('@') {
                Some((l,p))=>(l,p.parse::<f32>().ok()),
                None=>(main,None),
            };
            let mut s=base;s.adaptive=None;s.request_min_p=min_p;
            if let Some(n)=label.strip_prefix("fixed").and_then(|n|n.parse::<usize>().ok()) {
                let n=n.clamp(2,MAX_T);s.max_t=(n+2).min(MAX_T);s.mtp_max_t=n;s.suffix_min_match=3;
            } else if label=="adaptive" {
                s.max_t=MAX_T;s.mtp_max_t=MAX_T;s.suffix_min_match=3;
                s.adaptive=Some(AdaptiveConfig::new(MAX_T,MAX_T-1).from_environment());
            } else {continue;}
            arms.push((entry.to_owned(),s));
        }
        arms
    }
    /// The same policy for a verifier that records windows only up to `cap` rows (a window graph did not fit in device memory): the
    /// widest window, the MTP chain and the adaptive policy's bounds are cut to it, everything else is unchanged.
    pub(crate) fn with_window_cap(mut self,cap:usize)->Self {
        let cap=cap.clamp(1,MAX_T);
        self.max_t=self.max_t.min(cap);self.mtp_max_t=self.mtp_max_t.min(self.max_t);
        if let Some(a)=self.adaptive.as_mut() {a.max_t=a.max_t.min(self.max_t);a.max_drafts=a.max_drafts.min(a.max_t.saturating_sub(1));}
        self
    }
    /// Draft cap the engine shares with the controller's `DraftPreparation`.
    pub(crate) fn max_drafts(&self)->usize {self.mtp_max_t.min(self.max_t).saturating_sub(1)}
    /// The width the MTP drafter is LOADED with: generate.cpp rewrites `o.spec` to the verify width (`min(spec+2, 8)`, line 1537)
    /// before `mtp.load(..., o.spec, ...)` (line 2610), so the drafter accepts every window the verifier runs (suffix drafts go up to
    /// `max_t`) while its own chain stays capped by `max_drafts()` (`set_max_drafts(S_mtp - 1)`). Loading it at `mtp_max_t` made every
    /// window wider than that fail `draft` (`T > max_t_`) with InvalidQwenShape.
    pub(crate) fn mtp_load_t(&self)->usize {self.max_t}
    /// The one production call of `OriginalSpecController::new`.
    pub(crate) fn controller(&self)->Result<OriginalSpecController> {
        OriginalSpecController::new(SpecConfig::new(self.max_t,self.mtp_max_t,self.max_context,self.vocabulary,
            self.suffix_min_match,self.coupled)?.with_adaptive(self.adaptive).with_nan_guard(self.nan_guard))
    }
}

#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(crate) enum ServeStop {Eos,Length,Context}
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(crate) struct ServeOutcome {pub(crate) stop:ServeStop,pub(crate) produced:usize,pub(crate) rounds:usize}

/// generate.cpp's serve loop for one request: begin, then verify/commit, emit the committed
/// tokens, finish the round (draft + adaptive join + drain), repeat; `finish_request` waits the
/// last commit before anything reads the session. `emit` runs only AFTER the commit succeeded.
pub(crate) fn serve_request<E:OriginalSpecEngine>(controller:&mut OriginalSpecController,engine:&mut E,
    prompt:&[i32],max_new:usize,min_p:f32,eos:&[i32],mut emit:impl FnMut(&[i32])->Result<()>,
    mut cancel:impl FnMut()->bool,mut clock_ms:impl FnMut()->f64)->std::result::Result<ServeOutcome,SpecError> {
    let begin_span=super::original_serve_profile::span("ctrl.begin_request");
    controller.begin_request(prompt,max_new,min_p,eos)?;
    drop(begin_span);
    let (mut produced,mut rounds,mut stop)=(0usize,0usize,None);
    let looped=(||->std::result::Result<(),SpecError> {
        while !controller.finished() {
            let started=clock_ms();
            let vc_span=super::original_serve_profile::span("round.verify_commit");
            let Some(round)=controller.verify_commit(engine,&mut cancel)? else {break};
            drop(vc_span);
            let emit_span=super::original_serve_profile::span("round.emit");
            let emitted=emit(round.tokens());
            drop(emit_span);
            produced+=round.tokens().len();rounds+=1;
            if round.stopped_on_eos() {stop=Some(ServeStop::Eos);}
            // A failed emit still finishes the round (drain + join) before reporting.
            let fr_span=super::original_serve_profile::span("round.finish");
            let finished=controller.finish_round(engine,round,||clock_ms()-started,&mut cancel);
            drop(fr_span);
            emitted?;finished?;
        }
        Ok(())
    })();
    if let Err(e)=looped {
        // Close the request best-effort (waits the last commit) so the controller is reusable
        // unless a restore/finish failure already marked it failed.
        let _=controller.finish_request(engine);return Err(e);
    }
    controller.finish_request(engine)?;
    let stop=stop.unwrap_or(if produced>=max_new {ServeStop::Length} else {ServeStop::Context});
    Ok(ServeOutcome{stop,produced,rounds})
}


/// Bring-up diagnostic: logs every port call and its outcome. Remove together with the DBG lines.
pub(crate) struct TracePort<P>(pub P);
fn tr_port<T>(name: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let started = std::time::Instant::now();
    let r = f();
    if crate::bringup_trace_enabled() {
        let state = match &r { Ok(_) => "ok".to_string(), Err(e) => format!("ERR {e:?}") };
        eprintln!("DBG[{:.0}s] port.{name} {:.3}ms -> {state}", crate::qwen_forward::original_serve_stack::dbg_el(),
            started.elapsed().as_secs_f64() * 1e3);
    }
    r
}
impl<P: OriginalServePort> OriginalServePort for TracePort<P> {
    type Window = P::Window;
    type Seed = P::Seed;
    type TargetCheckpoint = P::TargetCheckpoint;
    type DraftCheckpoint = P::DraftCheckpoint;
    type Adaptive = P::Adaptive;
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> { tr_port("validate_current", || self.0.validate_current(consumed, input, position)) }
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint> { tr_port("checkpoint_target", || self.0.checkpoint_target()) }
    fn checkpoint_draft(&self) -> Result<Self::DraftCheckpoint> { tr_port("checkpoint_draft", || self.0.checkpoint_draft()) }
    fn restore_target(&mut self, c: &Self::TargetCheckpoint) -> Result<()> { tr_port("restore_target", || self.0.restore_target(c)) }
    fn restore_draft(&mut self, c: &Self::DraftCheckpoint) -> Result<()> { tr_port("restore_draft", || self.0.restore_draft(c)) }
    fn apply_pending(&mut self) -> Result<()> { tr_port("apply_pending", || self.0.apply_pending()) }
    fn run_window(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<Self::Window> {
        crate::bringup_trace!("DBG port.run_window position={position} inputs={inputs:?} consumed_len={}", consumed.len());
        tr_port("run_window", || self.0.run_window(position, inputs, consumed))
    }
    fn validate_window(&self, window: &Self::Window, position: i64, inputs: &[i32]) -> Result<()> { tr_port("validate_window", || self.0.validate_window(window, position, inputs)) }
    fn window_outputs<'a>(&self, window: &'a Self::Window) -> &'a [i32] { self.0.window_outputs(window) }
    fn commit_window(&mut self, window: &mut Self::Window, keep: usize) -> Result<()> { tr_port("commit_window", || self.0.commit_window(window, keep)) }
    fn wait_commit(&mut self) -> Result<()> { tr_port("wait_commit", || self.0.wait_commit()) }
    fn drain_window(&mut self, window: Self::Window) -> Result<()> { tr_port("drain_window", || self.0.drain_window(window)) }
    fn discard_window(&mut self) -> Result<()> { tr_port("discard_window", || self.0.discard_window()) }
    fn begin_adaptation(&mut self, next_round: u64) -> Result<Self::Adaptive> { tr_port("begin_adaptation", || self.0.begin_adaptation(next_round)) }
    fn join_adaptation(&mut self, work: Self::Adaptive) -> Result<()> { tr_port("join_adaptation", || self.0.join_adaptation(work)) }
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()> { tr_port("stage_draft_history", || self.0.stage_draft_history(consumed, next)) }
    #[allow(clippy::too_many_arguments)]
    fn draft_committed(&mut self, window: &Self::Window, position: i64, accepted_row: usize, outputs: &[i32], max_drafts: usize, min_p: f32, coupled: bool) -> Result<DraftCompletion> {
        tr_port("draft_committed", || self.0.draft_committed(window, position, accepted_row, outputs, max_drafts, min_p, coupled))
    }
    fn drain_draft(&mut self) -> Result<()> { tr_port("drain_draft", || self.0.drain_draft()) }
    #[allow(clippy::too_many_arguments)]
    fn draft_first(&mut self, seed: &Self::Seed, t: usize, cell: i64, token: i32, max_drafts: usize, min_p: f32, coupled: bool) -> Result<DraftCompletion> {
        tr_port("draft_first", || self.0.draft_first(seed, t, cell, token, max_drafts, min_p, coupled))
    }
    fn drain_first(&mut self) -> Result<()> { tr_port("drain_first", || self.0.drain_first()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::original_spec_controller::{NanGuard,OriginalSpecController,SpecConfig,SpecError};
    use super::super::original_spec_draft::DraftPreparation;
    use std::cell::RefCell;

    const VOCAB:u32=1000;
    fn model(x:i32)->i32 {(x*5+1)%997}

    #[derive(Default)]
    struct World {
        /// committed target tokens (the session prefix), including the current input.
        committed:Vec<i32>,events:Vec<String>,commit_waits:usize,
        fail:Option<&'static str>,fail_restore:Option<&'static str>,
        /// tokens the "MTP" drafts: chain of the model, shifted by `skew` to force rejections
        skew:i32,sampler_cell:i64,
        /// the highest cell (+1) a verify window row or a draft touched
        max_end:i64,
    }
    struct Win {inputs:Vec<i32>,outputs:Vec<i32>,position:i64}
    struct Fake {w:Rc<RefCell<World>>,pending_commit:Option<usize>,pending_position:i64}
    impl Fake {
        fn new(prompt:&[i32])->(Self,Rc<RefCell<World>>) {
            let w=Rc::new(RefCell::new(World{committed:prompt.to_vec(),..Default::default()}));
            (Self{w:Rc::clone(&w),pending_commit:None,pending_position:0},w)
        }
        fn log(&self,s:impl Into<String>) {self.w.borrow_mut().events.push(s.into());}
        fn fails(&self,what:&str)->bool {self.w.borrow().fail==Some(what)}
    }
    impl OriginalServePort for Fake {
        type Window=Win;type Seed=i32;type TargetCheckpoint=(Vec<i32>,i64);type DraftCheckpoint=i64;type Adaptive=u64;
        fn validate_current(&self,consumed:&[i32],input:i32,position:i64)->Result<()> {
            let w=self.w.borrow();
            if w.committed.len() as i64!=position+1||&w.committed[..consumed.len()]!=consumed||w.committed[position as usize]!=input {return Err(Error::IdentityMismatch);}
            Ok(())
        }
        fn checkpoint_target(&self)->Result<Self::TargetCheckpoint> {
            if self.pending_commit.is_some() {return Err(Error::CudaExecution);}
            let w=self.w.borrow();Ok((w.committed.clone(),w.sampler_cell))
        }
        fn checkpoint_draft(&self)->Result<i64> {self.log("ckpt-draft");Ok(self.w.borrow().committed.len() as i64)}
        fn restore_target(&mut self,c:&Self::TargetCheckpoint)->Result<()> {
            self.log("restore-target");
            if self.w.borrow().fail_restore==Some("target") {return Err(Error::CudaExecution);}
            let mut w=self.w.borrow_mut();w.committed=c.0.clone();w.sampler_cell=c.1;Ok(())
        }
        fn restore_draft(&mut self,_:&i64)->Result<()> {
            self.log("restore-draft");
            if self.w.borrow().fail_restore==Some("draft") {return Err(Error::CudaExecution);}Ok(())
        }
        fn apply_pending(&mut self)->Result<()> {self.log("apply-pending");Ok(())}
        fn run_window(&mut self,position:i64,inputs:&[i32],consumed:&[i32])->Result<Win> {
            self.log(format!("run t={} consumed={}",inputs.len(),consumed.len()));
            if self.fails("run") {return Err(Error::CudaExecution);}
            // the window must see the committed branch (async commit already published)
            let outputs:Vec<i32>=inputs.iter().map(|&x|model(x)).collect();
            self.w.borrow_mut().sampler_cell=position+inputs.len() as i64;
            {let mut w=self.w.borrow_mut();w.max_end=w.max_end.max(position+inputs.len() as i64);}
            Ok(Win{inputs:inputs.to_vec(),outputs,position})
        }
        fn validate_window(&self,w:&Win,position:i64,inputs:&[i32])->Result<()> {
            if self.fails("validate") {return Err(Error::NonFinite);}
            if w.position!=position||w.inputs!=inputs {return Err(Error::IdentityMismatch);}Ok(())
        }
        fn window_outputs<'a>(&self,w:&'a Win)->&'a[i32] {if self.fails("short") {&w.outputs[..1]} else {&w.outputs}}
        fn commit_window(&mut self,w:&mut Win,keep:usize)->Result<()> {
            self.log(format!("commit keep={keep}"));
            if self.fails("commit") {return Err(Error::CudaExecution);}
            self.pending_commit=Some(keep);self.pending_position=w.position;
            // the published prefix is visible only after wait_commit
            Ok(())
        }
        fn wait_commit(&mut self)->Result<()> {
            if self.pending_commit.take().is_some() {
                self.log("wait-commit");self.w.borrow_mut().commit_waits+=1;
                if self.fails("wait") {return Err(Error::CudaExecution);}
                    }
            Ok(())
        }
        fn drain_window(&mut self,_:Win)->Result<()> {self.log("drain-window");if self.fails("drain") {Err(Error::CudaExecution)} else {Ok(())}}
        fn discard_window(&mut self)->Result<()> {self.log("discard-window");if self.fails("discard") {Err(Error::CudaExecution)} else {Ok(())}}
        fn begin_adaptation(&mut self,r:u64)->Result<u64> {self.log(format!("begin-adapt {r}"));if self.fails("begin") {Err(Error::CudaExecution)} else {Ok(r)}}
        fn join_adaptation(&mut self,r:u64)->Result<()> {self.log(format!("join-adapt {r}"));if self.fails("join") {Err(Error::CudaExecution)} else {Ok(())}}
        fn stage_draft_history(&mut self,consumed:&[i32],next:i32)->Result<()> {self.log(format!("history {} {next}",consumed.len()));Ok(())}
        fn draft_committed(&mut self,w:&Win,position:i64,a:usize,outputs:&[i32],max_drafts:usize,min_p:f32,_coupled:bool)->Result<DraftCompletion> {
            self.log(format!("draft a={a}"));
            if self.fails("draft") {return Err(Error::CudaExecution);}
            let skew=self.w.borrow().skew;
            let mut ids=vec![(model(outputs[a])+skew).rem_euclid(997)];let mut probs=vec![0.9f32];
            while ids.len()<max_drafts.max(1)&&probs[ids.len()-1]>=min_p {
                let last=*ids.last().unwrap();ids.push(model(last));probs.push(0.9);
            }
            let _=w;
            {let mut wd=self.w.borrow_mut();wd.max_end=wd.max_end.max(position+a as i64+ids.len() as i64);}
            Ok(DraftCompletion{ids,probabilities:probs,first_cell:position+a as i64,accepted_row:a})
        }
        fn drain_draft(&mut self)->Result<()> {self.log("drain-draft");Ok(())}
        fn draft_first(&mut self,_:&i32,_t:usize,cell:i64,token:i32,max_drafts:usize,min_p:f32,_c:bool)->Result<DraftCompletion> {
            self.log("draft-first");
            let mut ids=vec![model(token)];let mut probs=vec![0.9f32];
            while ids.len()<max_drafts.max(1)&&probs[ids.len()-1]>=min_p {let l=*ids.last().unwrap();ids.push(model(l));probs.push(0.9);}
            Ok(DraftCompletion{ids,probabilities:probs,first_cell:cell,accepted_row:0})
        }
        fn drain_first(&mut self)->Result<()> {self.log("drain-first");Ok(())}
    }

    fn engine(prompt:&[i32],max_t:usize)->(OriginalServeEngine<Fake>,Rc<RefCell<World>>) {
        let (f,w)=Fake::new(prompt);
        (OriginalServeEngine::new(f,VOCAB,max_t,max_t-1).unwrap(),w)
    }
    fn events(w:&Rc<RefCell<World>>)->Vec<String> {w.borrow().events.clone()}
    fn idx(e:&[String],needle:&str)->usize {e.iter().position(|s|s.starts_with(needle)).unwrap_or_else(||panic!("missing {needle} in {e:?}"))}
    fn prompt() -> Vec<i32> {vec![11,model(11),model(model(11))]}

    /// Drive one window by hand the way the controller does (verify, commit).
    fn verify_commit(e:&mut OriginalServeEngine<Fake>,p:i64,inputs:&[i32],consumed:&[i32],keep:usize)->ServedWindow<Win> {
        e.apply_pending().unwrap();
        let mut v=e.verify(p,inputs,consumed).unwrap();
        e.commit_verified(&mut v,keep).unwrap();v
    }

    #[test]
    fn constructor_validates_dimensions() {
        let (f,_)=Fake::new(&prompt());
        assert!(OriginalServeEngine::new(f,0,4,3).is_err());
        let (f,_)=Fake::new(&prompt());
        assert!(OriginalServeEngine::new(f,VOCAB,0,0).is_err());
        let (f,_)=Fake::new(&prompt());
        assert!(OriginalServeEngine::new(f,VOCAB,4,4).is_err());
        let (f,_)=Fake::new(&prompt());
        assert!(OriginalServeEngine::new(f,VOCAB,4,3).is_ok());
    }

    #[test]
    fn verify_returns_all_t_outputs_and_requires_a_drained_window() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        let consumed=&p[..2];let input=p[2];
        let mut v=e.verify(2,&[input],consumed).unwrap();
        assert_eq!(e.outputs(&v),&[model(input)]);
        e.validate_verified(&v,2,&[input]).unwrap();
        assert_eq!(e.validate_verified(&v,3,&[input]),Err(Error::IdentityMismatch));
        assert_eq!(e.validate_verified(&v,2,&[input+1]),Err(Error::IdentityMismatch));
        // a second window while one is live is refused before anything runs
        let runs=events(&w).iter().filter(|s|s.starts_with("run")).count();
        assert_eq!(e.verify(2,&[input],consumed).err(),Some(Error::IdentityMismatch));
        assert_eq!(events(&w).iter().filter(|s|s.starts_with("run")).count(),runs);
        e.commit_verified(&mut v,1).unwrap();
        assert_eq!(v.committed_rows(),Some(1));
        e.drain_verified(v).unwrap();
        e.wait_commit().unwrap();
    }

    #[test]
    fn out_of_range_tokens_never_reach_the_port() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        assert_eq!(e.verify(2,&[VOCAB as i32],&p[..2]).err(),Some(Error::InvalidToken));
        assert_eq!(e.verify(2,&[5],&[-1]).err(),Some(Error::InvalidToken));
        assert!(!events(&w).iter().any(|s|s.starts_with("run")));
        assert_eq!(e.verify(2,&[],&p[..2]).err(),Some(Error::IdentityMismatch));
        assert_eq!(e.verify(2,&[1,2,3,4,5],&p[..2]).err(),Some(Error::IdentityMismatch));
    }

    #[test]
    fn a_short_or_invalid_window_is_drained_not_leaked() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        w.borrow_mut().fail=Some("short");
        assert_eq!(e.verify(2,&[p[2],model(p[2])],&p[..2]).err(),Some(Error::IdentityMismatch));
        assert!(events(&w).iter().any(|s|s=="drain-window"));
        w.borrow_mut().fail=Some("validate");
        assert_eq!(e.verify(2,&[p[2]],&p[..2]).err(),Some(Error::NonFinite));
        w.borrow_mut().fail=None;
        // nothing left live: a clean window works again
        let v=e.verify(2,&[p[2]],&p[..2]).unwrap();e.drain_verified(v).unwrap();
        assert!(!e.is_poisoned());
    }

    #[test]
    fn commit_checks_the_accepted_prefix_and_only_once() {
        let p=prompt();let (mut e,_)=engine(&p,4);
        let a=p[2];let good=model(a);
        let mut v=e.verify(2,&[a,good,good+1],&p[..2]).unwrap();
        // row 2's input (good+1) != output 1 (model(good)) so keep=3 is not a legal prefix
        assert_eq!(e.commit_verified(&mut v,3),Err(Error::IdentityMismatch));
        assert_eq!(e.commit_verified(&mut v,0),Err(Error::IdentityMismatch));
        assert_eq!(e.commit_verified(&mut v,4),Err(Error::IdentityMismatch));
        e.commit_verified(&mut v,2).unwrap();
        assert_eq!(e.commit_verified(&mut v,2),Err(Error::IdentityMismatch));
        e.drain_verified(v).unwrap();e.wait_commit().unwrap();
    }

    #[test]
    fn commit_is_asynchronous_and_the_window_drain_waits_for_its_event() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        let v=verify_commit(&mut e,2,&[p[2]],&p[..2],1);
        assert!(e.commit_pending());
        // checkpoints and validation refuse to read the session mid-commit
        assert_eq!(e.checkpoint_target().err(),Some(Error::IdentityMismatch));
        assert_eq!(e.checkpoint_draft().err(),Some(Error::IdentityMismatch));
        assert_eq!(e.validate_current(&p[..2],p[2],2),Err(Error::IdentityMismatch));
        assert_eq!(w.borrow().commit_waits,0);
        // the draft (event-dependent) runs before the drain; the drain waits + publishes
        e.drain_verified(v).unwrap();
        assert_eq!(w.borrow().commit_waits,1);
        assert!(!e.commit_pending());
        let ev=events(&w);
        assert!(idx(&ev,"wait-commit")<idx(&ev,"drain-window"),"{ev:?}");
        e.checkpoint_target().unwrap();
        // finish_request's wait_commit with nothing pending is a no-op
        e.wait_commit().unwrap();
        assert_eq!(w.borrow().commit_waits,1);
    }

    #[test]
    fn a_new_window_cannot_start_over_an_unwaited_commit_or_live_window() {
        let p=prompt();let (mut e,_)=engine(&p,4);
        let v=verify_commit(&mut e,2,&[p[2]],&p[..2],1);
        assert_eq!(e.verify(3,&[model(p[2])],&p[..3]).err(),Some(Error::IdentityMismatch));
        e.drain_verified(v).unwrap();
        e.verify(3,&[model(p[2])],&p[..3]).map(|v|e.drain_verified(v)).unwrap().unwrap();
    }

    #[test]
    fn a_failed_commit_wait_poisons_the_engine_and_still_drains_the_window() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        let v=verify_commit(&mut e,2,&[p[2]],&p[..2],1);
        w.borrow_mut().fail=Some("wait");
        assert!(e.drain_verified(v).is_err());
        assert!(e.is_poisoned());
        assert!(events(&w).iter().any(|s|s=="drain-window"),"the window must be released even when the wait fails");
        assert_eq!(e.apply_pending().err(),Some(Error::IdentityMismatch));
        assert_eq!(e.verify(3,&[1],&p[..3]).err(),Some(Error::IdentityMismatch));
    }

    #[test]
    fn a_failed_commit_enqueue_leaves_the_event_outstanding_and_poisons() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        let mut v=e.verify(2,&[p[2]],&p[..2]).unwrap();
        w.borrow_mut().fail=Some("commit");
        assert!(e.commit_verified(&mut v,1).is_err());
        assert!(e.is_poisoned()&&e.commit_pending());
        // rollback still works and fences the unknown commit first
        w.borrow_mut().fail=None;
        let ckpt=(p.clone(),0i64);
        e.restore_target(&ckpt).unwrap();
        assert!(!e.commit_pending());
        let _=e.drain_verified(v);
    }

    #[test]
    fn draft_requires_the_commit_before_and_the_literal_stage_order() {
        let p=prompt();let (mut e,_)=engine(&p,2);
        let a=p[2];
        let mut v=e.verify(2,&[a],&p[..2]).unwrap();
        let outs=e.outputs(&v).to_vec();
        // before commit: no replay
        assert_eq!(e.replay_target_kv(&v,2,&outs).err(),Some(Error::IdentityMismatch));
        e.commit_verified(&mut v,1).unwrap();
        // wrong position / wrong outputs
        assert_eq!(e.replay_target_kv(&v,3,&outs).err(),Some(Error::IdentityMismatch));
        assert_eq!(e.replay_target_kv(&v,2,&[outs[0]+1]).err(),Some(Error::IdentityMismatch));
        // seed before replay is refused
        assert_eq!(e.full_target_seed(&v,0,2,outs[0],false).err(),Some(Error::IdentityMismatch));
        e.replay_target_kv(&v,2,&outs).unwrap();
        // a second replay without drain
        assert_eq!(e.replay_target_kv(&v,2,&outs).err(),Some(Error::IdentityMismatch));
        // seed row must be the accepted row, cell p+a, token the verified output
        assert_eq!(e.full_target_seed(&v,1,3,outs[0],false).err(),Some(Error::IdentityMismatch));
        assert_eq!(e.full_target_seed(&v,0,3,outs[0],false).err(),Some(Error::IdentityMismatch));
        assert_eq!(e.full_target_seed(&v,0,2,outs[0]+1,false).err(),Some(Error::IdentityMismatch));
        let pick=e.full_target_seed(&v,0,2,outs[0],false).unwrap();
        assert_eq!(pick.token,model(outs[0]));
        e.drain_draft().unwrap();e.drain_verified(v).unwrap();
    }

    #[test]
    fn chain_steps_are_served_from_the_one_shot_completion_with_cell_and_token_checks() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        let a=p[2];
        let mut v=e.verify(2,&[a],&p[..2]).unwrap();
        let outs=e.outputs(&v).to_vec();e.commit_verified(&mut v,1).unwrap();
        e.replay_target_kv(&v,2,&outs).unwrap();
        let s=e.full_target_seed(&v,0,2,outs[0],false).unwrap();
        // chain: cell p+a+j, previous token must be the previous pick
        assert_eq!(e.full_chain_step(4,2,s.token,false).err(),Some(Error::IdentityMismatch));
        assert_eq!(e.full_chain_step(3,1,s.token+1,false).err(),Some(Error::IdentityMismatch));
        let c1=e.full_chain_step(3,1,s.token,false).unwrap();
        assert_eq!(c1.token,model(s.token));
        let c2=e.full_chain_step(4,2,c1.token,false).unwrap();
        assert_eq!(c2.token,model(c1.token));
        // the one-shot draft ran once
        assert_eq!(events(&w).iter().filter(|s|s.starts_with("draft a=")).count(),1);
        e.drain_draft().unwrap();e.drain_verified(v).unwrap();
    }

    #[test]
    fn running_past_the_one_shot_completion_is_refused() {
        let p=prompt();let (mut e,_)=engine(&p,2);
        let a=p[2];
        let mut v=e.verify(2,&[a],&p[..2]).unwrap();
        let outs=e.outputs(&v).to_vec();e.commit_verified(&mut v,1).unwrap();
        e.replay_target_kv(&v,2,&outs).unwrap();
        let s=e.full_target_seed(&v,0,2,outs[0],false).unwrap();
        // max_t=2 -> one draft only
        assert_eq!(e.full_chain_step(3,1,s.token,false).err(),Some(Error::IdentityMismatch));
        e.drain_draft().unwrap();e.drain_verified(v).unwrap();
    }

    #[test]
    fn coupled_draft_needs_this_windows_staged_history() {
        let p=prompt();let (mut e,w)=engine(&p,2);
        let a=p[2];
        let mut v=e.verify(2,&[a],&p[..2]).unwrap();
        let outs=e.outputs(&v).to_vec();e.commit_verified(&mut v,1).unwrap();
        e.replay_target_kv(&v,2,&outs).unwrap();
        assert_eq!(e.full_target_seed(&v,0,2,outs[0],true).err(),Some(Error::IdentityMismatch));
        e.stage_coupled_history(&p[..3],outs[0]).unwrap();
        assert!(events(&w).iter().any(|s|s.starts_with("history 3")));
        e.full_target_seed(&v,0,2,outs[0],true).unwrap();
        e.drain_draft().unwrap();e.drain_verified(v).unwrap();
        // a staged history never carries into the next window
        e.apply_pending().unwrap();
        let mut v2=e.verify(3,&[outs[0]],&p[..3]).unwrap();
        let o2=e.outputs(&v2).to_vec();e.commit_verified(&mut v2,1).unwrap();
        e.replay_target_kv(&v2,3,&o2).unwrap();
        assert_eq!(e.full_target_seed(&v2,0,3,o2[0],true).err(),Some(Error::IdentityMismatch));
        e.stage_coupled_history(&p[..3],-1).err();
        e.drain_draft().unwrap();e.drain_verified(v2).unwrap();
    }

    #[test]
    fn stopping_the_chain_without_a_literal_reason_is_detected_at_drain() {
        let p=prompt();let (mut e,_)=engine(&p,4);
        let mut v=e.verify(2,&[p[2]],&p[..2]).unwrap();
        let outs=e.outputs(&v).to_vec();e.commit_verified(&mut v,1).unwrap();
        e.replay_target_kv(&v,2,&outs).unwrap();
        e.full_target_seed(&v,0,2,outs[0],false).unwrap();
        // 3 picks were produced at min_p 0 and the cap is 3: stopping after one is not literal
        assert_eq!(e.drain_draft().err(),Some(Error::IdentityMismatch));
        e.drain_verified(v).unwrap();
    }

    #[test]
    fn a_confidence_stop_matches_the_floor() {
        let p=prompt();let (mut e,_)=engine(&p,4);
        e.set_min_p(0.95).unwrap();
        let mut v=e.verify(2,&[p[2]],&p[..2]).unwrap();
        let outs=e.outputs(&v).to_vec();e.commit_verified(&mut v,1).unwrap();
        e.replay_target_kv(&v,2,&outs).unwrap();
        // the fake's first pick has probability 0.9 < 0.95, so it is the only one
        let s=e.full_target_seed(&v,0,2,outs[0],false).unwrap();
        assert!(s.probability<0.95);
        e.drain_draft().unwrap();e.drain_verified(v).unwrap();
        assert_eq!(e.set_min_p(f32::NAN).err(),Some(Error::InvalidDimension));
    }

    #[test]
    fn stage_history_rejects_invalid_tokens_before_the_port() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        assert_eq!(e.stage_coupled_history(&p,-1),Err(Error::InvalidToken));
        assert_eq!(e.stage_coupled_history(&[VOCAB as i32],1),Err(Error::InvalidToken));
        assert!(!events(&w).iter().any(|s|s.starts_with("history")));
    }

    #[test]
    fn a_receipt_from_another_engine_is_refused() {
        let p=prompt();let (mut e1,_)=engine(&p,4);let (mut e2,_)=engine(&p,4);
        let mut v=e1.verify(2,&[p[2]],&p[..2]).unwrap();
        assert_eq!(e2.validate_verified(&v,2,&[p[2]]),Err(Error::IdentityMismatch));
        assert_eq!(e2.commit_verified(&mut v,1),Err(Error::IdentityMismatch));
        assert_eq!(e2.replay_target_kv(&v,2,&[0]).err(),Some(Error::IdentityMismatch));
        assert_eq!(e2.drain_verified(v).err(),Some(Error::IdentityMismatch));
    }

    #[test]
    fn adaptive_work_pairs_begin_and_join() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        let work=e.begin_adaptation(1).unwrap();
        assert_eq!(e.begin_adaptation(2).err(),Some(Error::IdentityMismatch));
        e.join_adaptation(work).unwrap();
        let work=e.begin_adaptation(2).unwrap();e.join_adaptation(work).unwrap();
        assert!(events(&w).iter().filter(|s|s.starts_with("begin-adapt")).count()==2);
        w.borrow_mut().fail=Some("begin");
        assert!(e.begin_adaptation(3).is_err());
        w.borrow_mut().fail=Some("join");
        w.borrow_mut().fail=None;let work=e.begin_adaptation(3).unwrap();
        w.borrow_mut().fail=Some("join");
        assert!(e.join_adaptation(work).is_err());
        assert!(e.is_poisoned());
    }

    #[test]
    fn restore_attempts_do_not_depend_on_engine_health_and_reset_draft_state() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        let tc=e.checkpoint_target().unwrap();let dc=e.checkpoint_draft().unwrap();
        let mut v=e.verify(2,&[p[2]],&p[..2]).unwrap();
        let outs=e.outputs(&v).to_vec();e.commit_verified(&mut v,1).unwrap();
        e.replay_target_kv(&v,2,&outs).unwrap();
        // roll back both
        assert_eq!(w.borrow().sampler_cell,3,"the window advanced the sampler counter");
        e.restore_target(&tc).unwrap();e.restore_draft(&dc).unwrap();
        assert_eq!(w.borrow().sampler_cell,tc.1,"rollback restores the sampled history/counter");
        assert!(!e.commit_pending());
        let ev=events(&w);
        assert!(idx(&ev,"wait-commit")<idx(&ev,"restore-target"),"{ev:?}");
        // the stale draft stage is gone: the receipt cannot seed anymore
        assert_eq!(e.full_target_seed(&v,0,2,outs[0],false).err(),Some(Error::IdentityMismatch));
        let _=e.drain_verified(v);
        // a failing target restore still lets the draft restore run and poisons
        w.borrow_mut().fail_restore=Some("target");
        assert!(e.restore_target(&tc).is_err());
        assert!(e.is_poisoned());
        w.borrow_mut().fail_restore=None;
        // a poisoned engine still performs rollbacks (fail closed for new work only)
        e.restore_draft(&dc).unwrap();
        assert_eq!(e.verify(2,&[1],&p[..2]).err(),Some(Error::IdentityMismatch));
    }

    #[test]
    fn a_refused_window_is_taken_back_only_after_it_drained_and_a_failed_take_back_poisons() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        let v=e.verify(2,&[p[2]],&p[..2]).unwrap();
        // the window is still alive: nothing may be taken back under it
        assert_eq!(e.discard_window().err(),Some(Error::IdentityMismatch));
        assert!(!events(&w).iter().any(|s|s=="discard-window"));
        e.drain_verified(v).unwrap();
        e.discard_window().unwrap();
        assert!(idx(&events(&w),"drain-window")<idx(&events(&w),"discard-window"));
        assert!(!e.is_poisoned());
        // the rows can be staged again at the same position
        let v=e.verify(2,&[p[2]],&p[..2]).unwrap();e.drain_verified(v).unwrap();
        w.borrow_mut().fail=Some("discard");
        assert_eq!(e.discard_window().err(),Some(Error::CudaExecution));
        assert!(e.is_poisoned(),"a window that could not be taken back leaves the engine unusable");
    }

    #[test]
    fn first_draft_path_is_cached_and_drains() {
        let p=prompt();let (mut e,w)=engine(&p,4);
        e.replay_first_seed_kv(&7,4,10,p[0]).unwrap();
        // staging twice is refused
        assert_eq!(e.replay_first_seed_kv(&7,4,10,p[0]).ok(),Some(()));
        let s=e.full_first_seed(&7,10,p[0],false).unwrap();
        assert_eq!(s.token,model(p[0]));
        let c=e.first_chain_step(11,1,s.token,false).unwrap();
        assert_eq!(c.token,model(s.token));
        assert_eq!(e.first_chain_step(13,2,c.token,false).err(),Some(Error::IdentityMismatch));
        e.drain_first_seed().unwrap();
        assert!(events(&w).iter().any(|s|s=="drain-first"));
        // wrong window size is refused
        assert_eq!(e.replay_first_seed_kv(&7,3,10,p[0]).err(),Some(Error::IdentityMismatch));
    }

    // ---- end to end: the real controller over this engine ----

    fn run_request(skew:i32,max_t:usize,max_new:usize)->(Vec<i32>,Vec<String>) {
        let p=prompt_long();
        let (f,w)=Fake::new(&p[..p.len()-1]);
        // Fake's committed prefix tracks tokens through the current input
        w.borrow_mut().committed=p.clone();w.borrow_mut().skew=skew;
        let mut e=OriginalServeEngine::new(f,VOCAB,max_t,max_t-1).unwrap();
        let mut c=OriginalSpecController::new(SpecConfig::new(max_t,0,4096,VOCAB,0,false).unwrap()).unwrap();
        c.begin_request(&p,max_new,0.0,&[]).unwrap();
        e.set_min_p(0.0).unwrap();
        let mut out=Vec::new();
        while !c.finished() {
            // the fake's committed list must follow what the controller commits
            let round=match c.verify_commit(&mut e,||false) {Ok(Some(r))=>r,Ok(None)=>break,Err(err)=>panic!("{err:?}")};
            out.extend_from_slice(round.tokens());
            w.borrow_mut().committed.extend_from_slice(round.tokens());
            c.finish_round(&mut e,round,||1.0,||false).unwrap();
        }
        c.finish_request(&mut e).unwrap();
        let ev=events(&w);(out,ev)
    }
    fn prompt_long()->Vec<i32> {let mut v=vec![11];for i in 1..40 {v.push(model(v[i-1]));}v}

    #[test]
    fn controller_over_the_engine_emits_the_greedy_continuation() {
        let (out,ev)=run_request(0,4,20);
        let mut expect=Vec::new();let mut x=*prompt_long().last().unwrap();
        for _ in 0..out.len() {x=model(x);expect.push(x);}
        assert_eq!(out,expect);
        assert!(out.len()>=20);
        // every verify was followed by a commit, a drain, and (while unfinished) a draft
        assert!(ev.iter().filter(|s|s.starts_with("commit keep=")).count()>=4);
        assert_eq!(ev.iter().filter(|s|s.starts_with("run ")).count(),ev.iter().filter(|s|s.starts_with("commit keep=")).count());
        assert_eq!(ev.iter().filter(|s|*s=="drain-window").count(),ev.iter().filter(|s|s.starts_with("run ")).count());
    }

    #[test]
    fn controller_over_the_engine_survives_rejected_drafts() {
        let (out,ev)=run_request(3,4,12);
        let mut expect=Vec::new();let mut x=*prompt_long().last().unwrap();
        for _ in 0..out.len() {x=model(x);expect.push(x);}
        assert_eq!(out,expect,"rejected drafts must never change the greedy text");
        assert!(ev.iter().any(|s|s=="commit keep=1"));
    }

    #[test]
    fn controller_both_restores_run_when_the_verifier_fails() {
        let p=prompt_long();
        let (f,w)=Fake::new(&p);
        let mut e=OriginalServeEngine::new(f,VOCAB,4,3).unwrap();
        let mut c=OriginalSpecController::new(SpecConfig::new(4,0,4096,VOCAB,0,false).unwrap()).unwrap();
        c.begin_request(&p,8,0.0,&[]).unwrap();
        w.borrow_mut().fail=Some("run");
        let err=c.verify_commit(&mut e,||false).err().unwrap();
        assert_eq!(err,SpecError::Forward(Error::CudaExecution));
        let ev=events(&w);
        assert!(ev.iter().any(|s|s=="restore-target")&&ev.iter().any(|s|s=="restore-draft"));
        assert!(!c.is_failed());
    }

    #[test]
    fn preparation_drives_the_engine_through_after_verified() {
        let p=prompt();let (mut e,_)=engine(&p,4);
        let a=p[2];
        let mut v=e.verify(2,&[a],&p[..2]).unwrap();
        let outs=e.outputs(&v).to_vec();e.commit_verified(&mut v,1).unwrap();
        let prep=DraftPreparation::new(4,3,VOCAB).unwrap();
        let batch=prep.after_verified(&mut e,&v,2,0,&outs,&p[..3],&mut crate::qwen_forward::token_memo::PrefixMemo::new(),0.0,false).unwrap();
        assert_eq!(batch.produced(),3);
        assert_eq!(batch.ids()[0],model(outs[0]));
        e.drain_verified(v).unwrap();
    }

    #[test]
    fn the_adaptive_window_is_selected_by_the_explicit_switch_then_by_a_fixed_spec_then_by_the_default() {
        let w=OriginalServeSettings::adaptive_wanted;
        assert!(w(Some("on"),false)&&w(Some("1"),true)&&w(Some("yes"),true));
        assert!(!w(Some("off"),false)&&!w(Some("0"),false)&&!w(Some("no"),false));
        assert_eq!(w(None,false),ADAPTIVE_DEFAULT);
        assert!(!w(None,true),"a fixed LELEKA_SPEC keeps the fixed window");
    }

    #[test]
    fn a_window_cap_narrows_every_bound_and_leaves_the_rest() {
        let mut wide=OriginalServeSettings::mode17(4096,VOCAB,true);
        wide.max_t=8;wide.mtp_max_t=8;
        wide.adaptive=Some(AdaptiveConfig::new(8,7));
        for cap in 2..=8 {
            let s=wide.with_window_cap(cap);
            assert_eq!((s.max_t,s.mtp_max_t),(cap,cap),"cap {cap}");
            assert_eq!(s.max_drafts(),cap-1);
            let a=s.adaptive.unwrap();
            assert_eq!((a.max_t,a.max_drafts),(cap,cap-1));
            // unchanged: everything that is not a width
            assert_eq!((s.max_context,s.vocabulary,s.suffix_min_match,s.coupled),(wide.max_context,wide.vocabulary,wide.suffix_min_match,wide.coupled));
            assert_eq!(s.nan_guard,wide.nan_guard);
            // the controller and the engine accept it
            let c=s.controller().unwrap();
            assert!(c.finished()&&!c.is_failed());
            let (f,_)=Fake::new(&prompt_long());
            assert!(OriginalServeEngine::new(f,VOCAB,s.max_t,s.max_drafts()).is_ok(),"cap {cap}");
        }
        // a cap above the settings changes nothing; a fixed window narrower than the cap keeps its own width
        assert_eq!(wide.with_window_cap(8),wide);
        let fixed=OriginalServeSettings::mode17(4096,VOCAB,false);
        assert_eq!(fixed.with_window_cap(8),fixed);
        let narrow=fixed.with_window_cap(3);
        assert_eq!((narrow.max_t,narrow.mtp_max_t,narrow.max_drafts()),(3,3,2));
        assert!(narrow.adaptive.is_none());
    }

    #[test]
    fn mode17_settings_follow_generate_defaults() {
        let s=OriginalServeSettings::mode17(4096,VOCAB,false);
        assert_eq!((s.max_t,s.mtp_max_t,s.suffix_min_match),(6,4,3));
        assert_eq!(s.max_drafts(),3);
        // the drafter is loaded at the verify width (6), not at its own window width (4): suffix windows are 6 rows wide
        assert_eq!(s.mtp_load_t(),6);
        assert!(s.mtp_load_t()>=s.max_t&&s.max_drafts()<s.mtp_load_t());
        let c=s.controller().unwrap();
        assert!(c.finished()&&!c.is_failed());
        assert!(OriginalServeSettings{max_context:0,..s}.controller().is_err());
        assert!(OriginalServeSettings{vocabulary:0,..s}.controller().is_err());
    }

    fn serve(p:&[i32],max_new:usize,eos:&[i32],cancel:impl FnMut()->bool,fail_emit_after:Option<usize>)
        ->(std::result::Result<ServeOutcome,SpecError>,Vec<i32>,OriginalSpecController,OriginalServeEngine<Fake>) {
        let (r,out,c,e,_)=serve_in(p,max_new,eos,cancel,fail_emit_after,4096);(r,out,c,e)
    }
    fn serve_in(p:&[i32],max_new:usize,eos:&[i32],mut cancel:impl FnMut()->bool,fail_emit_after:Option<usize>,max_context:i64)
        ->(std::result::Result<ServeOutcome,SpecError>,Vec<i32>,OriginalSpecController,OriginalServeEngine<Fake>,Rc<RefCell<World>>) {
        let (f,w)=Fake::new(p);
        let s=OriginalServeSettings{max_t:4,mtp_max_t:0,max_context,vocabulary:VOCAB,suffix_min_match:0,coupled:false,adaptive:None,nan_guard:NanGuard::off(),request_min_p:None};
        let mut e=OriginalServeEngine::new(f,VOCAB,s.max_t,s.max_t-1).unwrap();
        let mut c=s.controller().unwrap();
        let mut out=Vec::new();
        let wc=Rc::clone(&w);
        let r=serve_request(&mut c,&mut e,p,max_new,0.0,eos,|t|{
            if fail_emit_after.is_some_and(|n|out.len()>=n) {return Err(Error::InputRead);}
            out.extend_from_slice(t);wc.borrow_mut().committed.extend_from_slice(t);Ok(())
        },&mut cancel,||0.0);
        (r,out,c,e,w)
    }

    /// Upstream 41cf05a0 `e85567b6`: through the real engine (plan, cap and cross-check of the chain), a request that runs to the
    /// context's end never touches a cell past it, whatever the distance of the last windows to it.
    #[test]
    fn serve_request_to_the_context_end_stays_inside_the_cells_and_ends_as_context() {
        let p=prompt_long();
        for k in 1..=9i64 {
            let max_context=p.len() as i64-1+k;
            let (r,out,c,e,w)=serve_in(&p,1000,&[],||false,None,max_context);
            let r=r.unwrap_or_else(|err|panic!("k {k}: {err:?}"));
            assert_eq!(r.stop,ServeStop::Context,"k {k}");
            assert_eq!(out.len() as i64,k,"k {k}: one token per row that fits");
            let mut x=*p.last().unwrap();for &t in &out {x=model(x);assert_eq!(t,x);}
            assert!(w.borrow().max_end<=max_context,"k {k}: touched cell {} of {max_context}",w.borrow().max_end);
            assert!(c.finished()&&!c.is_failed()&&!e.is_poisoned()&&!e.commit_pending(),"k {k}");
        }
    }

    #[test]
    fn serve_request_emits_the_greedy_text_and_reports_the_stop() {
        let p=prompt_long();
        let (r,out,mut c,_e)=serve(&p,10,&[],||false,None);
        let r=r.unwrap();
        assert_eq!(r.stop,ServeStop::Length);
        assert!(r.produced>=10&&r.rounds>=1);
        assert_eq!(out.len(),r.produced);
        let mut x=*p.last().unwrap();for &t in &out {x=model(x);assert_eq!(t,x);}
        // the controller is reusable for the next request
        assert!(c.begin_request(&p,1,0.0,&[]).is_ok());
    }

    /// Upstream 41cf05a0 `aece46db`: a 1-token prompt (position 0 is the first verify input) speculates like any other.
    #[test]
    fn serve_request_with_a_one_token_prompt_speculates() {
        let p=vec![11];
        let (r,out,_c,e)=serve(&p,30,&[],||false,None);
        let r=r.unwrap();
        assert_eq!((r.stop,r.produced),(ServeStop::Length,out.len()));
        assert!(out.len()>=30);
        let mut x=11;for &t in &out {x=model(x);assert_eq!(t,x);}
        assert!(r.rounds<out.len(),"speculation accepted drafts: {} rounds for {} tokens",r.rounds,out.len());
        assert!(!e.is_poisoned()&&!e.commit_pending());
    }

    #[test]
    fn serve_request_stops_on_eos() {
        let p=prompt_long();
        let third={let mut x=*p.last().unwrap();for _ in 0..3 {x=model(x);}x};
        let (r,out,_c,_e)=serve(&p,50,&[third],||false,None);
        assert_eq!(r.unwrap().stop,ServeStop::Eos);
        assert_eq!(out.last(),Some(&third));
    }

    #[test]
    fn serve_request_cancellation_rolls_back_and_closes_the_request() {
        let p=prompt_long();
        let mut calls=0;
        let (r,_out,c,e)=serve(&p,50,&[],move||{calls+=1;calls>3},None);
        assert_eq!(r.err(),Some(SpecError::Cancelled));
        assert!(c.finished(),"a cancelled request is closed");
        assert!(!e.commit_pending());
    }

    #[test]
    fn serve_request_a_failed_emit_still_finishes_the_round_and_closes_the_request() {
        let p=prompt_long();
        let (r,out,c,e)=serve(&p,50,&[],||false,Some(1));
        assert_eq!(r.err(),Some(SpecError::Forward(Error::InputRead)));
        assert!(!out.is_empty());
        assert!(c.finished()&&!e.commit_pending());
    }
}
