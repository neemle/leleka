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
            // `~key=value` suffixes set constants of the adaptive policy for this arm alone (`adaptive@0~step=0.3~explore=0`,
            // `AdaptiveConfig::set_option`); an unknown key drops the arm
            let mut options=main.split('~');
            let main=options.next().unwrap_or(main);
            let (label,min_p)=match main.split_once('@') {
                Some((l,p))=>(l,p.parse::<f32>().ok()),
                None=>(main,None),
            };
            let mut s=base;s.adaptive=None;s.request_min_p=min_p;
            if let Some(n)=label.strip_prefix("fixed").and_then(|n|n.parse::<usize>().ok()) {
                let n=n.clamp(2,MAX_T);s.max_t=(n+2).min(MAX_T);s.mtp_max_t=n;s.suffix_min_match=3;
            } else if label=="adaptive" {
                s.max_t=MAX_T;s.mtp_max_t=MAX_T;s.suffix_min_match=3;
                let mut cfg=AdaptiveConfig::new(MAX_T,MAX_T-1).from_environment();
                if !options.all(|o|o.split_once('=').is_some_and(|(k,v)|cfg.set_option(k,v))) {continue;}
                s.adaptive=Some(cfg);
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
mod tests;
