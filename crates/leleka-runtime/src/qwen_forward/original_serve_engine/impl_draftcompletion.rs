//! Moved out of the parent module by STRA-338: impl DraftCompletion, impl ServedWindow, impl OriginalServeEngine, impl OriginalDraftEngine_for_OriginalServeEngine, impl OriginalSpecEngine_for_OriginalServeEngine.

#[allow(unused_imports)]
use super::*;

impl DraftCompletion {
    pub(super) fn validate(&self,vocabulary:u32,max_picks:usize,cell:i64,row:usize)->Result<()> {
        let n=self.ids.len();
        if n==0||n>max_picks||n!=self.probabilities.len()||self.first_cell!=cell||self.accepted_row!=row {return Err(Error::IdentityMismatch);}
        if self.ids.iter().any(|&v|v<0||v as u32>=vocabulary) {return Err(Error::InvalidToken);}
        if self.probabilities.iter().any(|p|!p.is_finite()||!(0.0..=1.0).contains(p)) {return Err(Error::NonFinite);}
        Ok(())
    }
}
impl<W> ServedWindow<W> {
    pub(crate) fn rows(&self)->usize {self.t}
    pub(crate) fn committed_rows(&self)->Option<usize> {self.committed}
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
    pub(super) fn usable(&self)->Result<()> {if self.poisoned {Err(Error::IdentityMismatch)} else {Ok(())}}
    pub(super) fn window_ok(&self,w:&ServedWindow<P::Window>)->Result<()> {
        if !Rc::ptr_eq(&self.owner,&w.owner)||w.serial!=self.serial {return Err(Error::IdentityMismatch);}Ok(())
    }
    /// Session reads (checkpoint, validate) require the previous commit's event.
    pub(super) fn settle_commit(&mut self)->Result<()> {
        if self.commit_pending {
            self.commit_pending=false;
            if let Err(e)=self.port.wait_commit() {self.poisoned=true;return Err(e);}
        }Ok(())
    }
    pub(super) fn after_restore(&mut self) {
        self.draft=DraftStage::Idle;self.first=FirstStage::Idle;self.history_staged=None;
    }
    pub(super) fn cached_pick(&self,completion:&DraftCompletion,index:usize)->DraftPick {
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
