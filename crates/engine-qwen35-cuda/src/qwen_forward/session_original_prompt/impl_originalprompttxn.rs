//! Moved out of the parent module by STRA-338: impl OriginalPromptTxn.

#[allow(unused_imports)]
use super::*;

impl<'session,'driver> OriginalPromptTxn<'session,'driver> {
    pub(in crate::qwen_forward) fn begin(session:&'session mut QwenSession<'driver>,
        binding:&ModelBinding,source:&Rc<OriginalPromptInput>,count:usize)->Result<Self> {
        let origin=session.target_origin()?;
        if session.state_lag.is_some(){return Err(Error::IdentityMismatch);}
        let tokens=source.window(binding,session.next_position,count)?;
        for slot in 0..48 {
            if session.qsa_layers[slot] {
                let layer=LayerId::new(slot as u64,Dimension::new(48)?)?;
                session.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?
                    .validate_for_session(binding,session,layer,session.next_position)?;
                if session.qsa_states[slot].is_some(){return Err(Error::IdentityMismatch);}
            }else if session.resident_qsa_states[slot].is_some(){return Err(Error::IdentityMismatch);}
        }
        if !(1..=8192).contains(&tokens.len()) || binding.layer_count()!=48
            || !session.binding.matches(&binding.identity()) || session.layer_count!=48
            || session.cuda.is_none() {return Err(Error::IdentityMismatch);}
        let end=session.next_position.checked_add(tokens.len() as u64).ok_or(Error::Overflow)?;
        let limit=u64::from(binding.input_constants().context_length());
        // A subsequent sampled token requires one remaining valid position.
        if end>=limit {return Err(Error::InvalidPosition);}
        let vocab=Dimension::new(248320)?;
        for token in tokens {if *token!=TokenId::new(token.get() as u64,vocab)? {return Err(Error::InvalidToken);}}
        let mut owned=Vec::new();owned.try_reserve_exact(tokens.len()).map_err(|_|Error::InputAllocation)?;
        owned.extend_from_slice(tokens);
        let mut inputs=Vec::new();inputs.try_reserve_exact(tokens.len()).map_err(|_|Error::InputAllocation)?;
        let phase=Rc::new(OriginalPromptPhase{binding:binding.identity(),source:Rc::clone(source),origin,owner:Rc::new(()),
            phase:Cell::new(DevicePhase::Staging),ple_required:session.ple_required,
            ple_done:Cell::new(false),failed:Cell::new(false),rows:tokens.len(),first:session.next_position,end});
        Ok(Self{predecessors:session.predecessors,next_ple:RefCell::new(None),ple_prior:RefCell::new(None),
            gdn_priors:RefCell::new(std::array::from_fn(|_|None)),
            next_gdn:RefCell::new(std::array::from_fn(|_|None)),next_qsa:RefCell::new(std::array::from_fn(|_|None)),
            gdn_completed:Cell::new(0),qsa_completed:Cell::new(0),session,phase,tokens:owned,inputs})
    }
    pub(super) fn check(&self)->Result<()> {
        self.phase.origin.validate(self.session)?;
        if self.phase.failed.get() {return Err(Error::IdentityMismatch);}
        if self.session.mtp_context()?.is_poisoned() {return Err(Error::CudaExecution);}
        Ok(())
    }
    pub(in crate::qwen_forward) fn original_session(&self)->&QwenSession<'driver>{self.session}
    pub(in crate::qwen_forward) fn origin(&self)->&TargetStepOrigin{&self.phase.origin}
    pub(in crate::qwen_forward) fn len(&self)->usize{self.tokens.len()}
    pub(in crate::qwen_forward) fn start_position(&self)->u64{self.phase.first}
    pub(in crate::qwen_forward) fn end_position(&self)->u64{self.phase.end}
    pub(in crate::qwen_forward) fn known_prompt_next(&self)->Result<Option<TokenId>>{
        self.check()?;
        let first=usize::try_from(self.phase.first).map_err(|_|Error::Overflow)?;
        let end=usize::try_from(self.phase.end).map_err(|_|Error::Overflow)?;
        if !self.phase.source.binding.matches(&self.session.binding)
            ||self.phase.source.tokens.get(first..end)!=Some(self.tokens.as_slice()){return Err(Error::IdentityMismatch);}
        Ok(self.phase.source.tokens.get(end).copied())
    }
    /// Whole immutable request length, not the current prefill chunk end.
    /// Original MTP cutoff depends on this authentic full prompt owner.
    pub(in crate::qwen_forward) fn full_prompt_length(&self)->Result<usize>{
        self.known_prompt_next()?;
        Ok(self.phase.source.tokens.len())
    }
    pub(in crate::qwen_forward) fn phase(&self)->Rc<OriginalPromptPhase>{Rc::clone(&self.phase)}
    pub(in crate::qwen_forward) fn context(&self)->Result<&Context<'driver>>{self.check()?;self.session.mtp_context()}
    pub(in crate::qwen_forward) fn input(&self,index:usize)->Result<Rc<InputReady>>{
        self.check()?;self.inputs.get(index).map(Rc::clone).ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn row_key(&self,index:usize)->Result<OriginalPromptRowKey>{
        self.check()?;let input=self.inputs.get(index).ok_or(Error::IdentityMismatch)?;
        Ok(OriginalPromptRowKey{phase:Rc::clone(&self.phase),index,token:input.token(),position:input.position()})
    }
    pub(in crate::qwen_forward) fn source_key(&self,index:usize,input:&Rc<InputReady>,context:&Context<'_>)->Result<OriginalPromptRowKey>{
        self.check()?;
        if !std::ptr::eq(context,self.session.mtp_context()?)
            || self.inputs.len()!=self.tokens.len()
            || self.inputs.get(index).is_none_or(|actual|!Rc::ptr_eq(actual,input)) {
            return Err(Error::IdentityMismatch);
        }
        let key=self.row_key(index)?;key.validate_initial(&self.session.binding,input)?;Ok(key)
    }
    /// Actual initial input transactions only. No intermediate layer/history
    /// is constructed by this view; each next row uses true token predecessors.
    pub(in crate::qwen_forward) fn stage_input(&mut self,
        execute:impl FnOnce(&mut QwenStepTxn<'_, 'driver>)->Result<InputReady>)->Result<()> {
        self.check()?;
        if self.phase.phase.get()!=DevicePhase::Staging || self.inputs.len()>=self.tokens.len(){return Err(Error::IdentityMismatch);}
        let index=self.inputs.len();let token=self.tokens[index];
        let position=Position::new(self.phase.first+index as u64,crate::qwen_forward::contract::position_dimension())?;
        let mut view=QwenSession{binding:self.session.binding.clone(),owner:Rc::clone(&self.session.owner),
            owner_thread:self.session.owner_thread,predecessors:self.predecessors,next_position:position.get(),
            cuda:self.session.cuda.clone(),checkpoint_generation:self.session.checkpoint_generation,cuda_failed:false,
            layer_count:48,ple_required:self.session.ple_required,ple_owner:self.session.ple_owner.clone(),
            ple_state:self.session.ple_state.clone(),gdn_layers:self.session.gdn_layers,
            gdn_owner:self.session.gdn_owner.clone(),gdn_states:self.session.gdn_states.clone(),
            qsa_layers:self.session.qsa_layers,qsa_owner:self.session.qsa_owner.clone(),qsa_states:self.session.qsa_states.clone(),state_lag:None,resident_qsa_states:self.session.resident_qsa_states.clone()};
        let operation=(||{let mut step=view.begin(token,position)?;
            let input=execute(&mut step)?;step.stage_input(input)})();
        match operation {Ok(input)=>{self.inputs.push(input);self.predecessors=[self.predecessors[1],token.get() as i32];Ok(())},
            Err(error)=>{self.phase.failed.set(true);self.session.note_mtp_failure(&error);Err(error)}}
    }
    pub(in crate::qwen_forward) fn validate_phase(&self,role:GrRole,read:bool)->Result<()> {
        self.check()?;if self.inputs.len()!=self.tokens.len(){return Err(Error::IdentityMismatch);}
        self.phase.validate_role(&self.session.binding,role,read)
    }
    pub(in crate::qwen_forward) fn validate_final(&self,completed:&super::super::super::prompt_device_rows::PromptDeviceFinal)->Result<()> {
        self.check()?;completed.validate(self.phase.as_ref(),&self.session.binding)?;
        if self.phase.phase.get()!=DevicePhase::Final
            || self.tokens.last()!=Some(&completed.token())
            || completed.position().get().checked_add(1)!=Some(self.phase.end){return Err(Error::IdentityMismatch)}
        Ok(())
    }
    pub(in crate::qwen_forward) fn gdn_prior(&self,layer:LayerId)->Result<GdnPrior>{
        self.validate_phase(GrRole::Attention(layer.get()),true)?;
        let slot=layer.get() as usize;
        if slot>=48 || !self.session.gdn_layers[slot] || self.gdn_completed.get()&(1<<slot)!=0 {
            return Err(Error::IdentityMismatch);
        }
        if let Some(prior)=self.gdn_priors.borrow()[slot].as_ref(){return Ok(prior.clone());}
        let prior=match &self.session.gdn_states[slot]{Some(prior)=>prior.clone(),None if self.phase.first==0=>
            GdnPrior::zero(self.session.binding.clone(),&self.session.gdn_owner,layer)?,None=>return Err(Error::IdentityMismatch)};
        prior.validate(&self.session.binding,&self.session.gdn_owner,layer,Position::new(self.phase.first,crate::qwen_forward::contract::position_dimension())?)?;
        self.gdn_priors.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?[slot]=Some(prior.clone());Ok(prior)
    }
    pub(in crate::qwen_forward) fn stage_gdn(&self,prior:&GdnPrior,next:GdnPrior)->Result<()> {
        let layer=prior.layer();let actual=self.gdn_prior(layer)?;
        if !actual.same_state(prior){return Err(Error::IdentityMismatch);}
        next.validate(&self.session.binding,&self.session.gdn_owner,layer,Position::new(self.phase.end,crate::qwen_forward::contract::position_dimension())?)?;
        self.next_gdn.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?[layer.get() as usize]=Some(next);
        self.gdn_completed.set(self.gdn_completed.get()|(1<<layer.get()));Ok(())
    }
    pub(in crate::qwen_forward) fn ple_prior(&self)->Result<PlePrior>{
        self.validate_phase(GrRole::Attention(1),false)?;
        if !self.session.ple_required || self.next_ple.borrow().is_some(){return Err(Error::IdentityMismatch);}
        if let Some(prior)=self.ple_prior.borrow().as_ref(){return Ok(prior.clone());}
        let prior=match &self.session.ple_state{Some(prior)=>prior.clone(),None if self.phase.first==0=>
            PlePrior::zero(self.session.binding.clone(),&self.session.ple_owner)?,None=>return Err(Error::IdentityMismatch)};
        prior.validate(&self.session.binding,&self.session.ple_owner,Position::new(self.phase.first,crate::qwen_forward::contract::position_dimension())?)?;
        *self.ple_prior.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?=Some(prior.clone());Ok(prior)
    }
    pub(in crate::qwen_forward) fn stage_ple(&self,prior:&PlePrior,next:PlePrior)->Result<()> {
        self.check()?;
        if !self.phase.ple_done.get() || self.next_ple.borrow().is_some(){return Err(Error::IdentityMismatch);}
        let actual=self.ple_prior.borrow().clone().ok_or(Error::IdentityMismatch)?;
        // Initial zero prior must be retained by the authentic producer; its
        // owner/range validation is authoritative even when no prior is stored.
        prior.validate(&self.session.binding,&self.session.ple_owner,Position::new(self.phase.first,crate::qwen_forward::contract::position_dimension())?)?;
        if !actual.same_state(prior){return Err(Error::IdentityMismatch);}
        next.validate(&self.session.binding,&self.session.ple_owner,Position::new(self.phase.end,crate::qwen_forward::contract::position_dimension())?)?;
        *self.next_ple.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?=Some(next);Ok(())
    }
    pub(in crate::qwen_forward) fn qsa_prior(&self,binding:&ModelBinding,layer:LayerId)->Result<ResidentQsaPrior<'driver>> {
        self.validate_phase(GrRole::Attention(layer.get()),true)?;
        let slot=layer.get()as usize;
        if slot>=48||!self.session.qsa_layers[slot]||self.qsa_completed.get()&(1<<slot)!=0{return Err(Error::IdentityMismatch);}
        let prior=self.session.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?.clone();
        prior.validate_for_session(binding,self.session,layer,self.phase.first)?;Ok(prior)
    }
    pub(in crate::qwen_forward) fn input_references(&self)->Result<Vec<&InputReady>> {
        self.check()?;
        if self.inputs.len()!=self.tokens.len(){return Err(Error::IdentityMismatch);}
        let mut rows=Vec::new();rows.try_reserve_exact(self.inputs.len()).map_err(|_|Error::InputAllocation)?;
        rows.extend(self.inputs.iter().map(Rc::as_ref));Ok(rows)
    }
    pub(in crate::qwen_forward) fn abort(self,binding:&ModelBinding,dense:&DenseWeightCache<'driver>,
        layers:&mut[Option<ResidentQsaLayer<'driver>>;STATE_CAPACITY],checkpoint:&OriginalSessionCheckpoint<'driver>)->Result<()> {
        self.phase.failed.set(true);
        self.session.restore_original_checkpoint(binding,dense,layers,checkpoint)
    }
    /// Attempt both physical restores even if one fails. The accepted target
    /// branch is read back only after the real layer rollback; it is never
    /// inferred from a requested position or the draft's end metadata.
    pub(in crate::qwen_forward) fn abort_with_draft(self,binding:&ModelBinding,dense:&DenseWeightCache<'driver>,
        layers:&mut[Option<ResidentQsaLayer<'driver>>;STATE_CAPACITY],checkpoint:&OriginalSessionCheckpoint<'driver>,
        draft:&mut draft::OriginalDraftSession<'driver>,prior:&draft::OriginalDraftCheckpoint)->Result<()> {
        self.phase.failed.set(true);
        let mut first=draft.restore_physical(binding,dense,prior).err();
        if let Err(error)=self.session.restore_original_checkpoint(binding,dense,layers,checkpoint){first.get_or_insert(error);}
        if first.is_none(){
            match self.session.target_origin(){
                Ok(actual)=>{if let Err(error)=draft.rebind_restored(prior,&actual){first.get_or_insert(error);}},
                Err(error)=>{first.get_or_insert(error);},
            }
        }
        if let Some(error)=first{draft.mark_failed();self.session.note_mtp_failure(&error);Err(error)}else{Ok(())}
    }
    pub(in crate::qwen_forward) fn stage_qsa(&self,binding:&ModelBinding,dense:&DenseWeightCache<'driver>,seal:ResidentQsaSeal<'driver>)->Result<()> {
        let layer=seal.layer();let prior=self.qsa_prior(binding,layer)?;
        seal.validate_for(binding,dense,self.session,layer,self.phase.first,self.len())?;
        if !seal.previous_matches(&prior){return Err(Error::IdentityMismatch);}
        seal.next_prior().validate_for_session(binding,self.session,layer,self.phase.end)?;
        self.next_qsa.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?[layer.get()as usize]=Some(seal);
        self.qsa_completed.set(self.qsa_completed.get()|(1<<layer.get()));Ok(())
    }
    /// Validate every real layer seal before preparing any publication. All
    /// twelve affine permits then perform only infallible state assignment.
    /// No host QsaIndexPrior is fabricated from an end-only resident checkpoint.
    pub(in crate::qwen_forward) fn publish(&mut self,binding:&ModelBinding,dense:&DenseWeightCache<'driver>,
        layers:&mut[Option<ResidentQsaLayer<'driver>>;STATE_CAPACITY],
        completed:&super::super::super::prompt_device_rows::PromptDeviceFinal,
        draft:&mut draft::OriginalDraftSession<'driver>,
        draft_kv:&super::super::super::prompt_device_rows::OriginalDraftKvPending,
        sample:&super::super::super::output::OriginalPromptSample)->Result<(TargetStepOrigin,Option<TokenId>)> {
        self.validate_final(completed)?;
        sample.validate(binding,completed,self)?;
        draft_kv.validate(binding,self,completed)?;
        if draft_kv.last_next(binding,self,completed)?!=sample.next(){return Err(Error::IdentityMismatch);}
        let draft_permit=draft.prepare_publication(binding,self,draft_kv.completed())?;
        let end=Position::new(self.phase.end,crate::qwen_forward::contract::position_dimension())?;
        let ple=self.next_ple.get_mut().clone();let gdn=self.next_gdn.get_mut().clone();
        let mut qsa=std::mem::replace(self.next_qsa.get_mut(),std::array::from_fn(|_|None));
        if self.session.ple_required {ple.as_ref().ok_or(Error::IdentityMismatch)?.validate(&self.session.binding,&self.session.ple_owner,end)?;}
        let mut required_gdn=0u64;let mut required_qsa=0u64;
        for slot in 0..48 {let layer=LayerId::new(slot as u64,Dimension::new(48)?)?;
            if self.session.gdn_layers[slot] {required_gdn|=1<<slot;gdn[slot].as_ref().ok_or(Error::IdentityMismatch)?.validate(&self.session.binding,&self.session.gdn_owner,layer,end)?;}
            else if gdn[slot].is_some(){return Err(Error::IdentityMismatch);}
            if self.session.qsa_layers[slot] {required_qsa|=1<<slot;let seal=qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                seal.validate_for(binding,dense,self.session,layer,self.phase.first,self.tokens.len())?;
                let prior=self.session.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                if !seal.previous_matches(prior){return Err(Error::IdentityMismatch);}
                seal.next_prior().validate_for_session(binding,self.session,layer,self.phase.end)?;
                if layers[slot].is_none(){return Err(Error::IdentityMismatch);}
            }else if qsa[slot].is_some()||layers[slot].is_some(){return Err(Error::IdentityMismatch);}
        }
        if self.gdn_completed.get()!=required_gdn||self.qsa_completed.get()!=required_qsa{return Err(Error::IdentityMismatch);}
        let output=sample.emitted();
        let mut permits=Vec::new();permits.try_reserve_exact(12).map_err(|_|Error::InputAllocation)?;
        for(slot,layer)in layers.iter_mut().enumerate(){if let Some(layer)=layer{
            let seal=qsa[slot].take().ok_or(Error::IdentityMismatch)?;
            permits.push((slot,layer.prepare_publication(binding,dense,self.session,seal)?));
        }}
        if permits.len()!=12{return Err(Error::IdentityMismatch);}
        self.session.complete_cuda()?;
        let mut resident=std::array::from_fn(|_|None);
        for(slot,permit)in permits{resident[slot]=Some(permit.publish_validated());}
        // No fallible operation after the first canonical assignment.
        self.session.ple_state=ple;self.session.gdn_states=gdn;
        self.session.qsa_states=std::array::from_fn(|_|None);self.session.resident_qsa_states=resident;
        self.session.predecessors=self.predecessors;self.session.next_position=self.phase.end;
        self.phase.phase.set(DevicePhase::Published);
        let actual=super::super::checkpoint::committed_origin(self.session);
        draft_permit.publish_validated(actual.clone());
        Ok((actual,output))
    }
}
