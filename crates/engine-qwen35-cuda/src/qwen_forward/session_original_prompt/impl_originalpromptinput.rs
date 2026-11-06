//! Moved out of the parent module by STRA-338: impl OriginalPromptInput, impl QwenSession, impl QwenSession, impl OriginalSessionCheckpoint, impl QwenSession, impl ParkedSession ....

#[allow(unused_imports)]
use super::*;

impl OriginalPromptInput{
    pub(in crate::qwen_forward) fn from_tokenized(binding:&ModelBinding,tokens:&[u32])->Result<Rc<Self>>{
        if tokens.is_empty()||tokens.len()>=binding.input_constants().context_length() as usize{return Err(Error::InvalidPosition);}
        let vocabulary=Dimension::new(248320)?;
        let mut owned=Vec::new();owned.try_reserve_exact(tokens.len()).map_err(|_|Error::InputAllocation)?;
        for &token in tokens{owned.push(TokenId::new(u64::from(token),vocabulary)?);}
        Ok(Rc::new(Self{binding:binding.identity(),tokens:owned.into_boxed_slice()}))
    }
    pub(in crate::qwen_forward) fn len(&self)->usize{self.tokens.len()}
    pub(in crate::qwen_forward) fn window(&self,binding:&ModelBinding,first:u64,count:usize)->Result<&[TokenId]>{
        if !self.binding.matches(&binding.identity()){return Err(Error::IdentityMismatch);}
        let first=usize::try_from(first).map_err(|_|Error::Overflow)?;
        let end=first.checked_add(count).ok_or(Error::Overflow)?;
        self.tokens.get(first..end).ok_or(Error::InvalidPosition)
    }
}

impl QwenSession<'_> {
    /// Closed owner check for genuine resident QSA producers. Caller-supplied
    /// layer/position metadata cannot substitute the session's actual owner.
    pub(in crate::qwen_forward) fn validate_resident_qsa_owner(&self,owner:&QsaOwner)->Result<()> {
        self.target_origin()?;
        if !self.qsa_owner.matches(owner){return Err(Error::IdentityMismatch);}
        Ok(())
    }
}

impl<'driver> QwenSession<'driver> {
    pub(in crate::qwen_forward) fn original_qsa_seed(&self,binding:&ModelBinding,layer:LayerId)->Result<QsaIndexPrior> {
        self.target_origin()?;
        let slot=layer.get()as usize;
        if !self.binding.matches(&binding.identity())||self.next_position!=0||slot>=48
            ||!self.qsa_layers[slot]||self.qsa_states[slot].is_some()||self.resident_qsa_states[slot].is_some(){return Err(Error::IdentityMismatch);}
        QsaIndexPrior::empty(self.binding.clone(),&self.qsa_owner,layer)
    }
    pub(in crate::qwen_forward) fn install_original_qsa_seed(&mut self,binding:&ModelBinding,prior:ResidentQsaPrior<'driver>)->Result<()> {
        let slot=prior.layer().get()as usize;
        if self.next_position!=0||slot>=48||!self.qsa_layers[slot]||self.qsa_states[slot].is_some()
            ||self.resident_qsa_states[slot].is_some(){return Err(Error::IdentityMismatch);}
        prior.validate_for_session(binding,self,prior.layer(),0)?;
        self.resident_qsa_states[slot]=Some(prior);Ok(())
    }
    pub(in crate::qwen_forward) fn install_original_qsa_seed_set(&mut self,binding:&ModelBinding,
        priors:[Option<ResidentQsaPrior<'driver>>;STATE_CAPACITY])->Result<()> {
        self.target_origin()?;
        if self.next_position!=0||self.layer_count!=48||!self.binding.matches(&binding.identity())
            ||self.qsa_states.iter().any(Option::is_some)||self.resident_qsa_states.iter().any(Option::is_some){return Err(Error::IdentityMismatch);}
        for slot in 0..48 {if self.qsa_layers[slot]{let layer=LayerId::new(slot as u64,Dimension::new(48)?)?;
            priors[slot].as_ref().ok_or(Error::IdentityMismatch)?.validate_for_session(binding,self,layer,0)?;
        }else if priors[slot].is_some(){return Err(Error::IdentityMismatch);}}
        self.complete_cuda()?;
        self.resident_qsa_states=priors;Ok(())
    }
}
impl<'driver> OriginalSessionCheckpoint<'driver>{
    /// The empty-prompt checkpoint taken at load, re-stamped onto the session's CURRENT branch generation
    /// (every restore bumps it, which fences old checkpoints). Only the position-0 checkpoint can be
    /// re-stamped: the empty lineage holds no history, so it names the same state on every branch.
    pub(in crate::qwen_forward) fn rebased_empty(&self,session:&QwenSession<'driver>)->Result<Self>{
        let current=session.target_origin()?;
        if self.origin.next_position()!=0||!self.origin.same_session(&current)||self.ple.is_some()
            ||self.gdn.iter().any(Option::is_some){return Err(Error::IdentityMismatch);}
        let origin=super::super::checkpoint::origin_at(session,0);
        let mut qsa:[Option<ResidentQsaPrior<'driver>>;STATE_CAPACITY]=std::array::from_fn(|_|None);
        for slot in 0..STATE_CAPACITY{if let Some(prior)=&self.qsa[slot]{qsa[slot]=Some(prior.rebased_empty(origin.clone())?);}}
        Ok(Self{origin,predecessors:[-1,-1],ple:None,gdn:std::array::from_fn(|_|None),qsa})
    }
    /// The position this checkpoint restores to.
    pub(in crate::qwen_forward) fn next_position(&self)->u64{self.origin.next_position()}
    /// A conversation checkpoint (generate.cpp `checkpoint_at`) re-stamped onto the session's CURRENT branch
    /// generation. Every restore bumps the generation, which fences all older checkpoints; the conversation
    /// cache keeps a chain of checkpoints that are prefixes of the tokens the session holds, and a restore to
    /// one of them leaves the positional cells below every other one untouched (generate.cpp: "a checkpoint is
    /// only valid while the positional cells below it still hold ITS tokens"). That token-prefix invariant is
    /// the conversation policy's to keep (`ConversationManager`); this only refuses another session and a
    /// position the session has not reached. The GDN/PLE priors are immutable host images; the resident QSA
    /// priors are re-stamped and their physical index/K-V coverage is checked again when restored.
    pub(in crate::qwen_forward) fn rebased_onto_current(&self,session:&QwenSession<'driver>)->Result<Self>{
        let current=session.target_origin()?;
        let position=self.origin.next_position();
        if !self.origin.same_session(&current)||position>current.next_position(){return Err(Error::IdentityMismatch);}
        let origin=super::super::checkpoint::origin_at(session,position);
        let mut qsa:[Option<ResidentQsaPrior<'driver>>;STATE_CAPACITY]=std::array::from_fn(|_|None);
        for slot in 0..STATE_CAPACITY{if let Some(prior)=&self.qsa[slot]{qsa[slot]=Some(prior.restamped(origin.clone())?);}}
        Ok(Self{origin,predecessors:self.predecessors,ple:self.ple.clone(),gdn:self.gdn.clone(),qsa})
    }
}
impl<'driver> QwenSession<'driver> {
    pub(in crate::qwen_forward) fn original_checkpoint(&mut self,binding:&ModelBinding)->Result<OriginalSessionCheckpoint<'driver>>{
        let origin=self.target_origin()?;
        // a checkpoint of lagging recurrent priors would name a state the session does not hold
        if !self.binding.matches(&binding.identity())||self.layer_count!=48||self.state_lag.is_some(){return Err(Error::IdentityMismatch);}
        for slot in 0..48{if self.qsa_layers[slot]{let layer=LayerId::new(slot as u64,Dimension::new(48)?)?;
            self.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?
                .validate_for_session(binding,self,layer,self.next_position)?;
        }else if self.resident_qsa_states[slot].is_some(){return Err(Error::IdentityMismatch);}}
        self.complete_cuda()?;
        Ok(OriginalSessionCheckpoint{origin,predecessors:self.predecessors,ple:self.ple_state.clone(),
            gdn:self.gdn_states.clone(),qsa:self.resident_qsa_states.clone()})
    }
    pub(in crate::qwen_forward) fn restore_original_checkpoint(&mut self,binding:&ModelBinding,
        dense:&DenseWeightCache<'driver>,layers:&mut[Option<ResidentQsaLayer<'driver>>;STATE_CAPACITY],
        prior:&OriginalSessionCheckpoint<'driver>)->Result<()> {
        let origin=self.target_origin()?;
        if !prior.origin.same_branch(&origin)||prior.origin.next_position()>self.next_position
            ||!self.binding.matches(&binding.identity()){return Err(Error::IdentityMismatch);}
        for slot in 0..48{if self.qsa_layers[slot]{let layer=LayerId::new(slot as u64,Dimension::new(48)?)?;
            let saved=prior.qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
            saved.validate_for_session(binding,self,layer,prior.origin.next_position())?;
            let actual=layers[slot].as_ref().ok_or(Error::IdentityMismatch)?.current();
            if self.resident_qsa_states[slot].as_ref().is_none_or(|current|!current.same_prior(&actual)){return Err(Error::IdentityMismatch);}
        }else if prior.qsa[slot].is_some()||layers[slot].is_some(){return Err(Error::IdentityMismatch);}}
        let generation=self.checkpoint_generation.checked_add(1).ok_or(Error::Overflow)?;
        self.complete_cuda()?;
        // Fence the rejected branch before physical rollback. A failed rollback
        // cannot leave an old capability addressing the partly restored image.
        self.checkpoint_generation=generation;
        let context=dense.retained_context(binding,self.mtp_context()?)?;
        let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
        let mut restored=std::array::from_fn(|_|None);let mut first_error=None;
        for(slot,layer)in layers.iter_mut().enumerate(){if let Some(layer)=layer{
            let saved=prior.qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
            match layer.restore(binding,dense,self,saved,&mut workspace){Ok(current)=>restored[slot]=Some(current),
                Err(error)=>{first_error.get_or_insert(error);}}
        }}
        drop(workspace);
        if let Some(error)=first_error{self.note_mtp_failure(&error);return Err(error);}
        self.complete_cuda()?;
        self.next_position=prior.origin.next_position();self.predecessors=prior.predecessors;
        self.ple_state=prior.ple.clone();self.gdn_states=prior.gdn.clone();
        // every recurrent prior was just replaced from the checkpoint: nothing lags any more
        self.state_lag=None;
        self.qsa_states=std::array::from_fn(|_|None);self.resident_qsa_states=restored;Ok(())
    }
}
impl ParkedSession{
    pub(in crate::qwen_forward) fn next_position(&self)->u64{self.position}
    /// Host bytes this point pins (priors counted in full even where a neighbouring point shares an image).
    pub(in crate::qwen_forward) fn host_bytes(&self)->usize{
        self.ple.as_ref().map_or(0,PlePrior::host_bytes)+self.gdn.iter().flatten().map(GdnPrior::host_bytes).sum::<usize>()
            +self.tails.iter().flatten().map(Vec::len).sum::<usize>()
    }
}
impl ParkedBlock{
    pub(in crate::qwen_forward) fn first_token(&self)->usize{self.first_token}
    pub(in crate::qwen_forward) fn tokens(&self)->usize{self.tokens}
    pub(in crate::qwen_forward) fn host_bytes(&self)->usize{self.layers.iter().flatten().map(ParkedLayerSpan::bytes).sum()}
}
impl<'driver> QwenSession<'driver> {
    /// Park the point the session stands at. Same preconditions as `original_checkpoint` (recurrent priors current,
    /// every resident witness valid), and the layers must stand where the session does.
    pub(in crate::qwen_forward) fn park_original(&mut self,binding:&ModelBinding,
        layers:&[Option<ResidentQsaLayer<'driver>>;STATE_CAPACITY])->Result<ParkedSession>{
        let checkpoint=self.original_checkpoint(binding)?;
        let mut tails:[Option<Vec<u8>>;STATE_CAPACITY]=std::array::from_fn(|_|None);
        for slot in 0..48{match(&layers[slot],self.qsa_layers[slot]){
            (Some(layer),true)=>{
                if self.resident_qsa_states[slot].as_ref().is_none_or(|current|!current.same_prior(&layer.current())){return Err(Error::IdentityMismatch);}
                tails[slot]=Some(layer.export_tail()?);
            }
            (None,false)=>{}
            _=>return Err(Error::IdentityMismatch),
        }}
        Ok(ParkedSession{position:checkpoint.origin.next_position(),predecessors:checkpoint.predecessors,ple:checkpoint.ple,gdn:checkpoint.gdn,tails})
    }
    /// The cells `first..first + tokens` of every resident layer (the session stands at or beyond `first + tokens`).
    pub(in crate::qwen_forward) fn park_block(&self,layers:&[Option<ResidentQsaLayer<'driver>>;STATE_CAPACITY],
        first:usize,tokens:usize)->Result<ParkedBlock>{
        if self.state_lag.is_some()||(first+tokens) as u64>self.next_position{return Err(Error::InvalidPosition);}
        let mut out:[Option<ParkedLayerSpan>;STATE_CAPACITY]=std::array::from_fn(|_|None);
        for slot in 0..48{match(&layers[slot],self.qsa_layers[slot]){
            (Some(layer),true)=>out[slot]=Some(layer.export_span(first,tokens)?),
            (None,false)=>{}
            _=>return Err(Error::IdentityMismatch),
        }}
        Ok(ParkedBlock{first_token:first,tokens,layers:out})
    }
    /// Make the session and the twelve physical layers stand at `parked`, writing the cells of `blocks` (the layers'
    /// cells below the position that no block names must already hold the parked prefix; the caller knows which).
    /// Unlike `restore_original_checkpoint` this accepts a point of ANOTHER lineage, because everything a lineage
    /// witness would vouch for is re-written or re-minted from this session's own owners. The branch generation
    /// is bumped first, fencing every older checkpoint.
    pub(in crate::qwen_forward) fn import_parked(&mut self,binding:&ModelBinding,
        dense:&DenseWeightCache<'driver>,layers:&mut[Option<ResidentQsaLayer<'driver>>;STATE_CAPACITY],
        parked:&ParkedSession,blocks:&[&ParkedBlock])->Result<()>{
        let origin=self.target_origin()?;
        if !self.binding.matches(&binding.identity())||self.layer_count!=48||parked.position>=u64::from(binding.input_constants().context_length()){
            return Err(Error::IdentityMismatch);
        }
        let _=origin;
        for slot in 0..48{
            let wanted=self.qsa_layers[slot];
            if wanted!=layers[slot].is_some()||wanted!=parked.tails[slot].is_some()
                ||blocks.iter().any(|b|b.layers[slot].is_some()!=wanted){return Err(Error::IdentityMismatch);}
        }
        let generation=self.checkpoint_generation.checked_add(1).ok_or(Error::Overflow)?;
        {let _p=super::super::super::original_serve_profile::span("prefix.import_sync");self.complete_cuda()?;}
        self.checkpoint_generation=generation;
        let context=dense.retained_context(binding,self.mtp_context()?)?;
        let mut workspace={let _p=super::super::super::original_serve_profile::span("prefix.import_workspace");dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?};
        let mut restored=std::array::from_fn(|_|None);let mut first_error=None;
        let end=usize::try_from(parked.position).map_err(|_|Error::Overflow)?;
        for(slot,layer)in layers.iter_mut().enumerate(){if let Some(layer)=layer{
            let spans:Vec<&ParkedLayerSpan>=blocks.iter().filter_map(|b|b.layers[slot].as_ref()).collect();
            let tail=parked.tails[slot].as_deref().ok_or(Error::IdentityMismatch)?;
            match layer.import(binding,dense,self,tail,&spans,end,&mut workspace){Ok(current)=>restored[slot]=Some(current),
                Err(error)=>{first_error.get_or_insert(error);}}
        }}
        drop(workspace);
        if let Some(error)=first_error{self.note_mtp_failure(&error);return Err(error);}
        self.complete_cuda()?;
        self.next_position=parked.position;self.predecessors=parked.predecessors;
        self.ple_state=parked.ple.clone();self.gdn_states=parked.gdn.clone();
        self.state_lag=None;
        self.qsa_states=std::array::from_fn(|_|None);self.resident_qsa_states=restored;Ok(())
    }
}
