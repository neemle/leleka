//! Genuine layer-major Original prompt transaction. Initial embeddings are
//! host inputs; the R payload then stays in one affine device arena. End-only
//! state is never relabelled as an earlier causal row or scalar transaction.
use super::*;
use std::cell::{Cell, RefCell};
use super::super::qsa_index::prompt_device::resident_device::{ResidentQsaPrior,ResidentQsaSeal,ResidentQsaLayer,ParkedLayerSpan};
use super::super::dense_weight_cache::DenseWeightCache;
#[path="session_original_draft.rs"]
pub(in crate::qwen_forward) mod draft;

/// Actual tokenized request owner. Known-next conditioning IDs are read from
/// this same immutable input, never from a sampled or caller-labelled token.
pub(in crate::qwen_forward) struct OriginalPromptInput{binding:BindingIdentity,tokens:Box<[TokenId]>}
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

/// Actual resident checkpoints are separate from legacy host QSA snapshots.
/// The immutable index tail/dead checkpoint and mapped positional bounds keep
/// their real owners; restoration must also touch all twelve physical layers.
pub(in crate::qwen_forward) struct OriginalSessionCheckpoint<'driver>{
    origin:TargetStepOrigin,predecessors:[i32;2],ple:Option<PlePrior>,
    gdn:[Option<GdnPrior>;STATE_CAPACITY],qsa:[Option<ResidentQsaPrior<'driver>>;STATE_CAPACITY],
}
impl<'driver> OriginalSessionCheckpoint<'driver>{
    /// The empty-prompt checkpoint taken at load, re-stamped onto the session's CURRENT branch generation
    /// (every restore bumps it, which fences old checkpoints). Only the position-0 checkpoint can be
    /// re-stamped: the empty lineage holds no history, so it names the same state on every branch.
    pub(in crate::qwen_forward) fn rebased_empty(&self,session:&QwenSession<'driver>)->Result<Self>{
        let current=session.target_origin()?;
        if self.origin.next_position()!=0||!self.origin.same_session(&current)||self.ple.is_some()
            ||self.gdn.iter().any(Option::is_some){return Err(Error::IdentityMismatch);}
        let origin=super::checkpoint::origin_at(session,0);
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
        let origin=super::checkpoint::origin_at(session,position);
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

/// A session point that belongs to no lineage (prefix cache, `docs/prefix-cache.md`): the position, the recurrent
/// and PLE host priors (immutable images, shared by reference) and, per resident QSA layer, the bytes of its index
/// checkpoint tail. The K/V cells and pooled index rows below the position are parked separately as
/// [`ParkedBlock`]s, because they are shared by every point of the same token prefix.
pub(in crate::qwen_forward) struct ParkedSession{
    position:u64,predecessors:[i32;2],ple:Option<PlePrior>,
    gdn:[Option<GdnPrior>;STATE_CAPACITY],tails:[Option<Vec<u8>>;STATE_CAPACITY],
}
impl ParkedSession{
    pub(in crate::qwen_forward) fn next_position(&self)->u64{self.position}
    /// Host bytes this point pins (priors counted in full even where a neighbouring point shares an image).
    pub(in crate::qwen_forward) fn host_bytes(&self)->usize{
        self.ple.as_ref().map_or(0,PlePrior::host_bytes)+self.gdn.iter().flatten().map(GdnPrior::host_bytes).sum::<usize>()
            +self.tails.iter().flatten().map(Vec::len).sum::<usize>()
    }
}
/// The cells `first_token .. first_token + tokens` of every resident QSA layer, as plain bytes.
pub(in crate::qwen_forward) struct ParkedBlock{
    first_token:usize,tokens:usize,layers:[Option<ParkedLayerSpan>;STATE_CAPACITY],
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
        {let _p=super::super::original_serve_profile::span("prefix.import_sync");self.complete_cuda()?;}
        self.checkpoint_generation=generation;
        let context=dense.retained_context(binding,self.mtp_context()?)?;
        let mut workspace={let _p=super::super::original_serve_profile::span("prefix.import_workspace");dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?};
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum DevicePhase { Staging, Ready(GrRole), Read(GrRole), Final, Published }

/// Shared only by authentic source rows and their physical producer products.
/// Mutations are private and follow completed upload/read/injection boundaries.
pub(in crate::qwen_forward) struct OriginalPromptPhase {
    binding: BindingIdentity,
    source:Rc<OriginalPromptInput>,
    origin: TargetStepOrigin,
    owner: Rc<()>,
    phase: Cell<DevicePhase>,
    ple_required: bool,
    ple_done: Cell<bool>,
    failed: Cell<bool>,
    rows: usize,
    first: u64,
    end: u64,
}
#[derive(Clone)]
pub(in crate::qwen_forward) struct OriginalPromptRowKey {
    phase: Rc<OriginalPromptPhase>,
    index: usize,
    token: TokenId,
    position: Position,
}
impl OriginalPromptPhase {
    pub(in crate::qwen_forward) fn validate_role(&self, binding:&BindingIdentity, role:GrRole, read:bool)->Result<()> {
        if self.failed.get() || !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        let expected = if read { DevicePhase::Read(role) } else { DevicePhase::Ready(role) };
        if self.phase.get()!=expected { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    pub(in crate::qwen_forward) fn initialize(&self,rows:usize)->Result<()> {
        if self.failed.get() || self.phase.get()!=DevicePhase::Staging || rows!=self.rows {
            return Err(Error::IdentityMismatch);
        }
        self.phase.set(DevicePhase::Ready(GrRole::Attention(0))); Ok(())
    }
    pub(in crate::qwen_forward) fn read(&self,role:GrRole)->Result<()> {
        self.prepare_read(role)?;
        self.phase.set(DevicePhase::Read(role)); Ok(())
    }
    pub(in crate::qwen_forward) fn prepare_read(&self,role:GrRole)->Result<()> {
        self.validate_role(&self.binding,role,false)?;
        if role==GrRole::Attention(1) && self.ple_required && !self.ple_done.get() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn inject(&self,from:GrRole,to:GrRole)->Result<()> {
        self.validate_role(&self.binding,from,true)?;
        let expected = match from {
            GrRole::Attention(layer)=>GrRole::Ffn(layer),
            GrRole::Ffn(47)=>GrRole::Final,
            GrRole::Ffn(layer) if layer<47=>GrRole::Attention(layer+1),
            _=>return Err(Error::IdentityMismatch),
        };
        if to!=expected { return Err(Error::IdentityMismatch); }
        self.phase.set(DevicePhase::Ready(to)); Ok(())
    }
    pub(in crate::qwen_forward) fn ple_complete(&self)->Result<()> {
        self.validate_role(&self.binding,GrRole::Attention(1),false)?;
        if !self.ple_required || self.ple_done.replace(true) { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    pub(in crate::qwen_forward) fn seal_final(&self)->Result<()> {
        self.validate_role(&self.binding,GrRole::Final,false)?;
        if self.ple_required && !self.ple_done.get() {return Err(Error::IdentityMismatch);}
        self.phase.set(DevicePhase::Final); Ok(())
    }
    pub(in crate::qwen_forward) fn same(&self,other:&Self)->bool {
        Rc::ptr_eq(&self.owner,&other.owner) && self.origin.same_prefix(&other.origin)
    }
    pub(in crate::qwen_forward) fn journal_owner(&self)->Rc<()>{Rc::clone(&self.owner)}
}
impl OriginalPromptRowKey {
    pub(in crate::qwen_forward) fn validate_initial(&self,binding:&BindingIdentity,input:&InputReady)->Result<()> {
        if self.phase.failed.get() || self.phase.phase.get()!=DevicePhase::Staging
            || !self.phase.binding.matches(binding) || !input.binding_identity().matches(binding)
            || self.index>=self.phase.rows || self.token!=input.token() || self.position!=input.position()
            || self.phase.first.checked_add(self.index as u64)!=Some(self.position.get()) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate(&self,binding:&BindingIdentity,input:&InputReady,
        role:GrRole,read:bool)->Result<TokenLayer> {
        self.phase.validate_role(binding,role,read)?;
        if self.index>=self.phase.rows || self.token!=input.token() || self.position!=input.position()
            || !input.binding_identity().matches(binding)
            || self.phase.first.checked_add(self.index as u64)!=Some(self.position.get()) {
            return Err(Error::IdentityMismatch);
        }
        let layer=match role {GrRole::Attention(layer)|GrRole::Ffn(layer)=>layer,
            GrRole::Final=>return Err(Error::IdentityMismatch)};
        Ok(TokenLayer::new(self.token,self.position,LayerId::new(layer as u64,Dimension::new(48)?)?))
    }
    pub(in crate::qwen_forward) fn phase(&self)->Rc<OriginalPromptPhase>{Rc::clone(&self.phase)}
    pub(in crate::qwen_forward) fn ordinal(&self)->usize{self.index}
}

pub(in crate::qwen_forward) struct OriginalPromptTxn<'session,'driver> {
    session:&'session mut QwenSession<'driver>,
    phase:Rc<OriginalPromptPhase>,
    tokens:Vec<TokenId>,
    inputs:Vec<Rc<InputReady>>,
    predecessors:[i32;2],
    next_ple:RefCell<Option<PlePrior>>,
    ple_prior:RefCell<Option<PlePrior>>,
    gdn_priors:RefCell<[Option<GdnPrior>;STATE_CAPACITY]>,
    next_gdn:RefCell<[Option<GdnPrior>;STATE_CAPACITY]>,
    next_qsa:RefCell<[Option<ResidentQsaSeal<'driver>>;STATE_CAPACITY]>,
    gdn_completed:Cell<u64>,
    qsa_completed:Cell<u64>,
}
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
    fn check(&self)->Result<()> {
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
    pub(in crate::qwen_forward) fn validate_final(&self,completed:&super::super::prompt_device_rows::PromptDeviceFinal)->Result<()> {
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
        completed:&super::super::prompt_device_rows::PromptDeviceFinal,
        draft:&mut draft::OriginalDraftSession<'driver>,
        draft_kv:&super::super::prompt_device_rows::OriginalDraftKvPending,
        sample:&super::super::output::OriginalPromptSample)->Result<(TargetStepOrigin,Option<TokenId>)> {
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
        let actual=super::checkpoint::committed_origin(self.session);
        draft_permit.publish_validated(actual.clone());
        Ok((actual,output))
    }
}
