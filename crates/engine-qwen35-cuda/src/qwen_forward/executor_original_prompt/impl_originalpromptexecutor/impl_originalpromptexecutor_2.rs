//! Moved out of the parent module by STRA-338: impl OriginalPromptExecutor.

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalPromptExecutor<'ctx>{
    /// Eager model/session owners precede expert prefix planning. The twelve
    /// resident checkpoints are installed together only after all producers exist.
    pub(in crate::qwen_forward) fn new(binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&mut QwenSession<'ctx>,context:&'ctx Context<'ctx>,moe:&MoeWeightCache<'ctx>,
        embedding:&OriginalPromptEmbedding<'ctx>,capacity:usize,max_t:usize,fused:bool,
    )->Result<Self>{
        // Pinned-pack source: the MoE cache already holds and charged the roles.
        let retained=moe.retain_original_mtp_weights(binding,context)?;
        Self::new_with_mtp_weights(binding,dense,session,context,retained,embedding,capacity,max_t,fused)
    }
    /// Same construction over any retained MTP role bank (the pinned pack, or
    /// the Original-literal RT directory bank of `select_rt_mtp`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn new_with_mtp_weights(binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&mut QwenSession<'ctx>,context:&'ctx Context<'ctx>,retained:RetainedOriginalMtpWeights<'ctx>,
        embedding:&OriginalPromptEmbedding<'ctx>,capacity:usize,max_t:usize,fused:bool,
    )->Result<Self>{
        if binding.layer_count()!=48||!(1..=8192).contains(&capacity)||!(1..=8).contains(&max_t)
            ||dense.native_prompt_capacity(binding,context)?!=capacity
            ||!std::ptr::eq(context,session.mtp_context()?){return Err(Error::IdentityMismatch);}
        let mut owner=Self{context,binding:binding.identity(),capacity,fused,prompt:None,gdn:None,qsa:None,
            transport:None,attention:None,mtp_prefill:None,mtp_scalar:None,mtp_scalar_weights:None,
            mtp_weights:None,mtp_full:None,max_t,layers:std::array::from_fn(|_|None),failed:false};
        let result=(||{
            owner.prompt=Some(context.original_prompt_device(capacity,PleBf16Mode::HighOnly,GrNativeProfile::HighOnly).map_err(driver_error)?);
            owner.gdn=Some(context.original_gdn_prompt_device(capacity,GrNativeProfile::HighOnly).map_err(driver_error)?);
            owner.qsa=Some(context.original_qsa_resident_prompt_device(capacity,QsaNativePacking::HighOnly).map_err(driver_error)?);
            owner.transport=Some(context.original_qsa_resident_transport().map_err(driver_error)?);
            owner.attention=Some(context.original_qsa_resident_attention(capacity).map_err(driver_error)?);
            owner.mtp_prefill=Some(context.original_mtp_prefill().map_err(driver_error)?);
            owner.mtp_scalar_weights=Some(retained.scalar_prefill_weights(binding,context,embedding)?);
            owner.mtp_weights=Some(retained);
            owner.mtp_scalar=Some(context.original_mtp_scalar_prefill(max_t,capacity).map_err(driver_error)?);
            let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            for layer in binding.ordered_layers(){if layer.kind()==BoundLayerKind::Qsa{
                let id=LayerId::new(layer.index()as u64,Dimension::new(48)?)?;
                let empty=session.original_qsa_seed(binding,id)?;
                let index=context.original_qsa_resident_index().map_err(driver_error)?;
                let kv=context.qsa_prompt_kv().map_err(driver_error)?.into_original_mapped_journal().map_err(driver_error)?;
                owner.layers[layer.index()as usize]=Some(ResidentQsaLayer::new(binding,dense,session,&empty,index,kv,&mut workspace)?);
            }}
            drop(workspace);
            let priors=std::array::from_fn(|slot|owner.layers[slot].as_ref().map(ResidentQsaLayer::current));
            session.install_original_qsa_seed_set(binding,priors)?;Ok(())
        })();
        if let Err(primary)=result{let _=owner.close_inner();return Err(primary);}
        Ok(owner)
    }
    /// The immutable MTP roles this executor retains (the RT bank's on the product path).
    pub(in crate::qwen_forward) fn retained_mtp_weights(&self)->Option<&RetainedOriginalMtpWeights<'ctx>>{self.mtp_weights.as_ref()}
    /// Joins the source-created full MTP graph owner to this exact prompt
    /// executor.  The draft session is validated against the same target
    /// session before it leaves the assembly, so callers cannot pair a full
    /// graph with a separately allocated MTP ring.
    pub(in crate::qwen_forward) fn install_full_mtp(&mut self,binding:&ModelBinding,
        session:&QwenSession<'ctx>,assembly:OriginalMtpFullAssembly<'ctx>)->Result<OriginalDraftSession<'ctx>>{
        if self.failed||self.context.is_poisoned()||!self.binding.matches(&binding.identity())
            ||!std::ptr::eq(self.context,session.mtp_context()?)||self.mtp_full.is_some(){return Err(Error::IdentityMismatch);}
        assembly.draft.checkpoint(binding,session)?;
        assembly.owner.validate(binding,self.context,self.max_t)?;
        self.mtp_full=Some(assembly.owner);
        Ok(assembly.draft)
    }
    /// Source-level MTP selection, the `--mtp DIR` branch of generate.cpp
    /// (`mtp.load` ... `mtp.bind`): load the RT directory banks (dense.txt,
    /// dense.bin, experts.bin, nine-name check), build the prompt executor over
    /// those exact retained roles, then bind the native head (optional
    /// draft_vocab subset), the shared scalar/full/ring layout, the coupled
    /// setup and the actor, and install the matching draft session.
    ///
    /// Returns both owners; the draft session is the sole mutator of the
    /// ring, the executor holds the actor.  Any failure releases everything
    /// built so far through the owners' own closure order.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn select_rt_mtp(binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&mut QwenSession<'ctx>,context:&'ctx Context<'ctx>,embedding:&OriginalPromptEmbedding<'ctx>,
        output:&OriginalNativeOutput<'ctx>,rt_directory:&std::path::Path,capacity:usize,fused:bool,
        request:&OriginalMtpRequest)->std::result::Result<(Self,OriginalDraftSession<'ctx>),OriginalMtpLoadError>{
        if !(1..=8).contains(&request.max_t)||request.prompt_capacity!=capacity||binding.layer_count()!=48{
            return Err(Error::IdentityMismatch.into());}
        let bank=context.original_mtp_rt_bank(rt_directory,binding.expert_count() as usize)?;
        let retained=RetainedOriginalMtpWeights::from_rt_bank(binding,context,&bank)?;
        // The bank object is only a loader receipt: every allocation it holds is
        // shared with (or retained alongside) `retained`.
        drop(bank);
        let mut executor=Self::new_with_mtp_weights(binding,dense,session,context,retained.clone(),embedding,
            capacity,request.max_t,fused)?;
        let assembly=OriginalMtpFullOwner::assemble_rt(binding,session,context,&retained,embedding,output,request,rt_directory)?;
        let draft=executor.install_full_mtp(binding,session,assembly)?;
        Ok((executor,draft))
    }
    /// The loaded `MtpDrafter` of this executor.  The caller still borrows the
    /// ring through the draft session (`with_pending_ring`,
    /// `with_mtp_transition_ring`), which keeps SessionState as the sole mutable
    /// authority for its snapshot.
    pub(in crate::qwen_forward) fn mtp_actor(&mut self,binding:&ModelBinding)
        ->Result<&mut leleka_cuda_driver::OriginalMtpActor<'ctx>>{
        let(context,max_t)=(self.context,self.max_t);
        self.mtp_full.as_mut().ok_or(Error::IdentityMismatch)?.actor_mut(binding,context,max_t)
    }
    /// generate.cpp `mtp.set_prompt_len(n)`.
    pub(in crate::qwen_forward) fn set_mtp_prompt_len(&mut self,binding:&ModelBinding,n:i64)->Result<()> {
        self.mtp_actor(binding)?.set_prompt_len(n);Ok(())
    }
    /// generate.cpp `mtp.set_max_drafts(S_mtp - 1)`.
    pub(in crate::qwen_forward) fn set_mtp_max_drafts(&mut self,binding:&ModelBinding,k:i32)->Result<()> {
        self.mtp_actor(binding)?.set_max_drafts(k);Ok(())
    }
    /// `MtpDrafter::idle()`: drain its own capture stream, nothing else.
    pub(in crate::qwen_forward) fn mtp_idle(&mut self,binding:&ModelBinding)->Result<()> {
        self.mtp_actor(binding)?.idle().map_err(driver_error)
    }
    /// End of a request's verifier: release what the MTP drafter bound to that verifier's bank (its cached round programs read the
    /// bank's final-R span and its tail keeps the last staged window), so the bank can close and the next request's first draft
    /// captures against its own bank. See `OriginalMtpActor::release_verifier_bindings`.
    pub(in crate::qwen_forward) fn mtp_release_verifier(&mut self,binding:&ModelBinding)->Result<()> {
        self.mtp_actor(binding)?.release_verifier_bindings().map_err(driver_error)
    }
    /// `MtpDrafter::device()`.
    pub(in crate::qwen_forward) fn mtp_device(&mut self,binding:&ModelBinding)->Result<i32> {
        Ok(self.mtp_actor(binding)?.device())
    }
    /// generate.cpp `if (resume > 0 && reread_to <= 0) mtp.kv_restore(resume)`
    /// on the retained ring of the CURRENT, already restored target branch.
    pub(in crate::qwen_forward) fn mtp_kv_restore(&mut self,binding:&ModelBinding,
        session:&QwenSession<'ctx>,draft:&mut OriginalDraftSession<'ctx>,upto:i64)->Result<()> {
        let origin=session.target_origin()?;
        let actor=self.mtp_actor(binding)?;
        draft.with_mtp_current_ring(binding,session,&origin,|ring,prior|actor.kv_restore(ring,prior,upto).map_err(driver_error))
    }
    /// One-way handoff of the twelve resident QSA layers (index image + mapped K/V) to the native
    /// verifier for a decode phase. All twelve are validated before any is moved, so a refusal leaves the
    /// executor whole. While the owners are out the executor cannot run a prompt transaction; `adopt_qsa_owners`
    /// takes the very same physical owners back.
    #[allow(clippy::type_complexity)]
    pub(in crate::qwen_forward) fn take_qsa_owners(&mut self)->Result<[Option<(leleka_cuda_driver::OriginalQsaResidentIndex<'ctx>,
        leleka_cuda_driver::OriginalQsaMappedJournal<'ctx>)>;48]>{
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        for layer in self.layers.iter().flatten(){layer.check_handoff()?;}
        if self.layers.iter().flatten().count()!=12{return Err(Error::IdentityMismatch);}
        let mut owners:[Option<(leleka_cuda_driver::OriginalQsaResidentIndex<'ctx>,leleka_cuda_driver::OriginalQsaMappedJournal<'ctx>)>;48]=
            std::array::from_fn(|_|None);
        for(slot,layer)in self.layers.iter_mut().enumerate(){if let Some(layer)=layer.take(){
            // the session keeps the lineage prior; only the physical owners travel
            let(index,kv,_prior)=layer.into_verifier_owners()?;owners[slot]=Some((index,kv));
        }}
        Ok(owners)
    }
    /// The reverse of `take_qsa_owners`, after the verifier closed and its journal returned the owners.
    /// Each layer is rebuilt at the session's current lineage witness and its physical image rolled back to
    /// it (a no-op copy when the last window committed; the repair when a window was abandoned). The
    /// roll-back mints a fresh witness object per layer for the SAME lineage, so the session adopts those
    /// objects before the layers can be used again (a layer and the session must name one witness).
    #[allow(clippy::type_complexity)]
    pub(in crate::qwen_forward) fn adopt_qsa_owners(&mut self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&mut QwenSession<'ctx>,owners:[Option<(leleka_cuda_driver::OriginalQsaResidentIndex<'ctx>,
        leleka_cuda_driver::OriginalQsaMappedJournal<'ctx>)>;48])->Result<()>{
        if self.failed||self.context.is_poisoned()||self.layers.iter().any(Option::is_some){return Err(Error::IdentityMismatch);}
        let witnesses=session.original_qsa_witnesses()?;
        let context=dense.retained_context(binding,session.mtp_context()?)?;
        let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
        let mut first=None;
        for(slot,owner)in owners.into_iter().enumerate(){if let Some((index,kv))=owner{
            let rebuilt=witnesses[slot].clone().ok_or(Error::IdentityMismatch).and_then(|prior|
                ResidentQsaLayer::from_verifier_owners(binding,dense,session,index,kv,prior,&mut workspace));
            match rebuilt{Ok(layer)=>self.layers[slot]=Some(layer),Err(error)=>{first.get_or_insert(error);}}
        }}
        drop(workspace);
        if let Some(error)=first{self.failed=true;return Err(error);}
        let current:[Option<ResidentQsaPrior<'ctx>>;48]=std::array::from_fn(|slot|self.layers[slot].as_ref().map(ResidentQsaLayer::current));
        let adopted=session.adopt_original_qsa_witnesses(current);
        if adopted.is_err(){self.failed=true;}
        adopted
    }
    /// The session's Original checkpoint (position, predecessors, PLE/GDN priors and the twelve resident QSA
    /// witnesses). Refused while the recurrent priors lag a verified-window publication.
    pub(in crate::qwen_forward) fn checkpoint_session(&mut self,binding:&ModelBinding,
        session:&mut QwenSession<'ctx>)->Result<OriginalSessionCheckpoint<'ctx>>{
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if self.layers.iter().flatten().count()!=12{return Err(Error::IdentityMismatch);}
        session.original_checkpoint(binding)
    }
    /// Prefix cache: park the point the session stands at (see `ParkedSession`).
    pub(in crate::qwen_forward) fn park_session(&mut self,binding:&ModelBinding,
        session:&mut QwenSession<'ctx>)->Result<ParkedSession>{
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if self.layers.iter().flatten().count()!=12{return Err(Error::IdentityMismatch);}
        session.park_original(binding,&self.layers)
    }
    /// Prefix cache: the cells `first..first + tokens` of the twelve layers as plain bytes.
    pub(in crate::qwen_forward) fn park_block(&self,session:&QwenSession<'ctx>,first:usize,tokens:usize)->Result<ParkedBlock>{
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if self.layers.iter().flatten().count()!=12{return Err(Error::IdentityMismatch);}
        session.park_block(&self.layers,first,tokens)
    }
    /// Prefix cache: make the session and the twelve layers stand at `parked`, writing `blocks`. A failure poisons
    /// the executor, as for `restore_session`.
    pub(in crate::qwen_forward) fn import_session(&mut self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&mut QwenSession<'ctx>,parked:&ParkedSession,blocks:&[&ParkedBlock])->Result<()>{
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        let imported=session.import_parked(binding,dense,&mut self.layers,parked,blocks);
        if imported.is_err(){self.failed=true;}
        imported
    }
    /// Roll the session AND the twelve physical resident layers back to `checkpoint` (a request reset to the
    /// empty prompt, or an abandoned prompt transaction). A failure poisons the executor.
    pub(in crate::qwen_forward) fn restore_session(&mut self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&mut QwenSession<'ctx>,checkpoint:&OriginalSessionCheckpoint<'ctx>)->Result<()>{
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        let restored=session.restore_original_checkpoint(binding,dense,&mut self.layers,checkpoint);
        if restored.is_err(){self.failed=true;}
        restored
    }
    /// Whether the twelve resident layers are home (a prompt transaction can run).
    pub(in crate::qwen_forward) fn qsa_owners_home(&self)->bool{self.layers.iter().flatten().count()==12}
    pub(in super::super) fn validate(&self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>)->Result<()> {
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if !self.binding.matches(&binding.identity())||!std::ptr::eq(self.context,session.mtp_context()?)
            ||dense.native_prompt_capacity(binding,self.context)?!=self.capacity{return Err(Error::IdentityMismatch);}
        dense.validate(binding)?;Ok(())
    }
}
