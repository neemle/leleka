//! Whole layer-major Original prefill on one actual affine arena. The target
//! result stays pending until the real MTP forward owner joins publication.
//! This is an unselected source port, not a serving qualification.
use super::*;
use super::super::{dense_weight_cache::DenseWeightCache,moe_weight_cache::{MoeWeightCache,RetainedOriginalMtpWeights}};
use super::super::prompt_device_rows::{PromptDeviceSource,PromptDeviceRows,PromptDeviceNormedRows,PromptDeviceFinal};
use super::super::session::original_prompt::{OriginalPromptTxn,OriginalSessionCheckpoint,OriginalPromptInput,ParkedSession,ParkedBlock};
use super::super::qsa_index::prompt_device::resident_device::{ResidentQsaLayer,ResidentQsaPrior};
use super::super::output::OriginalPromptSample;
use super::super::session::original_prompt::draft::{OriginalDraftSession,OriginalDraftCheckpoint};
use super::super::output_native::OriginalNativeOutput;
use super::super::original_mtp_full_owner::{OriginalMtpFullAssembly,OriginalMtpFullOwner,OriginalMtpLoadError,OriginalMtpRequest};
use super::super::prompt_device_rows::{OriginalDraftKvPending,OriginalPromptDraftOutcome};
#[path="original_prompt_embedding.rs"]
pub(in crate::qwen_forward) mod embedding;
use embedding::OriginalPromptEmbedding;
use super::super::prefill_profile::{self as prof,Stage as PStage};
use super::super::input::StagedInput;
use leleka_cuda_driver::{Context,OriginalPromptDevice,PromptInputStage,OriginalGdnPromptDevice,OriginalQsaResidentPromptDevice,
    OriginalQsaResidentTransport,OriginalQsaResidentAttention,OriginalPrefillArena,
    GrNativeProfile,PleBf16Mode,QsaNativePacking,OriginalMtpPrefill,
    OriginalMtpScalarPrefill,OriginalMtpRetainedScalarWeights,OriginalMtpScalarPolicy};

pub(in crate::qwen_forward) struct OriginalPromptExecutor<'ctx>{
    pub(in crate::qwen_forward) context:&'ctx Context<'ctx>,binding:BindingIdentity,capacity:usize,fused:bool,
    prompt:Option<OriginalPromptDevice<'ctx>>,gdn:Option<OriginalGdnPromptDevice<'ctx>>,
    qsa:Option<OriginalQsaResidentPromptDevice<'ctx>>,transport:Option<OriginalQsaResidentTransport<'ctx>>,
    attention:Option<OriginalQsaResidentAttention<'ctx>>,
    mtp_prefill:Option<OriginalMtpPrefill<'ctx>>,
    mtp_scalar:Option<OriginalMtpScalarPrefill<'ctx>>,
    mtp_scalar_weights:Option<std::rc::Rc<OriginalMtpRetainedScalarWeights<'ctx>>>,
    mtp_weights:Option<RetainedOriginalMtpWeights<'ctx>>,
    // Installed only through `install_full_mtp`: this full owner and the
    // returned draft session share the literal MtpDrafter physical ring.
    mtp_full:Option<OriginalMtpFullOwner<'ctx>>,
    max_t:usize,
    layers:[Option<ResidentQsaLayer<'ctx>>;48],failed:bool,
}
/// `LELEKA_PREFILL_STAGED_INPUT=0` keeps the per-token host path of the KAR inputs (the A/B arm).
fn staged_input_enabled()->bool{
    static ON:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ON.get_or_init(||std::env::var("LELEKA_PREFILL_STAGED_INPUT").map_or(true,|v|v!="0"))
}
enum Carrier<'w,'arena,'loan,'ctx>{
    Plain(PromptDeviceRows<'static,'arena,'loan,'ctx>),
    Normed(PromptDeviceNormedRows<'w,'static,'arena,'loan,'ctx>),
}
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
    fn validate(&self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>)->Result<()> {
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if !self.binding.matches(&binding.identity())||!std::ptr::eq(self.context,session.mtp_context()?)
            ||dense.native_prompt_capacity(binding,self.context)?!=self.capacity{return Err(Error::IdentityMismatch);}
        dense.validate(binding)?;Ok(())
    }
    /// No target position is advanced here. Every read is actual GR arithmetic;
    /// recurrent/KV/PLE seals belong to the same still-private source transaction.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn forward<'session,'program,'loan>(
        &'program mut self,binding:&'program ModelBinding,dense:&'program DenseWeightCache<'ctx>,
        session:&'session mut QwenSession<'ctx>,source:&std::rc::Rc<OriginalPromptInput>,count:usize,
        mut kar:Option<&mut KarPleCache<'ctx>>,moe:&mut MoeWeightCache<'ctx>,
        arena:&mut OriginalPrefillArena<'loan,'ctx>,
        draft:&'program mut OriginalDraftSession<'ctx>,embedding:&OriginalPromptEmbedding<'ctx>,
        policy:&OriginalMtpScalarPolicy,mut cancelled:impl FnMut()->bool,
    )->Result<OriginalPromptPending<'session,'program,'ctx>>{
        self.validate(binding,dense,session)?;
        let first_position=session.target_origin()?.next_position();
        let tokens=source.window(binding,first_position,count)?;
        crate::bringup_trace!("DBG[{:.0}s] forward: tokens={} self.capacity={} arena.capacity={} count={count}",crate::qwen_forward::original_serve_stack::dbg_el(),tokens.len(),self.capacity,arena.capacity());
        let _launch_sync=leleka_cuda_driver::PromptSyncTrace::enter();
        if tokens.is_empty()||tokens.len()>self.capacity||arena.capacity()!=self.capacity{return Err(Error::InvalidDimension);}
        let checkpoint=session.original_checkpoint(binding)?;
        let draft_checkpoint=draft.checkpoint(binding,session)?;
        let mut txn=OriginalPromptTxn::begin(session,binding,source,count)?;
        let profile_context=self.context;
        let drain=Some(profile_context as &dyn prof::Drain);
        let operation=(||{
            // The last prompt seed belongs to Original Verifier. Every row
            // admitted here must have its authentic next token in the source.
            txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
            let input_span=prof::span(PStage::Input,None);
            // KAR inputs are staged chunk-wide: embeddings broadcast and PLE rows decoded on the device
            // (LELEKA_PREFILL_STAGED_INPUT=0: the per-token host path, the A/B arm).
            let mut staged_input=None;let mut staged_ple=None;let mut first_predecessors:Option<[i32;2]>=None;
            if binding.kar_ple_binding().is_some()&&staged_input_enabled(){
                let mut staged=StagedInput::default();
                for &token in tokens{
                    txn.stage_input(|step|{let pos=step.position();
                        if first_predecessors.is_none(){first_predecessors=Some(step.input_predecessors()?);}
                        match kar.as_deref(){
                            Some(cache)=>InputStage::consume_kar_deferred(binding,cache,token,pos,step,&mut staged),
                            None=>Err(Error::IdentityMismatch),
                        }
                    })?;
                }
                let cache=kar.as_deref_mut().ok_or(Error::IdentityMismatch)?;
                let kar_binding=binding.kar_ple_binding().ok_or(Error::IdentityMismatch)?;
                let _ple_span=prof::span(PStage::InputPle,None);
                staged_ple=Some(cache.stage_batch(kar_binding,staged.ple_rows())?);
                staged_input=Some(staged);
            }else{
                for &token in tokens{
                    txn.stage_input(|step|{let pos=step.position();
                        match (binding.kar_ple_binding(),kar.as_deref_mut()){
                            (None,None)=>InputStage::consume(binding,token,pos,step),
                            (Some(_),Some(cache))=>InputStage::consume_kar(binding,cache,token,pos,step),
                            _=>Err(Error::IdentityMismatch),
                        }
                    })?;
                }
            }
            drop(input_span);
            let init_span=prof::span(PStage::Initialize,drain);
            let mut sources=Vec::new();sources.try_reserve_exact(tokens.len()).map_err(|_|Error::InputAllocation)?;
            let sources_span=prof::span(PStage::InitSources,None);
            for local in 0..tokens.len(){sources.push(PromptDeviceSource::from_original(binding,self.context,&txn,local)?);}
            drop(sources_span);
            let upload_span=prof::span(PStage::InitUpload,drain);
            let prompt=self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
            let lease=arena.begin_rows(tokens.len()).map_err(driver_error)?;
            let rows=match (staged_input.as_ref(),staged_ple){
                (Some(input),Some(ple))=>{
                    let cache=kar.as_deref_mut().ok_or(Error::IdentityMismatch)?;
                    let result={
                        let (ple_cache,ple_books)=cache.device_parts();
                        let stage=PromptInputStage{embedding_rows:input.embedding_rows(),embedding_index:input.embedding_index(),
                            ple_cache,ple_books,ple_updates:ple.updates(),ple_slots:ple.slots()};
                        PromptDeviceRows::initialize(binding,dense,self.context,prompt,lease,sources,Some(stage))
                    };
                    match result{
                        Ok(rows)=>{cache.commit(ple);rows},
                        // the device may already hold part of the scatter: the cache is not trusted again
                        Err(error)=>{cache.invalidate();return Err(error);},
                    }
                },
                _=>PromptDeviceRows::initialize(binding,dense,self.context,prompt,lease,sources,None)?,
            };
            drop(upload_span);drop(init_span);
            // The PLE packets of the next chunk are read from the archive on a thread of their own while this chunk computes
            // (they are a function of the tokens and the archive only); `stage_batch` of that chunk takes them from there.
            if let (Some(cache),Some(kar_binding),Some(mut before))=(kar.as_deref_mut(),binding.kar_ple_binding(),first_predecessors){
                let next_first=first_position+tokens.len() as u64;
                let want=self.capacity.min(source.len().saturating_sub(next_first as usize));
                if want>0{
                    if let Ok(next)=source.window(binding,next_first,want){
                        for &token in tokens{before=[before[1],token.get() as i32];}
                        if let Ok(rows)=InputStage::ple_rows_ahead(binding,before,next){cache.read_ahead(kar_binding,&rows);}
                    }
                }
            }
            let mut carrier=Carrier::Plain(rows);
            for layer in binding.ordered_layers(){
                let index=layer.index();let role=super::super::gr::GrRole::Attention(index);
                crate::bringup_trace!("DBG[{:.0}s] forward layer {index} {:?} begin",crate::qwen_forward::original_serve_stack::dbg_el(),layer.kind());
                if index==1{
                    let Carrier::Plain(mut rows)=carrier else{return Err(Error::IdentityMismatch);};
                    {let _span=prof::span(PStage::Validate,None);rows.validate_original_rows(binding,dense)?;}
                    let _span=prof::span(PStage::Ple,drain);
                    let prior=txn.ple_prior()?;
                    let mut history=InputStage::prepare_original_prompt_history(binding,dense,self.context,&txn)?;
                    rows=rows.apply_ple(binding,dense,prompt,&mut history)?;
                    InputStage::finish_original_prompt_history(binding,&txn,&prior,history)?;
                    // The completed PLE operation changes the real row state.
                    // Its output must pass fresh current-row validation.
                    carrier=Carrier::Plain(rows);
                }
                let mut read=match carrier{
                    Carrier::Plain(mut rows)=>{
                        {let _span=prof::span(PStage::Validate,None);rows.validate_original_rows(binding,dense)?;}
                        let _span=prof::span(PStage::AttnRead,drain);
                        rows.read(binding,dense,prompt,role)?
                    },
                    Carrier::Normed(mut rows)=>{
                        {let _span=prof::span(PStage::Validate,None);rows.validate_original_rows(binding,dense)?;}
                        let _span=prof::span(PStage::AttnRead,drain);
                        rows.read(binding,dense,prompt)?
                    },
                };
                crate::bringup_trace!("DBG[{:.0}s] L{index} attn-read ok",crate::qwen_forward::original_serve_stack::dbg_el());
                {let _span=prof::span(PStage::Validate,None);read.validate_original_rows(binding,dense)?;}
                let mixer_span=prof::span(match layer.kind(){BoundLayerKind::Gdn=>PStage::Gdn,BoundLayerKind::Qsa=>PStage::Qsa},drain);
                let mut ffn=if self.fused {
                    let rows=match layer.kind(){
                        BoundLayerKind::Gdn=>read.complete_original_gdn_normed(binding,dense,&txn,prompt,self.gdn.as_mut().ok_or(Error::IdentityMismatch)?)?,
                        BoundLayerKind::Qsa=>read.complete_original_qsa_normed(binding,dense,&txn,prompt,self.layers[index as usize].as_mut().ok_or(Error::IdentityMismatch)?,
                            self.qsa.as_mut().ok_or(Error::IdentityMismatch)?,self.transport.as_mut().ok_or(Error::IdentityMismatch)?,self.attention.as_mut().ok_or(Error::IdentityMismatch)?)?,
                    };Carrier::Normed(rows)
                }else{
                    let rows=match layer.kind(){
                        BoundLayerKind::Gdn=>read.complete_original_gdn(binding,dense,&txn,prompt,self.gdn.as_mut().ok_or(Error::IdentityMismatch)?)?,
                        BoundLayerKind::Qsa=>read.complete_original_qsa(binding,dense,&txn,prompt,self.layers[index as usize].as_mut().ok_or(Error::IdentityMismatch)?,
                            self.qsa.as_mut().ok_or(Error::IdentityMismatch)?,self.transport.as_mut().ok_or(Error::IdentityMismatch)?,self.attention.as_mut().ok_or(Error::IdentityMismatch)?)?,
                    };Carrier::Plain(rows)
                };
                drop(mixer_span);
                crate::bringup_trace!("DBG[{:.0}s] L{index} mixer ok",crate::qwen_forward::original_serve_stack::dbg_el());
                {let _span=prof::span(PStage::Validate,None);match &mut ffn{
                    Carrier::Plain(rows)=>{rows.validate_original_rows(binding,dense)?;},
                    Carrier::Normed(rows)=>{rows.validate_original_rows(binding,dense)?;},
                };}
                crate::bringup_trace!("DBG[{:.0}s] L{index} ffn-validate ok",crate::qwen_forward::original_serve_stack::dbg_el());
                let ffn_span=prof::span(PStage::FfnRead,drain);
                let mut read=match ffn{
                    Carrier::Plain(rows)=>rows.read(binding,dense,prompt,super::super::gr::GrRole::Ffn(index))?,
                    Carrier::Normed(rows)=>rows.read(binding,dense,prompt)?,
                };
                drop(ffn_span);
                {let _span=prof::span(PStage::Validate,None);read.validate_original_rows(binding,dense)?;}
                let moe_span=prof::span(PStage::Moe,drain);
                // Literal fused GR norm is prohibited across PLE and final head.
                carrier=if self.fused&&index!=0&&index!=47{
                    Carrier::Normed(read.complete_original_moe_normed(binding,dense,moe,prompt)?)
                }else{Carrier::Plain(read.complete_original_moe(binding,dense,moe,prompt)?)};
                drop(moe_span);
                crate::bringup_trace!("DBG[{:.0}s] L{index} moe ok",crate::qwen_forward::original_serve_stack::dbg_el());
            }
            let Carrier::Plain(mut rows)=carrier else{return Err(Error::IdentityMismatch);};
            // the chunk's expert stream (if any) ended with the last MoE layer; never carried past the layers
            moe.end_prompt_stream()?;
            let final_span=prof::span(PStage::Final,drain);
            crate::bringup_trace!("DBG[{:.0}s] forward: all layers ok, final row",crate::qwen_forward::original_serve_stack::dbg_el());
            let final_row=rows.preview_conditioning(binding,dense,&txn).map_err(|e|{crate::bringup_trace!("DBG[{:.0}s] preview_conditioning err {e:?}",crate::qwen_forward::original_serve_stack::dbg_el());e})?;
            crate::bringup_trace!("DBG[{:.0}s] final_row ok",crate::qwen_forward::original_serve_stack::dbg_el());
            // Bring-up gate (LELEKA_TRACE_PREFILL_R=1): FNV-1a of the bits of every row of the chunk's final residual R
            // (all four streams), for bit-exact A/B comparison of prefill variants. Slow (one drain per row); off by default.
            if std::env::var_os("LELEKA_TRACE_PREFILL_R").is_some(){
                let first=txn.start_position();let count=txn.len();
                let hash=rows.with_final_residual(binding,dense,&txn,&final_row,|residual|{
                    let mut hash=0xcbf29ce484222325u64;let mut rows_hash=Vec::with_capacity(count);
                    for index in 0..count{
                        let row=residual.read_prompt_row(index).map_err(driver_error)?;
                        let mut row_hash=0xcbf29ce484222325u64;
                        for value in row.iter(){for byte in value.to_le_bytes(){row_hash^=u64::from(byte);row_hash=row_hash.wrapping_mul(0x100000001b3);}}
                        hash^=row_hash;hash=hash.wrapping_mul(0x100000001b3);rows_hash.push(row_hash);
                    }
                    Ok((hash,rows_hash))
                })?;
                eprintln!("PREFILL-R first={first} rows={count} fnv1a64={:016x} first_row={:016x} last_row={:016x}",hash.0,hash.1[0],hash.1[count-1]);
            }
            let sample=OriginalPromptSample::conditioning(binding,&final_row,&txn).map_err(|e|{crate::bringup_trace!("DBG[{:.0}s] sample conditioning err {e:?}",crate::qwen_forward::original_serve_stack::dbg_el());e})?;
            crate::bringup_trace!("DBG[{:.0}s] sample ok",crate::qwen_forward::original_serve_stack::dbg_el());
            drop(final_span);
            let draft_span=prof::span(PStage::DraftKv,drain);
            let producer=self.mtp_prefill.as_mut().ok_or(Error::IdentityMismatch)?;
            // The scalar (short prompt) fallback must run on the drafter's OWN scalar owner: the ring of the shared layout is paired
            // with that owner's main arena, a standalone owner is refused with InvalidQwenShape.
            let (context,max_t)=(self.context,self.max_t);
            let scalar=self.mtp_full.as_mut().ok_or(Error::IdentityMismatch)?.actor_mut(binding,context,max_t)?;
            let scalar_weights=std::rc::Rc::clone(self.mtp_scalar_weights.as_ref().ok_or(Error::IdentityMismatch)?);
            let retained_mtp=self.mtp_weights.clone().ok_or(Error::IdentityMismatch)?;
            let draft_kv=draft.with_pending_ring(binding,&txn,|ring,prior,first_needed|{
                crate::bringup_trace!("DBG[{:.0}s] draft ring open first_needed={first_needed:?}",crate::qwen_forward::original_serve_stack::dbg_el());
                let mut workspace=dense.native_batch_workspace(binding,self.context)?.ok_or(Error::IdentityMismatch)?;
                let outcome=rows.record_original_draft_kv(binding,dense,moe,&txn,&final_row,sample.next(),
                    producer,&mut workspace,ring,prior,embedding.borrow(binding,self.context)?,first_needed,&policy.kv,&mut cancelled)?;
                crate::bringup_trace!("DBG[{:.0}s] record_original_draft_kv -> {}",crate::qwen_forward::original_serve_stack::dbg_el(),match &outcome{OriginalPromptDraftOutcome::Completed(_)=>"Completed",OriginalPromptDraftOutcome::Fallback(reason)=>{crate::bringup_trace!("DBG fallback reason: {reason:?}");"Fallback"},OriginalPromptDraftOutcome::Skipped=>"Skipped",OriginalPromptDraftOutcome::Cancelled=>"Cancelled"});
                let outcome=match outcome{
                    OriginalPromptDraftOutcome::Fallback(_)=>rows.record_original_scalar_draft_kv(
                        binding,dense,&retained_mtp,&txn,&final_row,sample.next(),scalar,&mut workspace,ring,prior,
                        scalar_weights,first_needed,policy,&mut cancelled)?,
                    other=>other,
                };
                crate::bringup_trace!("DBG[{:.0}s] after scalar fallback -> {}",crate::qwen_forward::original_serve_stack::dbg_el(),match &outcome{OriginalPromptDraftOutcome::Completed(_)=>"Completed",OriginalPromptDraftOutcome::Fallback(_)=>"Fallback",OriginalPromptDraftOutcome::Skipped=>"Skipped",OriginalPromptDraftOutcome::Cancelled=>"Cancelled"});
                match outcome{
                    OriginalPromptDraftOutcome::Completed(completed)=>Ok(completed),
                    // Optional unported storage and actual no-materialization
                    // need separate genuine outcomes; refusal advances neither.
                    OriginalPromptDraftOutcome::Fallback(_)|OriginalPromptDraftOutcome::Skipped|
                    OriginalPromptDraftOutcome::Cancelled=>Err(Error::Unsupported(Stage::Session)),
                }
            }).map_err(|e|{crate::bringup_trace!("DBG[{:.0}s] with_pending_ring err {e:?}",crate::qwen_forward::original_serve_stack::dbg_el());e})?;
            crate::bringup_trace!("DBG[{:.0}s] forward: draft kv ok",crate::qwen_forward::original_serve_stack::dbg_el());
            drop(draft_span);
            if cancelled(){return Err(Error::Unsupported(Stage::Session));}
            let _span=prof::span(PStage::FinishPreview,drain);
            rows.finish_after_preview(binding,dense,&txn,&final_row).map_err(|e|{crate::bringup_trace!("DBG[{:.0}s] finish_after_preview err {e:?}",crate::qwen_forward::original_serve_stack::dbg_el());e})?;
            Ok((final_row,sample,draft_kv))
        })();
        match operation{
            Err(primary)=>{
                crate::bringup_trace!("DBG[{:.0}s] forward operation failed: {primary:?}",crate::qwen_forward::original_serve_stack::dbg_el());
                // stop the chunk's expert stream before the transaction rolls back
                if moe.end_prompt_stream().is_err(){self.failed=true;}
                let cleanup=txn.abort_with_draft(binding,dense,&mut self.layers,&checkpoint,draft,&draft_checkpoint);
                if cleanup.is_err()||self.context.is_poisoned(){self.failed=true;}
                Err(primary)
            },
            Ok((completed,sample,draft_kv))=>Ok(OriginalPromptPending{txn:Some(txn),binding,dense,layers:&mut self.layers,
                failed:&mut self.failed,checkpoint,completed,sample,draft_kv,draft,draft_checkpoint}),
        }
    }
    pub(in crate::qwen_forward) fn close(mut self)->Result<()>{self.close_inner()}
    fn close_inner(&mut self)->Result<()>{
        let mut first=None;
        macro_rules! retire {($v:expr)=>{if let Some(owner)=$v.take(){if let Err(e)=owner.close().map_err(driver_error){first.get_or_insert(e);}}};}
        retire!(self.prompt);retire!(self.gdn);retire!(self.qsa);retire!(self.transport);retire!(self.attention);
        retire!(self.mtp_prefill);
        retire!(self.mtp_scalar);
        self.mtp_scalar_weights.take();
        self.mtp_weights.take();
        if let Some(owner)=self.mtp_full.take(){if let Err(error)=owner.close(){first.get_or_insert(error);}}
        for slot in &mut self.layers{if let Some(layer)=slot.take(){if let Err(e)=layer.close(){first.get_or_insert(e);}}}
        self.failed=true;first.map_or(Ok(()),Err)
    }
}
impl Drop for OriginalPromptExecutor<'_>{fn drop(&mut self){let _=self.close_inner();}}
/// Affine pending target. Discarding it restores the real physical accepted
/// prefix; no public target-only commit can expose an unwarmed draft session.
pub(in crate::qwen_forward) struct OriginalPromptPending<'session,'program,'ctx>{
    txn:Option<OriginalPromptTxn<'session,'ctx>>,binding:&'program ModelBinding,dense:&'program DenseWeightCache<'ctx>,
    layers:&'program mut[Option<ResidentQsaLayer<'ctx>>;48],checkpoint:OriginalSessionCheckpoint<'ctx>,
    failed:&'program mut bool,
    completed:PromptDeviceFinal,sample:OriginalPromptSample,draft_kv:OriginalDraftKvPending,
    draft:&'program mut OriginalDraftSession<'ctx>,draft_checkpoint:OriginalDraftCheckpoint,
}
impl OriginalPromptPending<'_, '_, '_>{
    /// Any fallible publication leaves the owning transaction present so Drop
    /// restores both real physical accepted prefixes. Success consumes it.
    pub(in crate::qwen_forward) fn publish(mut self)->Result<(TargetStepOrigin,Option<TokenId>)>{
        let result=self.txn.as_mut().ok_or(Error::IdentityMismatch)?.publish(self.binding,self.dense,self.layers,
            &self.completed,self.draft,&self.draft_kv,&self.sample);
        if result.is_ok(){self.txn.take();}
        result
    }
}
impl Drop for OriginalPromptPending<'_, '_, '_>{fn drop(&mut self){if let Some(txn)=self.txn.take(){
    if txn.abort_with_draft(self.binding,self.dense,self.layers,&self.checkpoint,self.draft,&self.draft_checkpoint).is_err(){*self.failed=true;}
}}}
/// The three prompt actions the batched path does not own (verifier windows, the final seed, session checkpoints).
/// Defaults refuse: those belong to the Original Verifier / serving owner, which hands its own implementation in.
pub(in crate::qwen_forward) trait OriginalPromptHooks {
    fn verify_window(&mut self,_first:usize,_count:usize)->Result<()>{Err(Error::Unsupported(Stage::Session))}
    fn final_seed(&mut self,_first:usize)->Result<()>{Err(Error::Unsupported(Stage::Session))}
    fn checkpoint(&mut self,_end:usize)->Result<()>{Err(Error::Unsupported(Stage::Session))}
}
/// Hooks that refuse everything except an all-batched plan.
pub(in crate::qwen_forward) struct NoPromptHooks;
impl OriginalPromptHooks for NoPromptHooks{}
/// The Original's prompt scheduler caller: `generate.cpp`'s request loop over `Prefill::run`. A
/// [`PromptPlan`](crate::backend::original_prompt::PromptPlan) is walked by `drive`; every `Batched` action is one
/// real `OriginalPromptExecutor::forward` + `publish` transaction on the shared arena/session/draft, so the chunk loop
/// of `Prefill::run` is the action sequence. This is an unselected source owner: nothing in `backend` constructs it.
pub(in crate::qwen_forward) struct OriginalPromptComposer<'a,'arena,'ctx>{
    pub executor:&'a mut OriginalPromptExecutor<'ctx>,
    pub binding:&'a ModelBinding,
    pub dense:&'a DenseWeightCache<'ctx>,
    pub session:&'a mut QwenSession<'ctx>,
    pub source:&'a std::rc::Rc<OriginalPromptInput>,
    pub kar:Option<&'a mut KarPleCache<'ctx>>,
    pub moe:&'a mut MoeWeightCache<'ctx>,
    pub arena:&'a mut OriginalPrefillArena<'arena,'ctx>,
    pub draft:&'a mut OriginalDraftSession<'ctx>,
    pub embedding:&'a OriginalPromptEmbedding<'ctx>,
    pub policy:&'a OriginalMtpScalarPolicy,
    /// `should_stop` of the Original; also forwarded into every chunk's draft-KV recording.
    pub cancel:&'a mut dyn FnMut()->bool,
    pub hooks:&'a mut dyn OriginalPromptHooks,
    /// The last chunk's publication (new origin and the known-next sample), for the caller's first decode window.
    pub last_published:Option<(TargetStepOrigin,Option<TokenId>)>,
}
impl crate::backend::original_prompt::PromptRunner for OriginalPromptComposer<'_,'_,'_>{
    type Error=Error;
    fn cancelled(&mut self)->bool{(self.cancel)()}
    fn batched(&mut self,action:&crate::backend::original_prompt::PromptAction)->Result<()>{
        // `resume`/`reread_to` are scheduler operands, never certificates: the chronological session must already be
        // exactly at the chunk's first position.
        if self.session.target_origin()?.next_position()!=action.first as u64{return Err(Error::IdentityMismatch);}
        let pending=self.executor.forward(self.binding,self.dense,&mut *self.session,self.source,action.count,
            self.kar.as_deref_mut(),&mut *self.moe,&mut *self.arena,&mut *self.draft,self.embedding,self.policy,&mut *self.cancel)?;
        self.last_published=Some(pending.publish()?);
        Ok(())
    }
    fn verify_window(&mut self,action:&crate::backend::original_prompt::PromptAction)->Result<()>{self.hooks.verify_window(action.first,action.count)}
    fn final_seed(&mut self,action:&crate::backend::original_prompt::PromptAction)->Result<()>{self.hooks.final_seed(action.first)}
    fn checkpoint(&mut self,end:usize)->Result<()>{self.hooks.checkpoint(end)}
}
/// Runs `plan` to its final seed through `composer`. `admitted_capacity` is the capacity the executor, arena and cache
/// were built for. Cancellation maps to the same refusal `forward` returns when its draft recording is cancelled.
pub(in crate::qwen_forward) fn run_original_prompt(plan:crate::backend::original_prompt::PromptPlan<'_>,
    admitted_capacity:usize,composer:&mut OriginalPromptComposer<'_,'_,'_>)->Result<crate::backend::original_prompt::DriveSummary>{
    use crate::backend::original_prompt::{drive,DriveError};
    drive(plan,admitted_capacity,composer).map_err(|e|match e{
        DriveError::Cancelled{..}=>Error::Unsupported(Stage::Session),
        DriveError::Contract(_)=>Error::InvalidDimension,
        DriveError::Runner(e)=>e,
    })
}
fn driver_error(error:leleka_cuda_driver::Error)->Error{if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {error:?}");}
    match error{
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_)=>Error::NonFinite,
        leleka_cuda_driver::Error::BudgetExceeded|leleka_cuda_driver::Error::HostAllocation=>Error::InputAllocation,
        leleka_cuda_driver::Error::ContextMismatch=>Error::IdentityMismatch,
        leleka_cuda_driver::Error::InvalidQwenShape|leleka_cuda_driver::Error::InvalidSize=>Error::InvalidDimension,
        leleka_cuda_driver::Error::UnsupportedQwenOperation=>Error::Unsupported(Stage::Session),
        _=>Error::CudaExecution,
    }
}
