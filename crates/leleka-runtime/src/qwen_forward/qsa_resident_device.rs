//! Genuine resident layer coordinator. Ordinary completed rows carry bounded
//! provenance, not a host image or an intermediate canonical index snapshot.
//! Root session adapter validates the actual Attention(layer) physical read and
//! stores all twelve actual seals before joint target/draft publication.
use super::*;
use super::super::super::{input::InputReady,session::QwenSession};
use leleka_cuda_driver::{OriginalQsaResidentIndex,OriginalQsaIndexCheckpoint,OriginalQsaIndexBatch};
use leleka_cuda_driver::{OriginalQsaResidentPromptDevice,OriginalQsaResidentSelection,OriginalQsaResidentAttention};
use leleka_cuda_driver::{OriginalQsaMappedJournal,OriginalQsaMappedPrefix,OriginalQsaMappedAppend,OriginalQsaResidentTransport};
struct Prior<'ctx>{
 binding:BindingIdentity,owner:QsaOwner,origin:TargetStepOrigin,layer:LayerId,provider:Rc<QsaWeights>,
 index:OriginalQsaIndexCheckpoint<'ctx>,
 kv:OriginalQsaMappedPrefix,
}

#[derive(Clone)]
pub(in crate::qwen_forward) struct ResidentQsaPrior<'ctx>(Rc<Prior<'ctx>>);
impl ResidentQsaPrior<'_>{
 pub(in crate::qwen_forward) fn next_position(&self)->u64{self.0.index.next_position() as u64}
 pub(in crate::qwen_forward) fn layer(&self)->LayerId{self.0.layer}
 pub(in crate::qwen_forward) fn same_prior(&self,other:&Self)->bool{Rc::ptr_eq(&self.0,&other.0)}
 pub(in crate::qwen_forward) fn validate_for_session(&self,binding:&ModelBinding,session:&QwenSession<'_>,layer:LayerId,end:u64)->Result<()>{
  self.validate_for_identity(&binding.identity(),session,layer,end)
 }
 /// Same check from the model identity alone (the session carries it), for callers without a `ModelBinding`.
 pub(in crate::qwen_forward) fn validate_for_identity(&self,identity:&BindingIdentity,session:&QwenSession<'_>,layer:LayerId,end:u64)->Result<()>{
  self.0.origin.validate_projection_branch(session)?;session.validate_resident_qsa_owner(&self.0.owner)?;
  let context=session.mtp_context()?;
  if !self.0.binding.matches(identity)||!self.0.provider.matches(identity,layer.get())||layer!=self.layer()||end!=self.next_position()||self.0.index.next_position()!=self.0.kv.next_position(){return Err(Error::IdentityMismatch)}
  self.0.index.validate_retained(context).map_err(device_error)?;self.0.kv.validate_retained().map_err(device_error)?;
  if context.is_poisoned(){return Err(Error::CudaExecution)}Ok(())
 }

}
impl<'ctx> ResidentQsaPrior<'ctx>{
 /// The same layer's lineage after the native verifier committed more rows. The verifier owns the physical
 /// index image and mapped K/V for the whole decode phase; after each commit event the runtime records where
 /// both now end (an index checkpoint and a mapped prefix of the verifier's own journal) as the session's
 /// resident witness. Binding, owner and weight provider are inherited, never re-derived.
 /// The EMPTY lineage (index image and mapped K/V both at position 0) re-stamped onto another branch
 /// generation of the same session. The empty state is content-independent by construction (no cell is
 /// reachable), so a position-0 prior taken at load remains the exact reset target after any number of
 /// restores; any later position is refused.
 pub(in crate::qwen_forward) fn rebased_empty(&self,origin:TargetStepOrigin)->Result<Self>{
  if self.0.index.next_position()!=0||self.0.kv.next_position()!=0||origin.next_position()!=0||self.0.origin.next_position()!=0
   ||!self.0.origin.same_session(&origin){return Err(Error::IdentityMismatch)}
  Ok(Self(Rc::new(Prior{binding:self.0.binding.clone(),owner:self.0.owner.clone(),origin,layer:self.0.layer,provider:self.0.provider.clone(),index:self.0.index.clone(),kv:self.0.kv.clone()})))
 }
 /// The same lineage (index checkpoint and mapped prefix unchanged) stamped with the session's CURRENT branch
 /// generation, for a conversation checkpoint resumed after a restore bumped the generation. Only the logical
 /// fence moves: whether the physical index image and mapped K/V still hold this prefix is decided by their own
 /// epoch/coverage when the layer is restored to it (`ResidentQsaLayer::restore`), and the conversation policy
 /// keeps only checkpoints whose tokens are a prefix of what the session holds.
 pub(in crate::qwen_forward) fn restamped(&self,origin:TargetStepOrigin)->Result<Self>{
  if origin.next_position()!=self.next_position()||!self.0.origin.same_session(&origin){return Err(Error::IdentityMismatch)}
  Ok(Self(Rc::new(Prior{binding:self.0.binding.clone(),owner:self.0.owner.clone(),origin,layer:self.0.layer,provider:self.0.provider.clone(),index:self.0.index.clone(),kv:self.0.kv.clone()})))
 }
 pub(in crate::qwen_forward) fn advanced(&self,origin:TargetStepOrigin,index:OriginalQsaIndexCheckpoint<'ctx>,kv:OriginalQsaMappedPrefix)->Result<Self>{
  if index.next_position()!=kv.next_position()||(index.next_position() as u64)<self.next_position(){return Err(Error::IdentityMismatch)}
  Ok(Self(Rc::new(Prior{binding:self.0.binding.clone(),owner:self.0.owner.clone(),origin,layer:self.0.layer,provider:self.0.provider.clone(),index,kv})))
 }
}
/// One layer's share of a parked block: the host K/V pages and the pooled index rows of `tokens` cells from
/// `first_token` (prefix cache; plain bytes, no lineage).
pub(in crate::qwen_forward) struct ParkedLayerSpan{pub(in crate::qwen_forward) first_token:usize,pub(in crate::qwen_forward) tokens:usize,pub(in crate::qwen_forward) kv:Vec<u8>,pub(in crate::qwen_forward) index:Vec<u8>}
impl ParkedLayerSpan{pub(in crate::qwen_forward) fn bytes(&self)->usize{self.kv.len()+self.index.len()}}
pub(in crate::qwen_forward) struct ResidentQsaLayer<'ctx>{context:&'ctx Context<'ctx>,index:OriginalQsaResidentIndex<'ctx>,kv:OriginalQsaMappedJournal<'ctx>,current:ResidentQsaPrior<'ctx>}
impl<'ctx> ResidentQsaLayer<'ctx>{
 #[allow(clippy::too_many_arguments)]
 pub(in crate::qwen_forward) fn new(binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,empty:&QsaPrior,index:OriginalQsaResidentIndex<'ctx>,kv:OriginalQsaMappedJournal<'ctx>,ws:&mut NativeBatchWorkspace<'ctx>)->Result<Self>{
  empty.validate_extent()?;let origin=session.target_origin()?;
  let context=cache.retained_context(binding,session.mtp_context()?)?;cache.validate(binding)?;
  if !empty.0.binding.matches(&binding.identity())||empty.next_position()!=0||index.next_position()!=0||kv.next_position()!=0{return Err(Error::IdentityMismatch)}
  index.validate_context(context).map_err(device_error)?;kv.validate_context(context).map_err(device_error)?;let entry=cache.qsa(binding,empty.layer().get())?;
  let mut index=index;let saved=index.checkpoint(ws).map_err(device_error)?;let prefix=kv.empty_prefix().map_err(device_error)?;
  let current=ResidentQsaPrior(Rc::new(Prior{binding:binding.identity(),owner:empty.0.owner.clone(),origin,layer:empty.layer(),provider:entry.weights.clone(),index:saved,kv:prefix}));
  Ok(Self{context,index,kv,current})
 }
 pub(in crate::qwen_forward) fn current(&self)->ResidentQsaPrior<'ctx>{self.current.clone()}
 fn validate(&self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,prior:&ResidentQsaPrior<'ctx>)->Result<()>{
  cache.validate(binding)?;let context=cache.retained_context(binding,session.mtp_context()?)?;let entry=cache.qsa(binding,prior.layer().get())?;
  prior.0.origin.validate_projection_branch(session)?;
  if !self.current.same_prior(prior)||!prior.0.binding.matches(&binding.identity())||!std::ptr::eq(context,self.context)||!Rc::ptr_eq(&entry.weights,&prior.0.provider)||!prior.0.owner.matches(&self.current.0.owner)||prior.0.index.next_position()!=prior.0.kv.next_position(){return Err(Error::IdentityMismatch)}
  self.index.validate_context(context).map_err(device_error)?;self.index.validate_checkpoint(&prior.0.index).map_err(device_error)?;self.kv.validate_prefix(&prior.0.kv).map_err(device_error)?;Ok(())
 }
 #[allow(clippy::too_many_arguments)]
 /// Start the layer's KV prefix copy on a side stream before `prepare` runs (LELEKA_PREFILL_QSA_PREFETCH; a no-op with the switch off).
 pub(in crate::qwen_forward) fn begin_prefix(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,stage:&mut OriginalQsaResidentTransport<'ctx>,prior:&ResidentQsaPrior<'ctx>,read:&OriginalDeviceGrRead<'_,'_,'ctx>)->Result<()>{
  self.kv.begin_stage_prefix(ws,stage,&prior.0.kv,read).map_err(device_error)
 }
 pub(in crate::qwen_forward) fn prepare<'lease,'index,'weights,'arena,'loan>(&'index mut self,binding:&ModelBinding,cache:&'weights DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,inputs:&[&InputReady],prior:&ResidentQsaPrior<'ctx>,producer:&'lease mut OriginalQsaResidentPromptDevice<'ctx>,read:OriginalDeviceGrRead<'arena,'loan,'ctx>,ws:&mut NativeBatchWorkspace<'ctx>)->Result<ResidentQsaSelection<'lease,'index,'weights,'arena,'loan,'ctx>>{
  self.validate(binding,cache,session,prior)?;let origin=session.target_origin()?;let layer=prior.layer();
  if inputs.is_empty()||inputs.len()>8192||read.rows()!=inputs.len()||!read.context_matches(self.context){return Err(Error::IdentityMismatch)}
  let mut identities=Vec::new();identities.try_reserve_exact(inputs.len()).map_err(|_|Error::InputAllocation)?;
  for(local,input)in inputs.iter().enumerate(){if !input.binding_identity().matches(&binding.identity())||input.position().get()!=prior.next_position().checked_add(local as u64).ok_or(Error::Overflow)?{return Err(Error::IdentityMismatch)}identities.push(TokenLayer::new(input.token(),input.position(),layer));}
  let entry=cache.qsa(binding,layer.get())?;
  for(role,n,k)in[(QsaMatrixRole::K,512,2560),(QsaMatrixRole::V,512,2560),(QsaMatrixRole::Q,12288,2560),(QsaMatrixRole::IndexK,128,2560),(QsaMatrixRole::IndexQ,512,2560),(QsaMatrixRole::Out,2560,6144)]{if entry.weights.shape(role)!=(k,n){return Err(Error::InvalidDimension)}}
  let(k,kk)=cache.qsa_matrix(entry,ROLES[0])?;let(v,vk)=cache.qsa_matrix(entry,ROLES[1])?;let(q,qk)=cache.qsa_matrix(entry,ROLES[2])?;
  let(ik,ikk)=cache.qsa_matrix(entry,ROLES[3])?;let(iq,iqk)=cache.qsa_matrix(entry,ROLES[4])?;let(out,ok)=cache.qsa_matrix(entry,ROLES[5])?;
  if ikk!=QsaMatrixKind::Bf16||iqk!=QsaMatrixKind::Bf16{return Err(Error::Unsupported(Stage::QsaIndex))}
  let selected=producer.prepare(read,ws,&mut self.index,&prior.0.index,OriginalQsaPromptWeights{projections:[k,v,q,ik,iq,out],kinds:[native(kk)?,native(vk)?,native(qk)?,native(ok)?],norms:cache.qsa_norms(entry)?}).map_err(device_error)?;
  origin.validate(session)?;cache.validate(binding)?;
  Ok(ResidentQsaSelection{binding:binding.identity(),origin,context:self.context,layer,prior:prior.clone(),provider:entry.weights.clone(),identities,selected,kv:&mut self.kv})
 }
 /// Publish only an actual drained replay seal. Root must complete all twelve
 /// seals and all genuine joint guards before this actual canonical assignment.
 pub(in crate::qwen_forward) fn prepare_publication<'layer>(&'layer mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,seal:ResidentQsaSeal<'ctx>)->Result<ResidentQsaPublication<'layer,'ctx>>{
  cache.validate(binding)?;seal.next.validate_for_session(binding,session,seal.next.layer(),seal.end())?;
  let context=cache.retained_context(binding,session.mtp_context()?)?;let entry=cache.qsa(binding,seal.next.layer().get())?;
  if !self.current.same_prior(&seal.previous)||!std::ptr::eq(context,self.context)||!Rc::ptr_eq(&entry.weights,&seal.next.0.provider)||!seal.next.0.owner.matches(&self.current.0.owner){return Err(Error::IdentityMismatch)}
  self.index.validate_checkpoint(&seal.next.0.index).map_err(device_error)?;self.kv.validate_prefix(&seal.next.0.kv).map_err(device_error)?;
  if self.index.next_position()!=seal.next.0.index.next_position()||self.kv.next_position()!=seal.next.0.kv.next_position(){return Err(Error::IdentityMismatch)}
  Ok(ResidentQsaPublication{layer:self,seal})
 }
 pub(in crate::qwen_forward) fn publish(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,seal:ResidentQsaSeal<'ctx>)->Result<ResidentQsaPrior<'ctx>>{Ok(self.prepare_publication(binding,cache,session,seal)?.publish_validated())}

 /// Real session-checkpoint rollback, including branch invalidation. No prior
 /// capability can address overwritten future bytes after this completion.
 pub(in crate::qwen_forward) fn restore(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,prior:&ResidentQsaPrior<'ctx>,ws:&mut NativeBatchWorkspace<'ctx>)->Result<ResidentQsaPrior<'ctx>>{
  cache.validate(binding)?;let origin=session.target_origin()?;let context=cache.retained_context(binding,session.mtp_context()?)?;
  if !prior.0.origin.same_session(&origin)||!prior.0.binding.matches(&binding.identity())||!prior.0.owner.matches(&self.current.0.owner)||prior.layer()!=self.current.layer()||!std::ptr::eq(context,self.context){return Err(Error::IdentityMismatch)}
  // Attempt both real restorations; preserve the first failure.
  let index=self.index.restore(ws,&prior.0.index).map_err(device_error);let kv=self.kv.rollback(ws,&prior.0.kv).map_err(device_error);index?;kv?;
  self.current=ResidentQsaPrior(Rc::new(Prior{binding:prior.0.binding.clone(),owner:prior.0.owner.clone(),origin,layer:prior.layer(),provider:prior.0.provider.clone(),index:prior.0.index.clone(),kv:prior.0.kv.clone()}));Ok(self.current.clone())
 }
 /// Bytes of the cells `first..first + tokens` of this layer as a prefix-cache span (host K/V pages and pooled index
 /// rows). `first` and `tokens` are multiples of four and lie below the layer's end.
 pub(in crate::qwen_forward) fn export_span(&self,first:usize,tokens:usize)->Result<ParkedLayerSpan>{
  // `tokens` is a multiple of four for a grid block; a request-end checkpoint ends anywhere: whole pages cover its cells, and only the
  // complete 4-cell rows of the index image are copied (the checkpoint's tail carries the partial one)
  if first%4!=0||tokens==0||first+tokens>self.current.next_position() as usize{return Err(Error::InvalidPosition)}
  let(mut kv,mut index)=(Vec::new(),Vec::new());
  {let _p=crate::qwen_forward::original_serve_profile::span("prefix.export_kv");self.kv.export_pages(first/4,(first+tokens).div_ceil(4)-first/4,&mut kv).map_err(device_error)?;}
  let rows=(first+tokens)/4-first/4;
  if rows>0 {let _p=crate::qwen_forward::original_serve_profile::span("prefix.export_index");self.index.export_rows(first/4,rows,&mut index).map_err(device_error)?;}
  Ok(ParkedLayerSpan{first_token:first,tokens,kv,index})
 }
 /// The tail of the layer's index checkpoint at its current end (what `import` needs besides the spans).
 pub(in crate::qwen_forward) fn export_tail(&self)->Result<Vec<u8>>{
  self.index.export_tail(&self.current.0.index).map_err(device_error)
 }
 /// Install a parked prefix ending at `end`: write the spans, then re-mint the layer's index checkpoint and mapped
 /// prefix from this layer's own lineage. Both physical halves are attempted; the first failure is returned.
 #[allow(clippy::too_many_arguments)]
 pub(in crate::qwen_forward) fn import(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,
  tail:&[u8],spans:&[&ParkedLayerSpan],end:usize,ws:&mut NativeBatchWorkspace<'ctx>)->Result<ResidentQsaPrior<'ctx>>{
  cache.validate(binding)?;let origin=session.target_origin()?;let context=cache.retained_context(binding,session.mtp_context()?)?;
  if !std::ptr::eq(context,self.context)||!self.current.0.binding.matches(&binding.identity()){return Err(Error::IdentityMismatch)}
  let index_spans:Vec<(usize,&[u8])>=spans.iter().filter(|s|!s.index.is_empty()).map(|s|(s.first_token/4,&s.index[..])).collect();
  let kv_spans:Vec<(usize,&[u8])>=spans.iter().map(|s|(s.first_token/4,&s.kv[..])).collect();
  let index={let _p=crate::qwen_forward::original_serve_profile::span("prefix.layer_index");self.index.import(ws,&index_spans,tail,end).map_err(device_error)};
  let kv={let _p=crate::qwen_forward::original_serve_profile::span("prefix.layer_kv");self.kv.import_pages(ws,&kv_spans,end).map_err(device_error)};
  let(index,kv)=(index?,kv?);
  self.current=ResidentQsaPrior(Rc::new(Prior{binding:self.current.0.binding.clone(),owner:self.current.0.owner.clone(),origin,layer:self.current.layer(),provider:self.current.0.provider.clone(),index,kv}));
  Ok(self.current.clone())
 }
 /// One-way handoff into the native verifier.  It moves the same resident
 /// index and mapped K/V owners used by the prompt executor; it never clones
 /// a checkpoint or recreates state from a final image.  The returned prior
 /// remains the session lineage witness for the exact transferred prefix.
 pub(in crate::qwen_forward) fn check_handoff(&self)->Result<()>{
  self.index.validate_context(self.context).map_err(device_error)?;
  self.index.validate_checkpoint(&self.current.0.index).map_err(device_error)?;
  self.kv.validate_prefix(&self.current.0.kv).map_err(device_error)?;
  if self.index.next_position()!=self.current.0.index.next_position()||self.kv.next_position()!=self.current.0.kv.next_position()||self.index.next_position()!=self.kv.next_position(){return Err(Error::IdentityMismatch)}
  Ok(())
 }
 pub(in crate::qwen_forward) fn into_verifier_owners(self)->Result<(OriginalQsaResidentIndex<'ctx>,OriginalQsaMappedJournal<'ctx>,ResidentQsaPrior<'ctx>)>{
  self.check_handoff()?;
  Ok((self.index,self.kv,self.current))
 }
 /// The reverse of `into_verifier_owners`, after the verifier graphs have all been closed and the journal's
 /// owners recovered: the prompt executor takes the SAME physical index and mapped K/V back at the session's
 /// current lineage `current`. The physical owners are always rolled back to `current` (a no-op copy when the
 /// last window committed; the repair when a window was abandoned mid-flight), so a layer never re-enters
 /// the prompt path at a position the session does not hold.
 #[allow(clippy::too_many_arguments)]
 pub(in crate::qwen_forward) fn from_verifier_owners(binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,index:OriginalQsaResidentIndex<'ctx>,kv:OriginalQsaMappedJournal<'ctx>,current:ResidentQsaPrior<'ctx>,ws:&mut NativeBatchWorkspace<'ctx>)->Result<Self>{
  cache.validate(binding)?;let origin=session.target_origin()?;let context=cache.retained_context(binding,session.mtp_context()?)?;
  current.validate_for_session(binding,session,current.layer(),origin.next_position())?;
  index.validate_context(context).map_err(device_error)?;kv.validate_context(context).map_err(device_error)?;
  let mut layer=Self{context,index,kv,current:current.clone()};
  layer.restore(binding,cache,session,&current,ws)?;
  Ok(layer)
 }
 pub(in crate::qwen_forward) fn close(self)->Result<()>{let index=self.index.close().map_err(device_error);let kv=self.kv.close().map_err(device_error);index?;kv}
}
pub(in crate::qwen_forward) struct ResidentQsaSelection<'lease,'index,'weights,'arena,'loan,'ctx>{binding:BindingIdentity,origin:TargetStepOrigin,context:&'ctx Context<'ctx>,layer:LayerId,prior:ResidentQsaPrior<'ctx>,provider:Rc<QsaWeights>,identities:Vec<TokenLayer>,selected:OriginalQsaResidentSelection<'lease,'index,'weights,'arena,'loan,'ctx>,kv:&'index mut OriginalQsaMappedJournal<'ctx>}
pub(in crate::qwen_forward) struct ResidentQsaCompleted<'index,'weights,'ctx>{binding:BindingIdentity,origin:TargetStepOrigin,context:&'ctx Context<'ctx>,layer:LayerId,prior:ResidentQsaPrior<'ctx>,provider:Rc<QsaWeights>,identities:Vec<TokenLayer>,index:OriginalQsaIndexBatch<'index,'weights,'ctx>,kv:&'index mut OriginalQsaMappedJournal<'ctx>,appended:OriginalQsaMappedAppend}
/// Affine permit retains the actual mutable layer and validated consuming seal.
/// Gathering all twelve permits precedes every infallible assignment.
pub(in crate::qwen_forward) struct ResidentQsaPublication<'layer,'ctx>{layer:&'layer mut ResidentQsaLayer<'ctx>,seal:ResidentQsaSeal<'ctx>}
impl<'ctx> ResidentQsaPublication<'_,'ctx>{pub(in crate::qwen_forward) fn publish_validated(self)->ResidentQsaPrior<'ctx>{self.layer.current=self.seal.next;self.layer.current.clone()}}
pub(in crate::qwen_forward) struct ResidentQsaSeal<'ctx>{context:&'ctx Context<'ctx>,previous:ResidentQsaPrior<'ctx>,next:ResidentQsaPrior<'ctx>,accepted:usize}
impl<'ctx> ResidentQsaSeal<'ctx>{
 pub(in crate::qwen_forward) fn next_prior(&self)->ResidentQsaPrior<'ctx>{self.next.clone()}
 pub(in crate::qwen_forward) fn previous_matches(&self,prior:&ResidentQsaPrior<'ctx>)->bool{self.previous.same_prior(prior)}

 pub(in crate::qwen_forward) fn validate_for(&self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,layer:LayerId,first:u64,accepted:usize)->Result<()>{
  self.next.0.origin.validate_projection_branch(session)?;cache.validate(binding)?;let context=cache.retained_context(binding,session.mtp_context()?)?;let entry=cache.qsa(binding,layer.get())?;
  if !self.next.0.binding.matches(&binding.identity())||!std::ptr::eq(context,self.context)||!Rc::ptr_eq(&entry.weights,&self.next.0.provider)||layer!=self.next.layer()||first!=self.previous.next_position()||accepted!=self.accepted||first.checked_add(accepted as u64)!=Some(self.end())||self.next.0.index.next_position()!=self.next.0.kv.next_position(){return Err(Error::IdentityMismatch)}Ok(())
 }
pub(in crate::qwen_forward) fn end(&self)->u64{self.next.next_position()}pub(in crate::qwen_forward) fn accepted(&self)->usize{self.accepted}pub(in crate::qwen_forward) fn layer(&self)->LayerId{self.next.layer()}}
impl<'lease,'index,'weights,'arena,'loan,'ctx> ResidentQsaSelection<'lease,'index,'weights,'arena,'loan,'ctx>{
 pub(in crate::qwen_forward) fn abort(self,ws:&mut NativeBatchWorkspace<'ctx>)->Result<()>{self.selected.abort(ws,self.kv,&self.prior.0.kv).map_err(device_error)}
 pub(in crate::qwen_forward) fn complete(self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,ws:&mut NativeBatchWorkspace<'ctx>,stage:&mut OriginalQsaResidentTransport<'ctx>,attention:&mut OriginalQsaResidentAttention<'ctx>)->Result<(OriginalDeviceBlock<'arena,'loan,'ctx>,ResidentQsaCompleted<'index,'weights,'ctx>)>{
  self.origin.validate(session)?;cache.validate(binding)?;let context=cache.retained_context(binding,session.mtp_context()?)?;let entry=cache.qsa(binding,self.layer.get())?;
  if !self.binding.matches(&binding.identity())||!std::ptr::eq(context,self.context)||!Rc::ptr_eq(&entry.weights,&self.provider){return Err(Error::IdentityMismatch)}
  let(out,kind)=cache.qsa_matrix(entry,QsaMatrixRole::Out)?;
  let(block,index,appended)=self.selected.complete(ws,self.kv,stage,&self.prior.0.kv,attention,out,native(kind)?).map_err(device_error)?;
  self.origin.validate(session)?;cache.validate(binding)?;cache.retained_context(binding,context)?;
  Ok((block,ResidentQsaCompleted{binding:self.binding,origin:self.origin,context:self.context,layer:self.layer,prior:self.prior,provider:self.provider,identities:self.identities,index,kv:self.kv,appended}))
 }
}
/// A provisional bounded row borrows the actual completed whole-layer owner;
/// no caller position or final index image can create an earlier state.
pub(in crate::qwen_forward) struct ResidentQsaRow<'row,'ctx>{_prior:&'row ResidentQsaPrior<'ctx>,identity:TokenLayer,kv:OriginalQsaMappedPrefix}
impl ResidentQsaRow<'_, '_>{pub(in crate::qwen_forward) fn identity(&self)->TokenLayer{self.identity}pub(in crate::qwen_forward) fn end(&self)->usize{self.kv.next_position()}}
impl<'index,'weights,'ctx> ResidentQsaCompleted<'index,'weights,'ctx>{
 pub(in crate::qwen_forward) fn first(&self)->u64{self.prior.next_position()}pub(in crate::qwen_forward) fn rows(&self)->usize{self.identities.len()}pub(in crate::qwen_forward) fn layer(&self)->LayerId{self.layer}
 pub(in crate::qwen_forward) fn validate_rows(&self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,inputs:&[&InputReady])->Result<()>{
  self.origin.validate_projection_branch(session)?;cache.validate(binding)?;let context=cache.retained_context(binding,session.mtp_context()?)?;let entry=cache.qsa(binding,self.layer.get())?;
  if !self.binding.matches(&binding.identity())||!std::ptr::eq(context,self.context)||!Rc::ptr_eq(&entry.weights,&self.provider)||inputs.len()!=self.identities.len()||self.index.rows()!=inputs.len()||self.index.first_position()as u64!=self.first()||self.appended.rows()!=inputs.len(){return Err(Error::IdentityMismatch)}
  for(input,id)in inputs.iter().zip(&self.identities){if !input.binding_identity().matches(&binding.identity()){return Err(Error::IdentityMismatch)}id.validate(input.token(),input.position(),self.layer)?;}
  self.kv.validate_prefix(self.appended.final_prefix()).map_err(device_error)
 }
 pub(in crate::qwen_forward) fn row_for_txn(&self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,txn:&QwenStepTxn<'_, '_>)->Result<ResidentQsaRow<'_,'ctx>>{
  txn.validate_binding(&binding.identity())?;txn.validate_projection_branch(&self.origin)?;let context=cache.retained_context(binding,txn.cuda_context()?)?;let entry=cache.qsa(binding,self.layer.get())?;
  if !self.binding.matches(&binding.identity())||!std::ptr::eq(context,self.context)||!Rc::ptr_eq(&entry.weights,&self.provider){return Err(Error::IdentityMismatch)}
  let local=usize::try_from(txn.position().get().checked_sub(self.first()).ok_or(Error::InvalidPosition)?).map_err(|_|Error::InvalidPosition)?;let id=*self.identities.get(local).ok_or(Error::InvalidPosition)?;id.validate(txn.token(),txn.position(),self.layer)?;txn.validate_input(id.token(),id.position())?;
  let kv=self.appended.prefix_after(local).map_err(device_error)?;self.kv.validate_prefix(&kv).map_err(device_error)?;Ok(ResidentQsaRow{_prior:&self.prior,identity:id,kv})
 }
 #[allow(clippy::too_many_arguments)]
 pub(in crate::qwen_forward) fn seal_prefix(mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,session:&QwenSession<'ctx>,inputs:&[&InputReady],producer:&mut OriginalQsaResidentPromptDevice<'ctx>,ws:&mut NativeBatchWorkspace<'ctx>,accepted:usize)->Result<ResidentQsaSeal<'ctx>>{
  self.validate_rows(binding,cache,session,inputs)?;if accepted>self.rows(){return Err(Error::InvalidPosition)}
  let index=producer.commit_prefix(ws,&mut self.index,accepted).map_err(device_error);
  let kv=self.kv.accept_prefix(ws,&self.appended,accepted).map_err(device_error);let index=index?;let kv=kv?;
  cache.validate(binding)?;cache.retained_context(binding,self.context)?;self.origin.validate_projection_branch(session)?;
  let next=ResidentQsaPrior(Rc::new(Prior{binding:self.binding,owner:self.prior.0.owner.clone(),origin:self.origin,layer:self.layer,provider:self.provider,index,kv}));
  Ok(ResidentQsaSeal{context:self.context,previous:self.prior,next,accepted})
 }
 pub(in crate::qwen_forward) fn abort(mut self,producer:&mut OriginalQsaResidentPromptDevice<'ctx>,ws:&mut NativeBatchWorkspace<'ctx>)->Result<()>{
  let index=producer.commit_prefix(ws,&mut self.index,0).map_err(device_error);let kv=self.kv.rollback(ws,&self.prior.0.kv).map_err(device_error);index?;kv
 }
}

#[path="qsa_resident_scalar.rs"]
mod scalar;
pub(in crate::qwen_forward) use scalar::{ResidentQsaScalar,ResidentQsaScalarReady};
