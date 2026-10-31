//! Model-lifetime immutable MTP allocations. Cached CUDA graphs own real Rc
//! allocations, so a per-call matrix borrow can never outlive its weight bank.
use super::*;
use super::super::output_native::OriginalMtpNativeHead;
use crate::model_binding::qwen4exp_input::{pinned_dense_bytes,rt_dense_name,rt_dense_roles,rt_dense_shape};
#[derive(Clone)]
struct RetainedDense<'ctx>{role:MtpRole,kind:MtpKind,rows:usize,columns:usize,buffer:Rc<DeviceBuffer<'ctx>>}
/// Where the immutable roles came from. `Pinned` is the digest-frozen pack
/// owned by the binding; `RtDirectory` is the Original-literal `--mtp DIR`
/// load (`Context::original_mtp_rt_bank`), whose bytes are already resident and
/// whose kinds/shapes were matched to the role contract at construction.
#[derive(Clone,Copy,PartialEq,Eq)]
enum WeightSource{Pinned,RtDirectory}
/// Clones share the same device allocations (`Rc`); no buffer is duplicated.
#[derive(Clone)]
pub(in crate::qwen_forward) struct RetainedOriginalMtpWeights<'ctx>{
    binding:BindingIdentity,context:&'ctx Context<'ctx>,dense:Vec<RetainedDense<'ctx>>,
    experts:Rc<DeviceBuffer<'ctx>>,source:WeightSource,
    /// `dense.bin` length and the device bytes this owner's load itself placed
    /// (0 for the pinned pack, whose bytes the MoE cache already charged).
    dense_file_bytes:u64,loaded_bytes:u64,
    /// Indexed RT tensors no role consumes (the optional indexer tensors, or
    /// extras). Original keeps the whole `dense.bin` resident, so they stay
    /// owned here for the life of the bank rather than being released early.
    extras:Vec<Rc<DeviceBuffer<'ctx>>>,
}
/// What `MoeWeightCache::share_rt_mtp_dense` did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(in crate::qwen_forward) struct MtpDenseShare{
    /// Roles whose pinned-pack copy was proven byte-equal to the RT bank's and replaced by it.
    pub(in crate::qwen_forward) shared:usize,
    /// Roles left as they were (not in the RT bank, or a different shape or different bytes).
    pub(in crate::qwen_forward) kept:usize,
    /// Roles found different from the RT bank's copy although the shape matches (a subset of `kept`; 0 expected).
    pub(in crate::qwen_forward) differing:usize,
    /// Device bytes the replaced buffers gave back.
    pub(in crate::qwen_forward) released_bytes:usize,
}
/// Two copies of a dense role may be merged only when kind, shape, length and every byte agree.
fn dense_copies_equal(a:(MtpKind,usize,usize,&[u8]),b:(MtpKind,usize,usize,&[u8]))->bool{
    (a.0,a.1,a.2)==(b.0,b.1,b.2)&&a.3==b.3
}
impl<'ctx> MoeWeightCache<'ctx>{
    /// The RT-directory serve path holds the MTP layer's dense roles twice: the pinned pack's copy that this cache uploaded (read by the prompt path's draft-KV recording through
    /// `mtp_matrix`) and the RT bank's own. When a role's two device copies are proven byte-equal here (both read back and compared), this cache adopts the RT bank's allocation
    /// and releases its own, so the model holds one copy. Values read by any kernel do not change. Roles the RT bank lacks (the indexer roles) and roles that differ are left alone.
    pub(in crate::qwen_forward) fn share_rt_mtp_dense(&mut self,retained:&RetainedOriginalMtpWeights<'ctx>)->Result<MtpDenseShare>{
        if retained.source!=WeightSource::RtDirectory||!std::ptr::eq(retained.context,self.context){return Err(Error::IdentityMismatch);}
        let mut report=MtpDenseShare::default();
        for entry in self.dense.iter_mut(){
            let Some(rt)=retained.dense.iter().find(|r|r.role==entry.role)else{report.kept+=1;continue};
            if Rc::ptr_eq(&rt.buffer,&entry.buffer){continue;}
            if (rt.kind,rt.rows,rt.columns)!=(entry.kind,entry.rows,entry.columns)||rt.buffer.len()!=entry.buffer.len(){report.kept+=1;continue;}
            let mine=entry.buffer.copy_to_owned(entry.buffer.len()).map_err(driver_error)?;
            let theirs=rt.buffer.copy_to_owned(rt.buffer.len()).map_err(driver_error)?;
            if !dense_copies_equal((entry.kind,entry.rows,entry.columns,&mine),(rt.kind,rt.rows,rt.columns,&theirs)){report.kept+=1;report.differing+=1;continue;}
            let old=std::mem::replace(&mut entry.buffer,Rc::clone(&rt.buffer));
            if let Ok(buffer)=Rc::try_unwrap(old){
                report.released_bytes+=buffer.len();
                if buffer.release().is_err(){self.failed.set(true);return Err(Error::CudaExecution);}
            }
            report.shared+=1;
        }
        Ok(report)
    }
    pub(in crate::qwen_forward) fn retain_original_mtp_weights(&self,binding:&ModelBinding,
        context:&Context<'ctx>)->Result<RetainedOriginalMtpWeights<'ctx>>{
        self.validate(binding,context)?;
        let pack=binding.mtp_weights().map_err(binding_error)?;
        let roles=pack.dense_roles(binding).map_err(binding_error)?;
        if roles.len()!=self.dense.len(){return Err(Error::IdentityMismatch);}
        let mut dense=Vec::new();dense.try_reserve_exact(roles.len()).map_err(|_|Error::InputAllocation)?;
        for role in roles{
            let(kind,rows,columns,_)=self.mtp_matrix(binding,context,role)?;
            let entry=self.dense.iter().find(|entry|entry.role==role).ok_or(Error::IdentityMismatch)?;
            if self.dense.iter().filter(|entry|entry.role==role).count()!=1{return Err(Error::IdentityMismatch);}
            dense.push(RetainedDense{role,kind,rows,columns,buffer:Rc::clone(&entry.buffer)});
        }
        let experts=Rc::clone(self.bank.as_ref().ok_or(Error::IdentityMismatch)?);
        if experts.len()!=707_788_800{return Err(Error::InvalidDimension);}
        Ok(RetainedOriginalMtpWeights{binding:binding.identity(),context:self.context,dense,experts,source:WeightSource::Pinned,dense_file_bytes:pinned_dense_bytes(),loaded_bytes:0,extras:Vec::new()})
    }
}
impl<'ctx> RetainedOriginalMtpWeights<'ctx>{
    /// Original `MtpDrafter::load` weights, taken from the loaded RT bank.
    /// Every role of the contract must be present with exactly the retained
    /// kind and shape (the pinned path checks the same shapes through its
    /// descriptor table); unknown extra tensors stay in the bank, unused, as in
    /// Original. The bank's allocations are shared, never copied.
    pub(in crate::qwen_forward) fn from_rt_bank(binding:&ModelBinding,context:&'ctx Context<'ctx>,
        bank:&leleka_cuda_driver::OriginalMtpRtBank<'ctx>)->Result<Self>{
        bank.validate_context(context).map_err(driver_error)?;
        let roles=rt_dense_roles();
        let mut dense=Vec::new();dense.try_reserve_exact(roles.len()).map_err(|_|Error::InputAllocation)?;
        for role in roles{
            let name=rt_dense_name(role).ok_or(Error::IdentityMismatch)?;
            let(kind,rows,columns)=rt_dense_shape(role).ok_or(Error::IdentityMismatch)?;
            let tensor=bank.tensor(name,rt_kind(kind)?).ok_or(Error::InvalidDimension)?;
            if (tensor.rows(),tensor.columns())!=(rows,columns){return Err(Error::InvalidDimension);}
            dense.push(RetainedDense{role,kind,rows,columns,buffer:tensor.buffer()});
        }
        let experts=bank.experts();
        if bank.expert_count()!=512||experts.len()!=707_788_800{return Err(Error::InvalidDimension);}
        let mut extras=Vec::new();extras.try_reserve_exact(bank.tensors().len()).map_err(|_|Error::InputAllocation)?;
        for tensor in bank.tensors(){
            let buffer=tensor.buffer();
            if !dense.iter().any(|entry|Rc::ptr_eq(&entry.buffer,&buffer)){extras.push(buffer);}
        }
        Ok(Self{binding:binding.identity(),context,dense,experts,source:WeightSource::RtDirectory,dense_file_bytes:bank.dense_file_bytes(),loaded_bytes:bank.vram_bytes(),extras})
    }
    pub(in crate::qwen_forward) fn dense_file_bytes(&self)->u64{self.dense_file_bytes}
    pub(in crate::qwen_forward) fn loaded_bytes(&self)->u64{self.loaded_bytes}
    fn validate(&self,binding:&ModelBinding,context:&Context<'ctx>)->Result<()> {
        if self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if !self.binding.matches(&binding.identity())||!std::ptr::eq(context,self.context){return Err(Error::IdentityMismatch);}
        match self.source{
            WeightSource::Pinned=>binding.mtp_weights().map_err(binding_error)?.validate_sources(binding).map_err(binding_error),
            // The bank is device-resident and was matched at construction;
            // re-prove that every retained allocation still belongs to this context.
            WeightSource::RtDirectory=>{
                if self.experts.len()!=707_788_800||self.dense.iter().any(|entry|entry.buffer.len()==0)
                    ||self.extras.iter().any(|buffer|buffer.len()==0){return Err(Error::InvalidDimension);}
                Ok(())
            }
        }
    }
    pub(in crate::qwen_forward) fn matrix(&self,binding:&ModelBinding,context:&Context<'ctx>,role:MtpRole)
        ->Result<(MtpKind,usize,usize,Rc<DeviceBuffer<'ctx>>)>{
        self.validate(binding,context)?;
        let entry=self.dense.iter().find(|entry|entry.role==role).ok_or(Error::IdentityMismatch)?;
        let expected=match self.source{
            WeightSource::Pinned=>binding.mtp_weights().map_err(binding_error)?.dense_shape(binding,role).map_err(binding_error)?,
            WeightSource::RtDirectory=>rt_dense_shape(role).ok_or(Error::IdentityMismatch)?,
        };
        if expected!=(entry.kind,entry.rows,entry.columns){return Err(Error::IdentityMismatch);}
        Ok((entry.kind,entry.rows,entry.columns,Rc::clone(&entry.buffer)))
    }
    pub(in crate::qwen_forward) fn expert_bank(&self,binding:&ModelBinding,context:&Context<'ctx>)
        ->Result<Rc<DeviceBuffer<'ctx>>>{self.validate(binding,context)?;Ok(Rc::clone(&self.experts))}
    /// The scalar prefill graphs retain these exact model allocations, including
    /// the genuine whole embedding table. Shape metadata cannot replace an Rc
    /// owner or permit a different allocation to be substituted during capture.
    pub(in crate::qwen_forward) fn scalar_prefill_weights(&self,binding:&ModelBinding,
        context:&Context<'ctx>,
        embedding:&super::super::executor::original_prompt::embedding::OriginalPromptEmbedding<'ctx>)
        ->Result<Rc<leleka_cuda_driver::OriginalMtpRetainedScalarWeights<'ctx>>>{
        self.validate(binding,context)?;
        let acquire=|role,expected|->Result<Rc<DeviceBuffer<'ctx>>>{
            let(kind,rows,columns,owner)=self.matrix(binding,context,role)?;
            if (kind,rows,columns)!=expected{return Err(Error::InvalidDimension);}
            Ok(owner)
        };
        let roles=[
            acquire(MtpRole::EmbeddingNorm,(MtpKind::F32,1,2560))?,
            acquire(MtpRole::FcEmbedding,(MtpKind::Q8_0,2560,2560))?,
            acquire(MtpRole::HiddenNorm,(MtpKind::F32,1,10240))?,
            acquire(MtpRole::FcHidden,(MtpKind::Q8_0,2560,2560))?,
            acquire(MtpRole::AttentionNorm,(MtpKind::F32,1,10240))?,
            acquire(MtpRole::AttentionDown,(MtpKind::Bf16,320,10240))?,
            acquire(MtpRole::AttentionUp,(MtpKind::Bf16,10240,320))?,
            acquire(MtpRole::KeyProjection,(MtpKind::Q8_0,512,2560))?,
            acquire(MtpRole::ValueProjection,(MtpKind::Q8_0,512,2560))?,
            acquire(MtpRole::KeyNorm,(MtpKind::F32,1,256))?,
            acquire(MtpRole::AttentionInject,(MtpKind::Bf16,4,10240))?,
        ];
        let(table,_,_,_)=embedding.retain(binding,context)?;
        let descriptor=embedding.borrow(binding,context)?;
        let bank=leleka_cuda_driver::OriginalMtpRetainedScalarWeights::retain(self.context,roles,table,&descriptor)
            .map_err(driver_error)?;
        self.validate(binding,context)?;
        Ok(Rc::new(bank))
    }
    /// Exact full MTP forward role order. The caller lends the model-affine
    /// native-head allocation from `OriginalNativeOutput::mtp_head`; this
    /// cache never fabricates a replacement head buffer or dispatch profile.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn full_forward_weights(
        &self,binding:&ModelBinding,context:&'ctx Context<'ctx>,
        prefix:Rc<leleka_cuda_driver::OriginalMtpRetainedPrefix<'ctx>>,
        head:&OriginalMtpNativeHead<'ctx>,id_vocab:usize,
        draft_head:Option<&leleka_cuda_driver::OriginalMtpDraftHead<'ctx>>,
    )->Result<Rc<leleka_cuda_driver::OriginalMtpRetainedFullWeights<'ctx>>>{
        self.validate(binding,context)?;
        if head.columns()!=2560||id_vocab!=head.vocabulary(){return Err(Error::InvalidDimension);}
        let acquire=|role,expected|->Result<Rc<DeviceBuffer<'ctx>>>{
            let(kind,rows,columns,owner)=self.matrix(binding,context,role)?;
            if (kind,rows,columns)!=expected{return Err(Error::InvalidDimension);}
            Ok(owner)
        };
        let roles=FULL_FORWARD_ROLES.map(|(role,expected)|acquire(role,expected));
        let mut acquired=Vec::new();acquired.try_reserve_exact(roles.len()).map_err(|_|Error::InputAllocation)?;
        for role in roles{acquired.push(role?);}
        let roles:[Rc<DeviceBuffer<'ctx>>;15]=acquired.try_into().map_err(|_|Error::InvalidDimension)?;
        let experts=self.expert_bank(binding,context)?;
        // Literal bind: with a draft_vocab subset the draft head is the gathered
        // rows (`dhead_`, `n_dvocab_` of them), else the native head itself.
        let(head_weights,head_rows,subset)=match draft_head{
            Some(draft)=>(draft.rows(),draft.count(),Some(draft.subset_pair())),
            None=>(head.weights(),head.vocabulary(),None),
        };
        let weights=leleka_cuda_driver::OriginalMtpRetainedFullWeights::retain(
            context,prefix,roles,experts,head_weights,head.kind(),head_rows,id_vocab,subset,head.dispatch(),
        ).map_err(driver_error)?;
        self.validate(binding,context)?;
        Ok(Rc::new(weights))
    }
    pub(in crate::qwen_forward) fn metadata_bytes(&self)->Result<usize>{
        self.dense.capacity().checked_mul(std::mem::size_of::<RetainedDense<'ctx>>())
            .and_then(|n|n.checked_add(std::mem::size_of::<Self>())).ok_or(Error::Overflow)
    }
}

/// Role order of `OriginalMtpRetainedFullWeights::retain` (driver `FULL_EXTENTS`;
/// consumed by `plan`/`mlp_gr`/`final_gr`), i.e. mtp.cpp `record_forward(full)`:
/// 0 q_proj, 1 q_norm, 2 o_proj, 3..6 the MLP hyper-connection (hc_norm, down,
/// up, block_inject), 7 router, 8 shared gate, 9 shared up, 10 shared down,
/// 11 shared-expert gate scalar, 12..14 the final mixer (hc_norm, down, up).
/// The attention hyper-connection is the prefix's. Several of these have equal
/// byte extents (gate/up/down, the two hyper-connections), so the driver's
/// extent and alias checks cannot catch a permutation: the order is pinned here.
const FULL_FORWARD_ROLES:[(MtpRole,(MtpKind,usize,usize));15]=[
    (MtpRole::QueryProjection,(MtpKind::Q8_0,12288,2560)),
    (MtpRole::QueryNorm,(MtpKind::F32,1,256)),
    (MtpRole::AttentionOutput,(MtpKind::Q8_0,2560,6144)),
    (MtpRole::FfnNorm,(MtpKind::F32,1,10240)),
    (MtpRole::FfnDown,(MtpKind::Bf16,320,10240)),
    (MtpRole::FfnUp,(MtpKind::Bf16,10240,320)),
    (MtpRole::FfnInject,(MtpKind::Bf16,4,10240)),
    (MtpRole::Router,(MtpKind::Bf16,512,2560)),
    (MtpRole::SharedGate,(MtpKind::Q8_0,640,2560)),
    (MtpRole::SharedUp,(MtpKind::Q8_0,640,2560)),
    (MtpRole::SharedDown,(MtpKind::Q8_0,2560,640)),
    (MtpRole::SharedScalar,(MtpKind::Bf16,1,2560)),
    (MtpRole::FinalNorm,(MtpKind::F32,1,10240)),
    (MtpRole::FinalDown,(MtpKind::Bf16,320,10240)),
    (MtpRole::FinalUp,(MtpKind::Bf16,10240,320)),
];

fn rt_kind(kind:MtpKind)->Result<leleka_cuda_driver::OriginalMtpTensorKind>{
    use leleka_cuda_driver::OriginalMtpTensorKind as K;
    match kind{MtpKind::Q8_0=>Ok(K::Q8_0),MtpKind::Bf16=>Ok(K::Bf16),MtpKind::F32=>Ok(K::F32),MtpKind::Q2_0=>Err(Error::InvalidDimension)}
}

#[cfg(test)]
mod rt_contract_tests{
    use super::*;
    use leleka_cuda_driver::OriginalMtpTensorKind as K;

    #[test]
    fn bank_kinds_map_one_to_one_and_q2_is_never_a_dense_kind(){
        assert!(matches!(rt_kind(MtpKind::Q8_0),Ok(K::Q8_0)));
        assert!(matches!(rt_kind(MtpKind::Bf16),Ok(K::Bf16)));
        assert!(matches!(rt_kind(MtpKind::F32),Ok(K::F32)));
        assert_eq!(rt_kind(MtpKind::Q2_0).err(),Some(Error::InvalidDimension));
    }

    /// mtp.cpp record_forward(full) tensor names, in the driver's role order.
    #[test]
    fn full_forward_role_order_matches_mtp_cpp_tensor_names(){
        let names:Vec<&str>=FULL_FORWARD_ROLES.iter().map(|(role,_)|rt_dense_name(*role).unwrap()).collect();
        assert_eq!(names,[
            "self_attn.q_proj.weight","self_attn.q_norm.weight","self_attn.o_proj.weight",
            "mlp_hyper_connection.hc_norm.weight","mlp_hyper_connection.input_mix_weight_down.weight",
            "mlp_hyper_connection.input_mix_weight_up.weight","mlp_hyper_connection.block_inject_weight.weight",
            "mlp.gate.weight",
            "mlp.shared_expert.gate_proj.weight","mlp.shared_expert.up_proj.weight","mlp.shared_expert.down_proj.weight",
            "mlp.shared_expert_gate.weight",
            "hyper_connection_mixer.hc_norm.weight","hyper_connection_mixer.input_mix_weight_down.weight",
            "hyper_connection_mixer.input_mix_weight_up.weight",
        ]);
        for (role,expected) in FULL_FORWARD_ROLES{
            assert_eq!(rt_dense_shape(role),Some(expected));
        }
    }

    #[test]
    fn every_contract_role_has_a_unique_rt_name_kind_and_shape(){
        let roles=rt_dense_roles();
        assert_eq!(roles.len(),26);
        let mut names=Vec::new();
        for role in roles{
            let name=rt_dense_name(role).unwrap();
            let(kind,rows,columns)=rt_dense_shape(role).unwrap();
            assert!(rt_kind(kind).is_ok()&&rows>0&&columns>0,"{name}");
            names.push(name);
        }
        names.sort_unstable();names.dedup();
        assert_eq!(names.len(),26);
        assert_eq!(pinned_dense_bytes(),116_099_072);
    }
}

#[cfg(test)]
mod share_tests {
    use super::*;
    #[test]
    fn dense_copies_merge_only_when_kind_shape_and_every_byte_agree() {
        let a=[1u8,2,3,4];
        assert!(dense_copies_equal((MtpKind::Q8_0,2,2,&a),(MtpKind::Q8_0,2,2,&[1,2,3,4])));
        assert!(!dense_copies_equal((MtpKind::Q8_0,2,2,&a),(MtpKind::Q8_0,2,2,&[1,2,3,5])), "one byte");
        assert!(!dense_copies_equal((MtpKind::Q8_0,2,2,&a),(MtpKind::Bf16,2,2,&a)), "kind");
        assert!(!dense_copies_equal((MtpKind::Q8_0,2,2,&a),(MtpKind::Q8_0,1,4,&a)), "shape");
        assert!(!dense_copies_equal((MtpKind::Q8_0,2,2,&a),(MtpKind::Q8_0,2,2,&a[..3])), "length");
    }
}
