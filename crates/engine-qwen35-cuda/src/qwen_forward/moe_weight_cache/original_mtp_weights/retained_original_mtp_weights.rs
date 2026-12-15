//! The model-lifetime MTP weights taken from the loaded RT bank: dense roles, extras and the expert bank, shared
//! by reference and checked against the role contract. Serves the scalar prefill graph weights and the full MTP
//! forward role order, choosing between the native head and the gathered draft-vocabulary head.

use super::{
    Context, DeviceBuffer, Error, FULL_FORWARD_ROLES, ModelBinding, MtpHeadSources, MtpKind, MtpRole,
    OriginalMtpNativeHead, Rc, Result, RetainedDense, RetainedOriginalMtpWeights, WeightSource, binding_error,
    driver_error, rt_dense_name, rt_dense_roles, rt_dense_shape,
};

use leleka_cuda_driver::DraftShape;
use leleka_cuda_driver::FullForwardHead;
use leleka_cuda_driver::OriginalMtpRetainedFullWeights as FullWeights;

/// Head rows, their count and the optional draft-vocabulary subset pair, as the full forward binds them.
type HeadBinding<'ctx> = (Rc<DeviceBuffer<'ctx>>, usize, Option<(Rc<DeviceBuffer<'ctx>>, Rc<DeviceBuffer<'ctx>>)>);

/// Roles the scalar prefill graphs retain, in the order the driver binds them.
const SCALAR_PREFILL_ROLES: [MtpRole; 11] = [
    MtpRole::EmbeddingNorm,
    MtpRole::FcEmbedding,
    MtpRole::HiddenNorm,
    MtpRole::FcHidden,
    MtpRole::AttentionNorm,
    MtpRole::AttentionDown,
    MtpRole::AttentionUp,
    MtpRole::KeyProjection,
    MtpRole::ValueProjection,
    MtpRole::KeyNorm,
    MtpRole::AttentionInject,
];

impl<'ctx> RetainedOriginalMtpWeights<'ctx> {
    /// Original `MtpDrafter::load` weights, taken from the loaded RT bank.
    /// Every role of the contract must be present with exactly the retained
    /// kind and shape (the pinned path checks the same shapes through its
    /// descriptor table); unknown extra tensors stay in the bank, unused, as in
    /// Original. The bank's allocations are shared, never copied.
    pub(in crate::qwen_forward) fn from_rt_bank(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bank: &leleka_cuda_driver::OriginalMtpRtBank<'ctx>,
    ) -> Result<Self> {
        bank.validate_context(context).map_err(driver_error)?;
        let shape = binding.serving().draft_shape();
        let dense = Self::rt_dense(bank, shape)?;
        let experts = bank.experts();
        if bank.expert_count() != shape.experts || experts.len() != shape.expert_bank_bytes() {
            return Err(Error::InvalidDimension);
        }
        let extras = Self::rt_extras(bank, &dense)?;
        Ok(Self {
            binding: binding.identity(),
            context,
            dense,
            experts,
            source: WeightSource::RtDirectory,
            dense_file_bytes: bank.dense_file_bytes(),
            loaded_bytes: bank.vram_bytes(),
            extras,
        })
    }
    fn rt_dense(
        bank: &leleka_cuda_driver::OriginalMtpRtBank<'ctx>,
        shape: DraftShape,
    ) -> Result<Vec<RetainedDense<'ctx>>> {
        let roles = rt_dense_roles();
        let mut dense = Vec::new();
        dense.try_reserve_exact(roles.len()).map_err(|_| Error::InputAllocation)?;
        for role in roles {
            let name = rt_dense_name(role).ok_or(Error::IdentityMismatch)?;
            let (kind, rows, columns) = rt_dense_shape(shape, role).ok_or(Error::IdentityMismatch)?;
            let tensor = bank.tensor(name, rt_kind(kind)?).ok_or(Error::InvalidDimension)?;
            if (tensor.rows(), tensor.columns()) != (rows, columns) {
                return Err(Error::InvalidDimension);
            }
            dense.push(RetainedDense { role, kind, rows, columns, buffer: tensor.buffer() });
        }
        Ok(dense)
    }
    fn rt_extras(
        bank: &leleka_cuda_driver::OriginalMtpRtBank<'ctx>,
        dense: &[RetainedDense<'ctx>],
    ) -> Result<Vec<Rc<DeviceBuffer<'ctx>>>> {
        let mut extras = Vec::new();
        extras.try_reserve_exact(bank.tensors().len()).map_err(|_| Error::InputAllocation)?;
        for tensor in bank.tensors() {
            let buffer = tensor.buffer();
            if !dense.iter().any(|entry| Rc::ptr_eq(&entry.buffer, &buffer)) {
                extras.push(buffer);
            }
        }
        Ok(extras)
    }
    pub(in crate::qwen_forward) fn dense_file_bytes(&self) -> u64 {
        self.dense_file_bytes
    }
    pub(in crate::qwen_forward) fn loaded_bytes(&self) -> u64 {
        self.loaded_bytes
    }
    pub(super) fn validate(&self, binding: &ModelBinding, context: &Context<'ctx>) -> Result<()> {
        if self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(context, self.context) {
            return Err(Error::IdentityMismatch);
        }
        match self.source {
            WeightSource::Pinned => {
                binding.mtp_weights().map_err(binding_error)?.validate_sources(binding).map_err(binding_error)
            }
            // The bank is device-resident and was matched at construction;
            // re-prove that every retained allocation still belongs to this context.
            WeightSource::RtDirectory => {
                if self.experts.len() != binding.serving().draft_shape().expert_bank_bytes()
                    || self.dense.iter().any(|entry| entry.buffer.is_empty())
                    || self.extras.iter().any(|buffer| buffer.is_empty())
                {
                    return Err(Error::InvalidDimension);
                }
                Ok(())
            }
        }
    }
    pub(in crate::qwen_forward) fn matrix(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        role: MtpRole,
    ) -> Result<(MtpKind, usize, usize, Rc<DeviceBuffer<'ctx>>)> {
        self.validate(binding, context)?;
        let entry = self.dense.iter().find(|entry| entry.role == role).ok_or(Error::IdentityMismatch)?;
        let expected = match self.source {
            WeightSource::Pinned => {
                binding.mtp_weights().map_err(binding_error)?.dense_shape(binding, role).map_err(binding_error)?
            }
            WeightSource::RtDirectory => {
                rt_dense_shape(binding.serving().draft_shape(), role).ok_or(Error::IdentityMismatch)?
            }
        };
        if expected != (entry.kind, entry.rows, entry.columns) {
            return Err(Error::IdentityMismatch);
        }
        Ok((entry.kind, entry.rows, entry.columns, Rc::clone(&entry.buffer)))
    }
    pub(in crate::qwen_forward) fn expert_bank(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
    ) -> Result<Rc<DeviceBuffer<'ctx>>> {
        self.validate(binding, context)?;
        Ok(Rc::clone(&self.experts))
    }
    fn acquire_matrix(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        role: MtpRole,
        expected: (MtpKind, usize, usize),
    ) -> Result<Rc<DeviceBuffer<'ctx>>> {
        let (kind, rows, columns, owner) = self.matrix(binding, context, role)?;
        if (kind, rows, columns) != expected {
            return Err(Error::InvalidDimension);
        }
        Ok(owner)
    }
    fn acquire_roles<const N: usize>(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        roles: [MtpRole; N],
    ) -> Result<[Rc<DeviceBuffer<'ctx>>; N]> {
        let shape = binding.serving().draft_shape();
        let mut acquired = Vec::new();
        acquired.try_reserve_exact(N).map_err(|_| Error::InputAllocation)?;
        for role in roles {
            let expected = rt_dense_shape(shape, role).ok_or(Error::IdentityMismatch)?;
            acquired.push(self.acquire_matrix(binding, context, role, expected)?);
        }
        acquired.try_into().map_err(|_| Error::InvalidDimension)
    }
    /// The scalar prefill graphs retain these exact model allocations, including
    /// the genuine whole embedding table. Shape metadata cannot replace an Rc
    /// owner or permit a different allocation to be substituted during capture.
    pub(in crate::qwen_forward) fn scalar_prefill_weights(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        embedding: &super::super::super::executor::original_prompt::embedding::OriginalPromptEmbedding<'ctx>,
    ) -> Result<Rc<leleka_cuda_driver::OriginalMtpRetainedScalarWeights<'ctx>>> {
        self.validate(binding, context)?;
        let roles = self.acquire_roles(binding, context, SCALAR_PREFILL_ROLES)?;
        let (table, _, _, _) = embedding.retain(binding, context)?;
        let descriptor = embedding.borrow(binding, context)?;
        let bank =
            leleka_cuda_driver::OriginalMtpRetainedScalarWeights::retain(self.context, roles, table, &descriptor)
                .map_err(driver_error)?;
        self.validate(binding, context)?;
        Ok(Rc::new(bank))
    }
    /// Exact full MTP forward role order. The caller lends the model-affine
    /// native-head allocation from `OriginalNativeOutput::mtp_head`; this
    /// cache never fabricates a replacement head buffer or dispatch profile.
    /// The id vocabulary is the native head's own vocabulary.
    pub(in crate::qwen_forward) fn full_forward_weights(
        &self,
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        prefix: Rc<leleka_cuda_driver::OriginalMtpRetainedPrefix<'ctx>>,
        heads: MtpHeadSources<'_, 'ctx>,
    ) -> Result<Rc<leleka_cuda_driver::OriginalMtpRetainedFullWeights<'ctx>>> {
        let head = heads.native;
        let id_vocab = head.vocabulary();
        self.admit_full_forward(binding, context, head, id_vocab)?;
        let roles = self.acquire_roles(binding, context, FULL_FORWARD_ROLES)?;
        let experts = self.expert_bank(binding, context)?;
        let (head_weights, head_rows, subset) = Self::select_head(heads);
        let full_head = FullForwardHead {
            weights: head_weights,
            kind: head.kind(),
            rows: head_rows,
            id_vocabulary: id_vocab,
            subset,
            dispatch: head.dispatch(),
        };
        let weights = FullWeights::retain(context, prefix, roles, experts, full_head).map_err(driver_error)?;
        self.validate(binding, context)?;
        Ok(Rc::new(weights))
    }
    /// Literal bind: with a draft_vocab subset the draft head is the gathered
    /// rows (`dhead_`, `n_dvocab_` of them), else the native head itself.
    fn admit_full_forward(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        head: &OriginalMtpNativeHead<'ctx>,
        id_vocab: usize,
    ) -> Result<()> {
        self.validate(binding, context)?;
        if head.columns() != binding.serving().draft_shape().n || id_vocab != head.vocabulary() {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn select_head(heads: MtpHeadSources<'_, 'ctx>) -> HeadBinding<'ctx> {
        match heads.draft {
            Some(draft) => (draft.rows(), draft.count(), Some(draft.subset_pair())),
            None => (heads.native.weights(), heads.native.vocabulary(), None),
        }
    }
    pub(in crate::qwen_forward) fn metadata_bytes(&self) -> Result<usize> {
        self.dense
            .capacity()
            .checked_mul(std::mem::size_of::<RetainedDense<'ctx>>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::Overflow)
    }
}

pub(super) fn rt_kind(kind: MtpKind) -> Result<leleka_cuda_driver::OriginalMtpTensorKind> {
    use leleka_cuda_driver::OriginalMtpTensorKind as K;
    match kind {
        MtpKind::Q8_0 => Ok(K::Q8_0),
        MtpKind::Bf16 => Ok(K::Bf16),
        MtpKind::F32 => Ok(K::F32),
        MtpKind::Q2_0 => Err(Error::InvalidDimension),
    }
}
