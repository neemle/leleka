//! The frame of one draft token and the input of a draft step: `MtpFrame` (which target position, token and depth a
//! draft branch stands on) and `MtpInput`, the pre-FC norms and the two Q8_0 matrices that turn the source residual
//! and the next-token embedding into the draft step input. Frames are valid only for the current target session and
//! epoch, so a reset or rewind invalidates every older one. No CPU forward arithmetic happens here.

use super::{
    Context, DeviceBuffer, Dimension, Error, KnownNext, ModelBinding, MoeWeightCache, MtpFrame, MtpInput, MtpKind,
    MtpRole, MtpSession, MtpStepProduct, Position, PrefillStepProduct, QwenSession, Rc, Result, Stage,
    TargetStepProduct, TokenId, allocate, binding_error, download, driver_error, f32_weights, norm, preflight, project,
    release, reserve, upload, validate_values,
};

impl MtpFrame {
    fn within_bounds(&self, serving_cells: u64) -> Result<bool> {
        Ok(self.token == TokenId::new(u64::from(self.token.get()), Dimension::new(248320)?)?
            && self.position.get() < serving_cells
            && self.depth < 4)
    }
    pub(in super::super) fn validate(&self, binding: &ModelBinding, session: &QwenSession<'_>) -> Result<()> {
        self.origin.validate(session)?;
        if !self.binding.matches(&binding.identity()) || self.epoch.get() != self.generation {
            return Err(Error::IdentityMismatch);
        }
        binding.mtp_weights().map_err(binding_error)?.validate_binding(binding).map_err(binding_error)?;
        if !self.within_bounds(binding.input_constants().bound_cells())? {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn token(&self) -> TokenId {
        self.token
    }
    pub(in super::super) fn position(&self) -> Position {
        self.position
    }
    pub(in super::super) fn same(&self, other: &Self) -> bool {
        self.binding.matches(&other.binding)
            && self.token == other.token
            && self.position == other.position
            && self.generation == other.generation
            && self.depth == other.depth
            && Rc::ptr_eq(&self.epoch, &other.epoch)
            && self.origin.same_prefix(&other.origin)
    }
}
/// The hidden residual streams of the source row and the embedding row of the next token.
struct InputRows<'a> {
    streams: &'a [f32],
    embedding: &'a [f32],
}
impl MtpInput {
    pub(in super::super) fn from_previous(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        draft: &MtpSession,
        previous: &MtpStepProduct,
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        previous.frame.validate(binding, session)?;
        let position = Position::new(
            previous.frame.position.get().checked_add(1).ok_or(Error::Overflow)?,
            crate::qwen_forward::contract::position_dimension(),
        )?;
        let mut frame = draft.frame(binding, position, previous.predicted, previous.frame.origin.clone())?;
        frame.depth = previous.frame.depth.checked_add(1).ok_or(Error::Overflow)?;
        frame.validate(binding, session)?;
        Self::compute(binding, session, frame, &previous.streams, cache)
    }
    pub(in super::super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(in super::super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    /// R_i plus the exact next-token embedding, transformed by MTP's own
    /// pre-FC norms and two Q8_0 matrices. No CPU forward arithmetic.
    pub(in super::super) fn from_target(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        draft: &MtpSession,
        next: KnownNext<'_, TargetStepProduct>,
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        let KnownNext { source, next_token } = next;
        let (_, position, streams, origin) = source.mtp_source(binding, session)?;
        let frame = draft.frame(binding, position, next_token, origin)?;
        frame.validate(binding, session)?;
        Self::compute(binding, session, frame, streams, cache)
    }
    pub(in super::super) fn from_prefill(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        draft: &MtpSession,
        next: KnownNext<'_, PrefillStepProduct>,
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        let KnownNext { source, next_token } = next;
        let (_, position, streams, origin) = source.mtp_source(binding, session)?;
        let frame = draft.frame(binding, position, next_token, origin)?;
        frame.validate(binding, session)?;
        Self::compute(binding, session, frame, streams, cache)
    }
    pub(super) fn compute(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        frame: MtpFrame,
        streams: &[f32],
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::MtpInput,
        );
        frame.validate(binding, session)?;
        validate_values(streams, 10240)?;
        let context = session.mtp_context()?;
        preflight(context, 2 * 40960 + 5 * 10240 + 2 * 1310720 + 10000)?;
        let embedding = binding.embedding_row(frame.token.get()).map_err(binding_error)?;
        if cache.has_mtp_input_workspace() {
            return Self::compute_queued(binding, session, frame, InputRows { streams, embedding: &embedding }, cache);
        }
        Self::compute_host(binding, session, frame, (streams, &embedding), (context, cache))
    }
    fn compute_host(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        frame: MtpFrame,
        (streams, embedding): (&[f32], &[f32]),
        (context, cache): (&Context<'_>, &MoeWeightCache<'_>),
    ) -> Result<Self> {
        let en = norm(context, binding, MtpRole::EmbeddingNorm, embedding, cache)?;
        let e2 = project(context, binding, MtpRole::FcEmbedding, &en, cache)?;
        let hn = norm(context, binding, MtpRole::HiddenNorm, streams, cache)?;
        let h2 = project_hidden_chunks(context, binding, &hn, cache)?;
        let result = broadcast_streams(context, &h2, &e2)?;
        frame.validate(binding, session)?;
        Ok(Self { frame, streams: result })
    } // Each role is acquired at the original stage. Scratch is exclusively
    // borrowed from a separate owner while actual dense weights stay immutable.
    pub(super) fn compute_queued(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        frame: MtpFrame,
        rows: InputRows<'_>,
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        let InputRows { streams, embedding } = rows;
        let context = session.mtp_context()?;
        let en_gamma = f32_weights(binding, MtpRole::EmbeddingNorm, cache)?;
        validate_values(embedding, 2560)?;
        validate_values(&en_gamma, 2560)?;
        let (_, _, _, en_weights) = cache.mtp_matrix(binding, context, MtpRole::EmbeddingNorm)?;
        let owner = cache.mtp_input_workspace_owner(binding, context)?;
        owner.with_workspace(|workspace| {
            let mut prefix = workspace.begin(embedding, streams).map_err(driver_error)?;
            if let Err(primary) = admit_queued_prefix(&mut prefix, binding, context, cache, (streams, en_weights)) {
                return refuse_queued(prefix, primary);
            }
            Self::complete_queued(prefix, (binding, session, context), cache, frame)
        })
    }
    fn complete_queued(
        prefix: leleka_cuda_driver::MtpInputPrefix<'_, '_>,
        (binding, session, context): (&ModelBinding, &QwenSession<'_>, &Context<'_>),
        cache: &MoeWeightCache<'_>,
        frame: MtpFrame,
    ) -> Result<Self> {
        let completion = prefix.finish().map_err(driver_error)?;
        #[cfg(test)]
        if let Some(stage) = completion.refusal_stage() {
            eprintln!("PUBLIC MTP input queued numeric stage={stage}");
        }
        let result = completion.into_streams().map_err(input_refusal)?;
        validate_values(&result, 10240)?;
        frame.validate(binding, session)?;
        cache.validate(binding, context)?;
        #[cfg(test)]
        cache.note_mtp_input_completed();
        Ok(Self { frame, streams: result })
    }
}
/// The original host H assembly: the hidden stream projected in four 2560-wide chunks.
fn project_hidden_chunks(
    context: &Context<'_>,
    binding: &ModelBinding,
    hn: &[f32],
    cache: &MoeWeightCache<'_>,
) -> Result<Vec<f32>> {
    let mut h2 = reserve(10240)?;
    for chunk in hn.as_chunks::<2560>().0 {
        h2.extend_from_slice(&project(context, binding, MtpRole::FcHidden, chunk, cache)?);
    }
    Ok(h2)
}
fn broadcast_streams(context: &Context<'_>, h2: &[f32], e2: &[f32]) -> Result<Box<[f32]>> {
    let hidden = upload(context, h2)?;
    let emb = upload(context, e2)?;
    let mut out = allocate(context, 10240)?;
    context.mtp_broadcast_f32(&hidden, &emb, &mut out).map_err(driver_error)?;
    let result = download(&out, 10240)?;
    release([hidden, emb, out])?;
    Ok(result)
}
fn queued_embedding<'lease, 'ctx: 'lease>(
    prefix: &mut leleka_cuda_driver::MtpInputPrefix<'lease, 'ctx>,
    binding: &ModelBinding,
    context: &Context<'_>,
    cache: &'lease MoeWeightCache<'ctx>,
    en_weights: &'lease DeviceBuffer<'ctx>,
) -> Result<()> {
    prefix.embedding_norm(en_weights).map_err(driver_error)?;
    let (kind, rows, columns, weights) = cache.mtp_matrix(binding, context, MtpRole::FcEmbedding)?;
    queued_fc_shape(kind, rows, columns)?;
    preflight(context, columns * 4 + rows * 4 + columns / 32 * 36 + 4)?;
    prefix.embedding_projection(weights).map_err(driver_error)
}
fn queued_hidden_norm<'lease, 'ctx: 'lease>(
    prefix: &mut leleka_cuda_driver::MtpInputPrefix<'lease, 'ctx>,
    binding: &ModelBinding,
    context: &Context<'_>,
    cache: &'lease MoeWeightCache<'ctx>,
    streams: &[f32],
) -> Result<()> {
    let hn_gamma = f32_weights(binding, MtpRole::HiddenNorm, cache)?;
    validate_values(streams, 10240)?;
    validate_values(&hn_gamma, 10240)?;
    let (_, _, _, hn_weights) = cache.mtp_matrix(binding, context, MtpRole::HiddenNorm)?;
    prefix.hidden_norm(hn_weights).map_err(driver_error)
}
fn queued_hidden_projections<'lease, 'ctx: 'lease>(
    prefix: &mut leleka_cuda_driver::MtpInputPrefix<'lease, 'ctx>,
    binding: &ModelBinding,
    context: &Context<'_>,
    cache: &'lease MoeWeightCache<'ctx>,
) -> Result<()> {
    // The original host H assembly allocation remains at its role
    // point; this queue changes only numerical transport storage.
    let _h2 = reserve::<f32>(10240)?;
    for _ in 0..4 {
        let (kind, rows, columns, weights) = cache.mtp_matrix(binding, context, MtpRole::FcHidden)?;
        queued_fc_shape(kind, rows, columns)?;
        preflight(context, columns * 4 + rows * 4 + columns / 32 * 36 + 4)?;
        prefix.hidden_projection(weights).map_err(driver_error)?;
    }
    Ok(())
}
/// Every queued stage of the prefix is admitted in the original order before the prefix may finish.
fn admit_queued_prefix<'lease, 'ctx: 'lease>(
    prefix: &mut leleka_cuda_driver::MtpInputPrefix<'lease, 'ctx>,
    binding: &ModelBinding,
    context: &Context<'_>,
    cache: &'lease MoeWeightCache<'ctx>,
    (streams, en_weights): (&[f32], &'lease DeviceBuffer<'ctx>),
) -> Result<()> {
    queued_embedding(prefix, binding, context, cache, en_weights)?;
    queued_hidden_norm(prefix, binding, context, cache, streams)?;
    queued_hidden_projections(prefix, binding, context, cache)
}
/// A fully completed earlier numerical refusal retains its old
/// priority over a later cache/source/shape admission refusal.
/// CUDA uncertainty keeps conservative transport precedence.
fn refuse_queued<T>(prefix: leleka_cuda_driver::MtpInputPrefix<'_, '_>, primary: Error) -> Result<T> {
    match prefix.drain_prefix().map_err(driver_error)? {
        Some(refusal) => Err(input_refusal(refusal)),
        None => Err(primary),
    }
}
// Only the actual loaded Q8_0 pack opts in; old BF16/unsupported paths stay None.
pub(super) fn queued_fc_shape(kind: MtpKind, rows: usize, columns: usize) -> Result<()> {
    if kind != MtpKind::Q8_0 {
        return Err(Error::Unsupported(Stage::Binding));
    }
    if (rows, columns) != (2560, 2560) {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}
pub(super) fn input_refusal(refusal: leleka_cuda_driver::MtpInputRefusal) -> Error {
    match refusal {
        // Preserve the existing driver_error(InvalidQ8Activation) mapping.
        leleka_cuda_driver::MtpInputRefusal::NonFinite | leleka_cuda_driver::MtpInputRefusal::InvalidQ8Activation => {
            Error::NonFinite
        }
    }
}
impl MtpStepProduct {
    pub(in super::super) fn predicted(&self, binding: &ModelBinding, session: &QwenSession<'_>) -> Result<TokenId> {
        self.frame.validate(binding, session)?;
        Ok(self.predicted)
    }
}
