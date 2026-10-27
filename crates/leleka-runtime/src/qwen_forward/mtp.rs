//! Sealed single-token MTP producer seams. No metadata-only readiness.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Dimension, Error, Position, Result, Stage, TokenId},
    executor::{PrefillStepProduct, TargetStepProduct},
    qsa_index::{
        allocate, binding_error, download, driver_error, release, upload, validate_values,
    },
    session::{QwenSession, TargetStepOrigin},
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::{
    Bf16ProjectionShape, Context, DenseFormat, DeviceBuffer, ProjectionKind, ProjectionSpec,
};
use std::{cell::Cell, rc::Rc};
#[path = "mtp_state.rs"]
mod state;
#[path = "mtp_kv_only.rs"]
mod kv_only;
pub(super) use kv_only::produce_chunk_kv_only;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use state::MtpChunkNumericSnapshot;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use state::PrefixDraftSnapshot;
pub(super) use state::{DenseKv, MtpChunkStage, MtpSession, MtpKvPrefill, ReadyMtpKvPrefill};

/// Created only from a successful current target product or a checked draft
/// successor. Reset/rewind invalidates every prior branch capability.
#[derive(Clone)]
pub(super) struct MtpFrame {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    origin: TargetStepOrigin,
    epoch: Rc<Cell<u64>>,
    generation: u64,
    depth: u8,
}
impl MtpFrame {
    pub(super) fn validate(&self, binding: &ModelBinding, session: &QwenSession<'_>) -> Result<()> {
        self.origin.validate(session)?;
        if !self.binding.matches(&binding.identity()) || self.epoch.get() != self.generation {
            return Err(Error::IdentityMismatch);
        }
        binding
            .mtp_weights()
            .map_err(binding_error)?
            .validate_binding(binding)
            .map_err(binding_error)?;
        if self.token != TokenId::new(u64::from(self.token.get()), Dimension::new(248320)?)?
            || self.position.get() >= crate::qwen_forward::contract::serving_cells()
            || self.depth >= 4
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn token(&self) -> TokenId {
        self.token
    }
    pub(super) fn position(&self) -> Position {
        self.position
    }
    pub(super) fn same(&self, other: &Self) -> bool {
        self.binding.matches(&other.binding)
            && self.token == other.token
            && self.position == other.position
            && self.generation == other.generation
            && self.depth == other.depth
            && Rc::ptr_eq(&self.epoch, &other.epoch)
            && self.origin.same_prefix(&other.origin)
    }
}
pub(super) struct MtpInput {
    frame: MtpFrame,
    streams: Box<[f32]>,
}
impl MtpInput {
    pub(super) fn from_previous(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        draft: &MtpSession,
        previous: &MtpStepProduct,
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        previous.frame.validate(binding, session)?;
        let position = Position::new(
            previous
                .frame
                .position
                .get()
                .checked_add(1)
                .ok_or(Error::Overflow)?,
            crate::qwen_forward::contract::position_dimension(),
        )?;
        let mut frame = draft.frame(
            binding,
            position,
            previous.predicted,
            previous.frame.origin.clone(),
        )?;
        frame.depth = previous.frame.depth.checked_add(1).ok_or(Error::Overflow)?;
        frame.validate(binding, session)?;
        Self::compute(binding, session, frame, &previous.streams, cache)
    }
    pub(super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    /// R_i plus the exact next-token embedding, transformed by MTP's own
    /// pre-FC norms and two Q8_0 matrices. No CPU forward arithmetic.
    pub(super) fn from_target(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        draft: &MtpSession,
        source: &TargetStepProduct,
        next_token: TokenId,
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        let (_, position, streams, origin) = source.mtp_source(binding, session)?;
        let frame = draft.frame(binding, position, next_token, origin)?;
        frame.validate(binding, session)?;
        Self::compute(binding, session, frame, streams, cache)
    }
    pub(super) fn from_prefill(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        draft: &MtpSession,
        source: &PrefillStepProduct,
        next_token: TokenId,
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        let (_, position, streams, origin) = source.mtp_source(binding, session)?;
        let frame = draft.frame(binding, position, next_token, origin)?;
        frame.validate(binding, session)?;
        Self::compute(binding, session, frame, streams, cache)
    }
    fn compute(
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
        let embedding = binding
            .embedding_row(frame.token.get())
            .map_err(binding_error)?;
        if cache.has_mtp_input_workspace() {
            return Self::compute_queued(binding, session, frame, streams, &embedding, cache);
        }
        let en = norm(
            context,
            binding,
            MtpRole::EmbeddingNorm,
            &embedding,
            false,
            cache,
        )?;
        let e2 = project(context, binding, MtpRole::FcEmbedding, &en, cache)?;
        let hn = norm(context, binding, MtpRole::HiddenNorm, streams, true, cache)?;
        let mut h2 = reserve(10240)?;
        for chunk in hn.as_chunks::<2560>().0 {
            h2.extend_from_slice(&project(context, binding, MtpRole::FcHidden, chunk, cache)?);
        }
        let hidden = upload(context, &h2)?;
        let emb = upload(context, &e2)?;
        let mut out = allocate(context, 10240)?;
        context
            .mtp_broadcast_f32(&hidden, &emb, &mut out)
            .map_err(driver_error)?;
        let result = download(&out, 10240)?;
        release([hidden, emb, out])?;
        frame.validate(binding, session)?;
        Ok(Self {
            frame,
            streams: result,
        })
    }
    // Each role is acquired at the original stage. Scratch is exclusively
    // borrowed from a separate owner while actual dense weights stay immutable.
    fn compute_queued(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        frame: MtpFrame,
        streams: &[f32],
        embedding: &[f32],
        cache: &MoeWeightCache<'_>,
    ) -> Result<Self> {
        let context = session.mtp_context()?;
        let en_gamma = f32_weights(binding, MtpRole::EmbeddingNorm, cache)?;
        validate_values(embedding, 2560)?;
        validate_values(&en_gamma, 2560)?;
        let (_, _, _, en_weights) = cache.mtp_matrix(binding, context, MtpRole::EmbeddingNorm)?;
        let owner = cache.mtp_input_workspace_owner(binding, context)?;
        owner.with_workspace(|workspace| {
            let mut prefix = workspace.begin(embedding, streams).map_err(driver_error)?;
            let admitted: Result<()> = (|| {
                prefix.embedding_norm(en_weights).map_err(driver_error)?;
                let (kind, rows, columns, weights) =
                    cache.mtp_matrix(binding, context, MtpRole::FcEmbedding)?;
                queued_fc_shape(kind, rows, columns)?;
                preflight(context, columns * 4 + rows * 4 + columns / 32 * 36 + 4)?;
                prefix.embedding_projection(weights).map_err(driver_error)?;
                let hn_gamma = f32_weights(binding, MtpRole::HiddenNorm, cache)?;
                validate_values(streams, 10240)?;
                validate_values(&hn_gamma, 10240)?;
                let (_, _, _, hn_weights) =
                    cache.mtp_matrix(binding, context, MtpRole::HiddenNorm)?;
                prefix.hidden_norm(hn_weights).map_err(driver_error)?;
                // The original host H assembly allocation remains at its role
                // point; this queue changes only numerical transport storage.
                let _h2 = reserve::<f32>(10240)?;
                for _ in 0..4 {
                    let (kind, rows, columns, weights) =
                        cache.mtp_matrix(binding, context, MtpRole::FcHidden)?;
                    queued_fc_shape(kind, rows, columns)?;
                    preflight(context, columns * 4 + rows * 4 + columns / 32 * 36 + 4)?;
                    prefix.hidden_projection(weights).map_err(driver_error)?;
                }
                Ok(())
            })();
            if let Err(primary) = admitted {
                // A fully completed earlier numerical refusal retains its old
                // priority over a later cache/source/shape admission refusal.
                // CUDA uncertainty keeps conservative transport precedence.
                return match prefix.drain_prefix().map_err(driver_error)? {
                    Some(refusal) => Err(input_refusal(refusal)),
                    None => Err(primary),
                };
            }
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
        })
    }
}
// Only the actual loaded Q8_0 pack opts in; old BF16/unsupported paths stay None.
fn queued_fc_shape(kind: MtpKind, rows: usize, columns: usize) -> Result<()> {
    if kind != MtpKind::Q8_0 {
        return Err(Error::Unsupported(Stage::Binding));
    }
    if (rows, columns) != (2560, 2560) {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}
fn input_refusal(refusal: leleka_cuda_driver::MtpInputRefusal) -> Error {
    match refusal {
        // Preserve the existing driver_error(InvalidQ8Activation) mapping.
        leleka_cuda_driver::MtpInputRefusal::NonFinite
        | leleka_cuda_driver::MtpInputRefusal::InvalidQ8Activation => Error::NonFinite,
    }
}
/// A completed draft with its exact post-MLP residual. Only this composer can
/// publish draft state after the reused main output head finishes successfully.
pub(super) struct MtpStepProduct {
    frame: MtpFrame,
    predicted: TokenId,
    streams: Box<[f32]>,
}
impl MtpStepProduct {
    pub(super) fn predicted(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'_>,
    ) -> Result<TokenId> {
        self.frame.validate(binding, session)?;
        Ok(self.predicted)
    }
}
pub(super) fn step(
    binding: &ModelBinding,
    session: &mut QwenSession<'_>,
    draft: &mut MtpSession,
    input: MtpInput,
    output: &super::output::OutputStage<'_, '_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpStepProduct> {
    step_core(binding, session, draft, input, Some(output), cache)?.ok_or(Error::IdentityMismatch)
}
/// Known-next warm path publishes the real draft state, without an unused head.
pub(super) fn warm_step(
    binding: &ModelBinding,
    session: &mut QwenSession<'_>,
    draft: &mut MtpSession,
    input: MtpInput,
    cache: &MoeWeightCache<'_>,
) -> Result<()> {
    if step_core(binding, session, draft, input, None, cache)?.is_some() {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
/// Consume only a sealed, fully completed target chunk row. The original
/// target prefix is a genuine still-current owner anchor, not a claim that
/// this row has already been committed to that prefix. Its full residual is
/// authenticated independently by the chunk transaction before and after
/// executing the unchanged actual draft numerical stages.
pub(super) fn warm_chunk_row(
    binding: &ModelBinding,
    txn: &mut super::session::chunk::QwenChunkTxn<'_, '_>,
    row: &super::session::chunk::ChunkRowResidual,
    stage: &mut MtpChunkStage<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<()> {
    txn.with_mtp_row(row, |target, position, next, streams, origin| {
        stage.validate_anchor(binding, target)?;
        if stage.next_position() != position.get() || !stage.anchor().same_prefix(&origin) {
            return Err(Error::IdentityMismatch);
        }
        let frame = stage.candidate().frame(binding, position, next, origin)?;
        frame.validate(binding, target)?;
        let input = MtpInput::compute(binding, target, frame, streams, cache)?;
        // Only a PRIVATE draft is committed here; the live original draft
        // remains exclusively borrowed by MtpChunkStage until joint publish.
        warm_step(binding, target, stage.candidate_mut(), input, cache)?;
        stage.validate_anchor(binding, target)
    })
}
fn step_core(
    binding: &ModelBinding,
    session: &mut QwenSession<'_>,
    draft: &mut MtpSession,
    input: MtpInput,
    output: Option<&super::output::OutputStage<'_, '_>>,
    cache: &MoeWeightCache<'_>,
) -> Result<Option<MtpStepProduct>> {
    let transport_failed = Rc::new(Cell::new(false));
    let result = (|| {
        input.frame.validate(binding, session)?;
        draft.prior(&input.frame)?;
        let read = super::mtp_gr::attention_read(binding, &input, session, cache)?;
        let attention = super::mtp_attention::MtpAttentionStage::run(
            binding,
            &read,
            draft,
            session,
            cache,
            Rc::clone(&transport_failed),
        )?;
        let mlp = super::mtp_gr::mlp_read(binding, &attention, session, cache)?;
        let block = super::mtp_experts::MtpExpertStage::run(
            binding,
            &mlp,
            session,
            cache,
            Rc::clone(&transport_failed),
        )?;
        let final_mixed = super::mtp_gr::finalize(binding, &block, &mlp, session, cache)?;
        if !input.frame.same(final_mixed.frame()) || !input.frame.same(attention.frame()) {
            return Err(Error::IdentityMismatch);
        }
        let predicted = output
            .map(|head| head.mtp_greedy(binding, final_mixed.mixed(), session))
            .transpose()?;
        let mut streams = reserve(10240)?;
        streams.extend_from_slice(final_mixed.streams());
        let mut retained = reserve(10240)?;
        retained.extend_from_slice(&streams);
        // Teardown/synchronization ambiguity is sticky, never erased by rewind.
        session.finish_mtp_device()?;
        input.frame.validate(binding, session)?;
        draft.commit(
            &input.frame,
            attention.into_pending_kv(),
            retained.into_boxed_slice(),
        )?;
        Ok(predicted.map(|predicted| MtpStepProduct {
            frame: input.frame,
            predicted,
            streams: streams.into_boxed_slice(),
        }))
    })();
    if transport_failed.get() {
        session.note_mtp_failure(&Error::CudaExecution);
    }
    if let Err(error) = &result {
        session.note_mtp_failure(error);
    }
    result
}
/// Final MTP native mixer alone can construct this finite producer. The main
/// output head consumes it without running target GR again.
pub(super) struct MtpFinalMixed {
    frame: MtpFrame,
    values: Box<[f32]>,
}
impl MtpFinalMixed {
    pub(super) fn from_native_mixer(frame: MtpFrame, values: Box<[f32]>) -> Result<Self> {
        validate_values(&values, 2560)?;
        Ok(Self { frame, values })
    }
    pub(super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
}
pub(super) fn preflight(context: &Context<'_>, bytes: usize) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(bytes)
        .is_none_or(|v| v > context.budget_bytes())
    {
        Err(Error::InputAllocation)
    } else {
        Ok(())
    }
}
pub(super) fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::InputAllocation)?;
    Ok(v)
}
pub(super) fn f32_weights(
    binding: &ModelBinding,
    role: MtpRole,
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let values = cache.mtp_f32(binding, role)?;
    let mut out = reserve(values.len())?;
    out.extend_from_slice(values);
    Ok(out.into_boxed_slice())
}
fn norm(
    context: &Context<'_>,
    binding: &ModelBinding,
    role: MtpRole,
    values: &[f32],
    hidden: bool,
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let gamma = f32_weights(binding, role, cache)?;
    let n = if hidden { 10240 } else { 2560 };
    validate_values(values, n)?;
    validate_values(&gamma, n)?;
    let x = upload(context, values)?;
    let (_, _, _, w) = cache.mtp_matrix(binding, context, role)?;
    let mut y = allocate(context, n)?;
    if hidden {
        context.mtp_hidden_norm_f32(&x, w, &mut y)
    } else {
        context.mtp_embedding_norm_f32(&x, w, &mut y)
    }
    .map_err(driver_error)?;
    let result = download(&y, n)?;
    release([x, y])?;
    Ok(result)
}
/// Bounded exact row tiles of the separately pinned MTP pack. Every numerical
/// projection uses the already qualified native CUDA format dispatcher.
/// Whole immutable dense role; each original row's projection schedule is unchanged.
pub(super) fn project(
    context: &Context<'_>,
    binding: &ModelBinding,
    role: MtpRole,
    input: &[f32],
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let (kind, rows, columns, weights) = cache.mtp_matrix(binding, context, role)?;
    if !matches!(kind, MtpKind::Bf16 | MtpKind::Q8_0) {
        return Err(Error::Unsupported(Stage::Binding));
    }
    validate_values(input, columns)?;
    preflight(context, columns * 4 + rows * 4 + columns / 32 * 36 + 4)?;
    let x = upload(context, input)?;
    let mut y = allocate(context, rows)?;
    let result = (|| {
        match kind {
            MtpKind::Bf16 => {
                context.bf16_f32(weights, &x, &mut y, Bf16ProjectionShape { rows, columns })
            }
            MtpKind::Q8_0 => context.project_q8_1(
                weights,
                &x,
                &mut y,
                ProjectionSpec {
                    rows,
                    columns,
                    kind: ProjectionKind::Dense(DenseFormat::Q8_0),
                },
            ),
            _ => unreachable!(),
        }
        .map_err(driver_error)?;
        download(&y, rows)
    })();
    let cleanup = release([x, y]);
    let output = result?;
    cleanup?;
    Ok(output)
}

// Closed AttentionOutput consumer: only the matching actual MTP gated product
// supplies activation. The ordinary host-vector project() above stays unchanged.
pub(super) fn project_attention_output(
    context: &Context<'_>,
    binding: &ModelBinding,
    session: &QwenSession<'_>,
    input: &super::mtp_attention::MtpGated<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    input.validate(binding, session)?;
    if !std::ptr::eq(session.mtp_context()?, context) {
        return Err(Error::IdentityMismatch);
    }
    let (kind, rows, columns, weights) =
        cache.mtp_matrix(binding, context, MtpRole::AttentionOutput)?;
    if (kind, rows, columns) != (MtpKind::Q8_0, 2560, 6144) {
        return Err(Error::InvalidDimension);
    }
    project_attention_out_numeric(context, weights, input.numeric())
}
pub(super) fn project_attention_out_numeric(
    context: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    input: &super::mtp_attention::RetainedGated<'_>,
) -> Result<Box<[f32]>> {
    const ROWS: usize = 2560;
    const COLUMNS: usize = 6144;
    let activation = input.buffer(context)?;
    // Activation is already charged by Context. Reserve the same remaining
    // output/quantizer/status increment as the original upload-based path.
    preflight(context, ROWS * 4 + COLUMNS / 32 * 36 + 4)?;
    let mut y = allocate(context, ROWS)?;
    let result = (|| {
        context
            .project_q8_1(
                weights,
                activation,
                &mut y,
                ProjectionSpec {
                    rows: ROWS,
                    columns: COLUMNS,
                    kind: ProjectionKind::Dense(DenseFormat::Q8_0),
                },
            )
            .map_err(driver_error)?;
        download(&y, ROWS)
    })();
    if result.as_ref().is_err_and(|e| *e == Error::CudaExecution) {
        input.failure_flag().set(true);
    }
    let cleanup = y.release().map_err(driver_error);
    if cleanup.is_err() {
        input.failure_flag().set(true);
    }
    let output = result?;
    cleanup?;
    Ok(output)
}
