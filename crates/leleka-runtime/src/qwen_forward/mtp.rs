//! Sealed single-token MTP producer seams. No metadata-only readiness.
#![allow(dead_code)]
use super::{
    contract::{Dimension, Error, Position, Result, Stage, TokenId},
    executor::TargetStepProduct,
    qsa_index::{
        allocate, binding_error, download, driver_error, release, upload, upload_bytes,
        validate_values,
    },
    session::{QwenSession, TargetStepOrigin},
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::{
    Bf16ProjectionShape, Context, DenseFormat, ProjectionKind, ProjectionSpec,
};
use std::{cell::Cell, rc::Rc};
#[path = "mtp_state.rs"]
mod state;
pub(super) use state::{DenseKv, MtpSession};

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
            || self.position.get() >= 262144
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
    ) -> Result<Self> {
        previous.frame.validate(binding, session)?;
        let position = Position::new(
            previous
                .frame
                .position
                .get()
                .checked_add(1)
                .ok_or(Error::Overflow)?,
            Dimension::new(262144)?,
        )?;
        let mut frame = draft.frame(
            binding,
            position,
            previous.predicted,
            previous.frame.origin.clone(),
        )?;
        frame.depth = previous.frame.depth.checked_add(1).ok_or(Error::Overflow)?;
        frame.validate(binding, session)?;
        Self::compute(binding, session, frame, &previous.streams)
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
    ) -> Result<Self> {
        let (_, position, streams, origin) = source.mtp_source(binding, session)?;
        let frame = draft.frame(binding, position, next_token, origin)?;
        frame.validate(binding, session)?;
        Self::compute(binding, session, frame, streams)
    }
    fn compute(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        frame: MtpFrame,
        streams: &[f32],
    ) -> Result<Self> {
        frame.validate(binding, session)?;
        validate_values(streams, 10240)?;
        let context = session.mtp_context()?;
        preflight(context, 2 * 40960 + 5 * 10240 + 2 * 1310720 + 10000)?;
        let embedding = binding
            .embedding_row(frame.token.get())
            .map_err(binding_error)?;
        let en = norm(context, binding, MtpRole::EmbeddingNorm, &embedding, false)?;
        let e2 = project(context, binding, MtpRole::FcEmbedding, &en)?;
        let hn = norm(context, binding, MtpRole::HiddenNorm, streams, true)?;
        let mut h2 = reserve(10240)?;
        for chunk in hn.as_chunks::<2560>().0 {
            h2.extend_from_slice(&project(context, binding, MtpRole::FcHidden, chunk)?);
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
) -> Result<MtpStepProduct> {
    let result = (|| {
        input.frame.validate(binding, session)?;
        draft.prior(&input.frame)?;
        let read = super::mtp_gr::attention_read(binding, &input, session)?;
        let attention =
            super::mtp_attention::MtpAttentionStage::run(binding, &read, draft, session)?;
        let mlp = super::mtp_gr::mlp_read(binding, &attention, session)?;
        let block = super::mtp_experts::MtpExpertStage::run(binding, &mlp, session)?;
        let final_mixed = super::mtp_gr::finalize(binding, &block, &mlp, session)?;
        if !input.frame.same(final_mixed.frame()) || !input.frame.same(attention.frame()) {
            return Err(Error::IdentityMismatch);
        }
        let predicted = output.mtp_greedy(binding, final_mixed.mixed(), session)?;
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
        Ok(MtpStepProduct {
            frame: input.frame,
            predicted,
            streams: streams.into_boxed_slice(),
        })
    })();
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
pub(super) fn f32_weights(binding: &ModelBinding, role: MtpRole) -> Result<Box<[f32]>> {
    let pack = binding.mtp_weights().map_err(binding_error)?;
    let (kind, rows, columns) = pack.dense_shape(binding, role).map_err(binding_error)?;
    if kind != MtpKind::F32 || rows != 1 {
        return Err(Error::InvalidDimension);
    }
    let bytes = pack
        .dense_rows(binding, role, 0, 1)
        .map_err(binding_error)?;
    let mut values = reserve(columns)?;
    for word in bytes.bytes().as_chunks::<4>().0 {
        values.push(f32::from_le_bytes(*word));
    }
    validate_values(&values, columns)?;
    Ok(values.into_boxed_slice())
}
fn norm(
    context: &Context<'_>,
    binding: &ModelBinding,
    role: MtpRole,
    values: &[f32],
    hidden: bool,
) -> Result<Box<[f32]>> {
    let gamma = f32_weights(binding, role)?;
    let n = if hidden { 10240 } else { 2560 };
    validate_values(values, n)?;
    validate_values(&gamma, n)?;
    let x = upload(context, values)?;
    let w = upload(context, &gamma)?;
    let mut y = allocate(context, n)?;
    if hidden {
        context.mtp_hidden_norm_f32(&x, &w, &mut y)
    } else {
        context.mtp_embedding_norm_f32(&x, &w, &mut y)
    }
    .map_err(driver_error)?;
    let result = download(&y, n)?;
    release([x, w, y])?;
    Ok(result)
}
/// Bounded exact row tiles of the separately pinned MTP pack. Every numerical
/// projection uses the already qualified native CUDA format dispatcher.
pub(super) fn project(
    context: &Context<'_>,
    binding: &ModelBinding,
    role: MtpRole,
    input: &[f32],
) -> Result<Box<[f32]>> {
    let pack = binding.mtp_weights().map_err(binding_error)?;
    let (kind, rows, columns) = pack.dense_shape(binding, role).map_err(binding_error)?;
    if !matches!(kind, MtpKind::Bf16 | MtpKind::Q8_0) {
        return Err(Error::Unsupported(Stage::Binding));
    }
    validate_values(input, columns)?;
    preflight(
        context,
        columns * 4 + 64 * columns * 2 + 64 * 4 + columns / 32 * 36 + 4,
    )?;
    let x = upload(context, input)?;
    let mut output = reserve(rows)?;
    for first in (0..rows).step_by(64) {
        let count = (rows - first).min(64);
        let tile = pack
            .dense_rows(binding, role, first, count)
            .map_err(binding_error)?;
        let weights = upload_bytes(context, tile.bytes())?;
        let mut y = allocate(context, count)?;
        match kind {
            MtpKind::Bf16 => context.bf16_f32(
                &weights,
                &x,
                &mut y,
                Bf16ProjectionShape {
                    rows: count,
                    columns,
                },
            ),
            MtpKind::Q8_0 => context.project_q8_1(
                &weights,
                &x,
                &mut y,
                ProjectionSpec {
                    rows: count,
                    columns,
                    kind: ProjectionKind::Dense(DenseFormat::Q8_0),
                },
            ),
            _ => unreachable!(),
        }
        .map_err(driver_error)?;
        output.extend_from_slice(&download(&y, count)?);
        release([weights, y])?;
    }
    x.release().map_err(driver_error)?;
    validate_values(&output, rows)?;
    Ok(output.into_boxed_slice())
}
