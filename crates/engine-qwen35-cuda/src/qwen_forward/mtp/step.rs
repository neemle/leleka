//! One MTP draft step: attention read, draft attention, MLP read, experts, final mix, optional greedy head, then
//! commit of the draft state; also the norm and projection helpers the draft stages share. The known-next warm path
//! and the chunk-row path run it without a head; a chunk row commits only a private draft. Block products live until
//! the step is committed and synchronized; a teardown ambiguity stays sticky.

use super::{
    Bf16ProjectionShape, Cell, Context, DenseFormat, DeviceBuffer, Error, ModelBinding, MoeWeightCache, MtpChunkStage,
    MtpFinalMixed, MtpFrame, MtpInput, MtpKind, MtpRole, MtpSession, MtpStepProduct, ProjectionKind, ProjectionSpec,
    QwenSession, Rc, Result, Stage, StepSessions, allocate, download, driver_error, project_attention_out_numeric,
    release, upload, validate_values,
};

pub(in super::super) fn step(
    binding: &ModelBinding,
    sessions: StepSessions<'_, '_, '_>,
    input: MtpInput,
    output: &super::super::output::OutputStage<'_, '_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpStepProduct> {
    step_core(binding, sessions, input, Some(output), cache)?.ok_or(Error::IdentityMismatch)
}
/// Known-next warm path publishes the real draft state, without an unused head.
pub(in super::super) fn warm_step(
    binding: &ModelBinding,
    session: &mut QwenSession<'_>,
    draft: &mut MtpSession,
    input: MtpInput,
    cache: &MoeWeightCache<'_>,
) -> Result<()> {
    if step_core(binding, StepSessions { target: session, draft }, input, None, cache)?.is_some() {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
/// Consume only a sealed, fully completed target chunk row. The original
/// target prefix is a genuine still-current owner anchor, not a claim that
/// this row has already been committed to that prefix. Its full residual is
/// authenticated independently by the chunk transaction before and after
/// executing the unchanged actual draft numerical stages.
pub(in super::super) fn warm_chunk_row(
    binding: &ModelBinding,
    txn: &mut super::super::session::chunk::QwenChunkTxn<'_, '_>,
    row: &super::super::session::chunk::ChunkRowResidual,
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
/// The five numerical stage products of one draft step. They stay alive until the step is committed and synchronized,
/// and drop in the reverse order the stages produced them.
struct MtpBlocks {
    final_mixed: super::super::mtp_gr::MtpDraftFinal,
    block: super::super::mtp_experts::MtpBlock,
    mlp: super::super::mtp_gr::MtpMlpReady,
    attention: super::super::mtp_attention::MtpAttentionReady,
    read: super::super::mtp_gr::MtpAttentionRead,
}
fn run_blocks(
    binding: &ModelBinding,
    input: &MtpInput,
    (session, draft): (&QwenSession<'_>, &MtpSession),
    cache: &MoeWeightCache<'_>,
    transport_failed: &Rc<Cell<bool>>,
) -> Result<MtpBlocks> {
    let read = super::super::mtp_gr::attention_read(binding, input, session, cache)?;
    let owners = super::super::mtp_attention::MtpStepOwners { binding, session, cache };
    let attention =
        super::super::mtp_attention::MtpAttentionStage::run(owners, &read, draft, Rc::clone(transport_failed))?;
    let mlp = super::super::mtp_gr::mlp_read(binding, &attention, session, cache)?;
    let block =
        super::super::mtp_experts::MtpExpertStage::run(binding, &mlp, session, cache, Rc::clone(transport_failed))?;
    let final_mixed = super::super::mtp_gr::finalize(binding, &block, &mlp, session, cache)?;
    if !input.frame.same(final_mixed.frame()) || !input.frame.same(attention.frame()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(MtpBlocks { final_mixed, block, mlp, attention, read })
}
fn copy_streams(values: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut streams = reserve(10240)?;
    streams.extend_from_slice(values);
    let mut retained = reserve(10240)?;
    retained.extend_from_slice(&streams);
    Ok((streams, retained))
}
fn step_run(
    binding: &ModelBinding,
    sessions: &mut StepSessions<'_, '_, '_>,
    input: MtpInput,
    output: Option<&super::super::output::OutputStage<'_, '_>>,
    (cache, transport_failed): (&MoeWeightCache<'_>, &Rc<Cell<bool>>),
) -> Result<Option<MtpStepProduct>> {
    let (session, draft) = (&mut *sessions.target, &mut *sessions.draft);
    input.frame.validate(binding, session)?;
    draft.prior(&input.frame)?;
    let blocks = run_blocks(binding, &input, (session, draft), cache, transport_failed)?;
    let predicted = output.map(|head| head.mtp_greedy(binding, blocks.final_mixed.mixed(), session)).transpose()?;
    let (streams, retained) = copy_streams(blocks.final_mixed.streams())?;
    // Teardown/synchronization ambiguity is sticky, never erased by rewind.
    session.finish_mtp_device()?;
    input.frame.validate(binding, session)?;
    draft.commit(&input.frame, blocks.attention.into_pending_kv(), retained.into_boxed_slice())?;
    Ok(predicted.map(|predicted| MtpStepProduct { frame: input.frame, predicted, streams: streams.into_boxed_slice() }))
}
pub(super) fn step_core(
    binding: &ModelBinding,
    mut sessions: StepSessions<'_, '_, '_>,
    input: MtpInput,
    output: Option<&super::super::output::OutputStage<'_, '_>>,
    cache: &MoeWeightCache<'_>,
) -> Result<Option<MtpStepProduct>> {
    let transport_failed = Rc::new(Cell::new(false));
    let result = step_run(binding, &mut sessions, input, output, (cache, &transport_failed));
    let session = &mut *sessions.target;
    if transport_failed.get() {
        session.note_mtp_failure(&Error::CudaExecution);
    }
    if let Err(error) = &result {
        session.note_mtp_failure(error);
    }
    result
}
impl MtpFinalMixed {
    pub(in super::super) fn from_native_mixer(frame: MtpFrame, values: Box<[f32]>) -> Result<Self> {
        validate_values(&values, 2560)?;
        Ok(Self { frame, values })
    }
    pub(in super::super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(in super::super) fn values(&self) -> &[f32] {
        &self.values
    }
}
pub(in super::super) fn preflight(context: &Context<'_>, bytes: usize) -> Result<()> {
    if context.allocated_bytes().checked_add(bytes).is_none_or(|v| v > context.budget_bytes()) {
        Err(Error::InputAllocation)
    } else {
        Ok(())
    }
}
pub(in super::super) fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::InputAllocation)?;
    Ok(v)
}
pub(in super::super) fn f32_weights(
    binding: &ModelBinding,
    role: MtpRole,
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let values = cache.mtp_f32(binding, role)?;
    let mut out = reserve(values.len())?;
    out.extend_from_slice(values);
    Ok(out.into_boxed_slice())
}
fn norm_launch(
    context: &Context<'_>,
    hidden: bool,
    (x, w, y): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
) -> Result<()> {
    if hidden { context.mtp_hidden_norm_f32(x, w, y) } else { context.mtp_embedding_norm_f32(x, w, y) }
        .map_err(driver_error)
}
fn norm_width(hidden: bool) -> usize {
    if hidden { 10240 } else { 2560 }
}
pub(super) fn norm(
    context: &Context<'_>,
    binding: &ModelBinding,
    role: MtpRole,
    values: &[f32],
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let hidden = role == MtpRole::HiddenNorm;
    let gamma = f32_weights(binding, role, cache)?;
    let n = norm_width(hidden);
    validate_values(values, n)?;
    validate_values(&gamma, n)?;
    let x = upload(context, values)?;
    let (_, _, _, w) = cache.mtp_matrix(binding, context, role)?;
    let mut y = allocate(context, n)?;
    norm_launch(context, hidden, (&x, w, &mut y))?;
    let result = download(&y, n)?;
    release([x, y])?;
    Ok(result)
}
fn project_kernel(
    context: &Context<'_>,
    kind: MtpKind,
    weights: &DeviceBuffer<'_>,
    (x, y): (&DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    (rows, columns): (usize, usize),
) -> Result<()> {
    match kind {
        MtpKind::Bf16 => context.bf16_f32(weights, x, y, Bf16ProjectionShape { rows, columns }),
        MtpKind::Q8_0 => context.project_q8_1(
            weights,
            x,
            y,
            ProjectionSpec { rows, columns, kind: ProjectionKind::Dense(DenseFormat::Q8_0) },
        ),
        _ => unreachable!(),
    }
    .map_err(driver_error)
}
/// Bounded exact row tiles of the separately pinned MTP pack. Every numerical
/// projection uses the already qualified native CUDA format dispatcher.
/// Whole immutable dense role; each original row's projection schedule is unchanged.
pub(in super::super) fn project(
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
    let result =
        project_kernel(context, kind, weights, (&x, &mut y), (rows, columns)).and_then(|()| download(&y, rows));
    let cleanup = release([x, y]);
    let output = result?;
    cleanup?;
    Ok(output)
}

// Closed AttentionOutput consumer: only the matching actual MTP gated product
// supplies activation. The ordinary host-vector project() above stays unchanged.
pub(in super::super) fn project_attention_output(
    context: &Context<'_>,
    binding: &ModelBinding,
    session: &QwenSession<'_>,
    input: &super::super::mtp_attention::MtpGated<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    input.validate(binding, session)?;
    if !std::ptr::eq(session.mtp_context()?, context) {
        return Err(Error::IdentityMismatch);
    }
    let (kind, rows, columns, weights) = cache.mtp_matrix(binding, context, MtpRole::AttentionOutput)?;
    if (kind, rows, columns) != (MtpKind::Q8_0, 2560, 6144) {
        return Err(Error::InvalidDimension);
    }
    project_attention_out_numeric(context, weights, input.numeric())
}
