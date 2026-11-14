//! STRA-338 size: the projected columns and the prepared FFN rows of one window of a prefill layer.

use super::{
    AttentionHandoff, BoundLayerKind, ChunkEnv, ChunkRun, Error, ForwardPhase, GdnStage, InjectedResidual, LayerId,
    MicroBank, MicroEnv, MoeExpertStage, MoeRouteStage, NativeMoe, Position, QwenChunkTxn, QwenForward, QwenStepTxn,
    Result, Stage, TokenId, chunk_diagnostic, diagnose, prepare_micro_ffn_rows, prepare_q6_layer_columns,
    read_chunk_attention_ffn,
};
use crate::qwen_forward::gdn::chunk_device::{ChunkEdge, GdnChunkDevice};
use crate::qwen_forward::gdn::{DeviceChunkRow, GdnLayerInput};
use crate::qwen_forward::gr::DetachedGrRead;
use crate::qwen_forward::moe_expert::PreparedMoeRow;
use crate::qwen_forward::prompt_device_rows::PromptWeights;
use crate::qwen_forward::q6_attention_columns::ProjectionRow;
use crate::qwen_forward::session::chunk::{ChunkAttentionRow, ChunkFfnRow};

/// The attention rows of a window and the projections computed for them.
type WindowRows<'s, 'm, 'ctx> = (&'s [ChunkAttentionRow], &'m mut [Vec<ProjectionRow<'s, 'ctx>>]);

/// What the FFN rows of a window are completed with: the retained GR bank of the micro path (when the policy has one)
/// and the device GDN owner of the layer (when it has one).
pub(super) struct WindowOwners<'a, 'ctx> {
    pub(super) bank: Option<MicroBank<'ctx>>,
    pub(super) gdn_device: &'a mut Option<GdnChunkDevice<'ctx>>,
}

/// The micro path's owners: the retained GR bank, which it always has, and the device GDN owner of the layer.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
struct MicroOwners<'a, 'ctx> {
    bank: MicroBank<'ctx>,
    gdn_device: &'a mut Option<GdnChunkDevice<'ctx>>,
}

/// One row of a causal window: its global index, token and position, its attention block and projected columns.
struct CausalRow<'a, 's, 'ctx> {
    index: usize,
    ids: (TokenId, Position),
    attention: &'a ChunkAttentionRow,
    projected: &'a mut Vec<ProjectionRow<'s, 'ctx>>,
}

/// Where the causal rows of a window go: through the device GDN owner when the layer has one, into the FFN rows.
struct CausalSink<'a, 'ctx> {
    device: Option<&'a mut GdnChunkDevice<'ctx>>,
    ffn_rows: &'a mut Vec<ChunkFfnRow>,
}

/// The device GDN owner, the chunk row it steps and the columns that row was projected with.
struct DeviceGdnRow<'a, 'row, 'ctx> {
    device_row: DeviceChunkRow<'a, 'ctx>,
    projection: Option<&'a mut ProjectionRow<'row, 'ctx>>,
}

/// The FFN rows of a window and the native MoE products that went with them.
type WindowFfn<'driver> = (Vec<ChunkFfnRow>, Option<NativeMoe<'driver>>);

impl QwenForward {
    /// The scalar Q6 columns of the window; the native prompt and the native QSA decode project through GEMM chains.
    pub(super) fn project_window<'s, 'ctx>(
        env: ChunkEnv<'_, 'ctx, '_>,
        (layer, kind): (LayerId, BoundLayerKind),
        chunk: &QwenChunkTxn<'_, '_>,
        attention: &'s [ChunkAttentionRow],
        (retain_gdn, (first, count)): (bool, (usize, usize)),
    ) -> Result<Vec<Vec<ProjectionRow<'s, 'ctx>>>> {
        if env.native_prompt() || Self::native_decode_qsa(env, kind) {
            // Literal prompt projections are native GEMM chains;
            // the scalar Q6 column program is not also executed.
            return Ok((0..count).map(|_| Vec::new()).collect());
        }
        let retain = env.micro_gr && retain_gdn && !env.verifying;
        let weights = PromptWeights::new(env.binding, env.dense);
        let columns = prepare_q6_layer_columns(weights, chunk, (layer, kind), attention, retain);
        chunk_diagnostic("q6-columns", Some(layer.get()), first, count, columns)
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn native_decode_qsa(env: ChunkEnv<'_, '_, '_>, kind: BoundLayerKind) -> bool {
        env.dense.has_native_qsa() && kind == BoundLayerKind::Qsa
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn native_decode_qsa(_env: ChunkEnv<'_, '_, '_>, _kind: BoundLayerKind) -> bool {
        false
    }

    /// The FFN rows of the window: through the retained GR bank on the micro path, row by row otherwise.
    /// `window.previous` holds the rows' previous residuals, which are released as the rows are consumed.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn prepare_window_ffn<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        target: (LayerId, BoundLayerKind),
        window: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
        rows: WindowRows<'s, 'm, 'ctx>,
        owners: WindowOwners<'_, 'ctx>,
    ) -> Result<WindowFfn<'driver>> {
        let ffn_rows = Self::reserve_ffn_rows(window.previous.len())?;
        let WindowOwners { bank, gdn_device } = owners;
        if let Some(bank) = bank {
            return Self::prepare_micro_window_ffn(env, target, window, rows, MicroOwners { bank, gdn_device });
        }
        Self::prepare_window_causal(env, target, window, rows, (gdn_device, ffn_rows))
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn prepare_window_ffn<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        target: (LayerId, BoundLayerKind),
        window: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
        rows: WindowRows<'s, 'm, 'ctx>,
        owners: WindowOwners<'_, 'ctx>,
    ) -> Result<WindowFfn<'driver>> {
        let ffn_rows = Self::reserve_ffn_rows(window.previous.len())?;
        Self::prepare_window_causal(env, target, window, rows, (owners.gdn_device, ffn_rows))
    }

    fn reserve_ffn_rows(count: usize) -> Result<Vec<ChunkFfnRow>> {
        let mut ffn_rows = Vec::new();
        ffn_rows.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
        Ok(ffn_rows)
    }

    /// The row-by-row path; the micro-GR policies never reach it.
    fn prepare_window_causal<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        target: (LayerId, BoundLayerKind),
        window: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
        rows: WindowRows<'s, 'm, 'ctx>,
        (gdn_device, mut ffn_rows): (&mut Option<GdnChunkDevice<'ctx>>, Vec<ChunkFfnRow>),
    ) -> Result<WindowFfn<'driver>> {
        if !env.micro_gr {
            let sink = CausalSink { device: gdn_device.as_mut(), ffn_rows: &mut ffn_rows };
            Self::prepare_causal_rows(env, target, window, rows, sink)?;
        }
        Ok((ffn_rows, None))
    }

    /// The micro path: the rows' previous residuals are released, then the retained GR bank completes the whole FFN.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn prepare_micro_window_ffn<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        window: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
        (attention, projected): WindowRows<'s, 'm, 'ctx>,
        owners: MicroOwners<'_, 'ctx>,
    ) -> Result<WindowFfn<'driver>> {
        for slot in window.previous.iter_mut() {
            let _ = slot.take();
        }
        let MicroOwners { bank, gdn_device } = owners;
        let micro_env =
            MicroEnv { binding: env.binding, cache: env.dense, layer, kind, native_prompt: env.native_prompt() };
        prepare_micro_ffn_rows(
            micro_env,
            &mut *window.chunk,
            (attention, projected),
            (bank, gdn_device.as_mut()),
            (&mut *window.moe_cache, &mut *window.cancelled),
        )
    }

    /// Per-row causal attention and FFN preparation: every row consumes only the rolling state through its position.
    fn prepare_causal_rows<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        target: (LayerId, BoundLayerKind),
        window: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
        (attention, projected): WindowRows<'s, 'm, 'ctx>,
        mut sink: CausalSink<'_, 'ctx>,
    ) -> Result<()> {
        for (local, previous_slot) in window.previous.iter_mut().enumerate() {
            let (index, ids) = Self::claim_causal_row(window.chunk, window.cancelled, (local, previous_slot))?;
            let row = CausalRow { index, ids, attention: &attention[local], projected: &mut projected[local] };
            let prepared = Self::prepare_causal_row(env, target, window.chunk, row, sink.device.as_deref_mut());
            let ffn_row = chunk_diagnostic("causal-attention-ffn", Some(target.0.get()), index, 1, prepared)?;
            sink.ffn_rows.push(ffn_row);
        }
        Ok(())
    }

    /// The global index and ids of the next window row; its previous residual is released.
    fn claim_causal_row(
        chunk: &QwenChunkTxn<'_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        (local, previous_slot): (usize, &mut Option<InjectedResidual>),
    ) -> Result<(usize, (TokenId, Position))> {
        let index = chunk.micro_row_index(local)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let ids = chunk.row_ids(index)?;
        let _ = previous_slot.take();
        Ok((index, ids))
    }

    /// One row: through the device GDN owner when the layer has one, through the host stages otherwise.
    fn prepare_causal_row<'s, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        row: CausalRow<'_, 's, 'ctx>,
        device: Option<&mut GdnChunkDevice<'ctx>>,
    ) -> Result<ChunkFfnRow> {
        let CausalRow { index, ids, attention, projected } = row;
        match device {
            Some(owner) => chunk.prepare_attention_ffn_device_gdn(index, layer, attention, |txn, residual, row| {
                let step =
                    DeviceGdnRow { device_row: DeviceChunkRow { owner, row }, projection: projected.first_mut() };
                Self::device_gdn_row(env, layer, ids, (txn, residual), step)
            }),
            None => chunk.prepare_attention_ffn(index, layer, attention, |txn, residual| {
                Self::host_row(env, (layer, kind), ids, (txn, residual), projected)
            }),
        }
    }

    /// The GDN step on the device owner, then the FFN read and the routed row.
    fn device_gdn_row<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        layer: LayerId,
        (token, pos): (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        row: DeviceGdnRow<'_, '_, 'ctx>,
    ) -> Result<(PreparedMoeRow, ChunkEdge)> {
        let (binding, dense) = (env.binding, env.dense);
        let layer_input = GdnLayerInput { binding, layer, input: residual.ready() };
        let step = GdnStage::step_chunk_selected(layer_input, row.device_row, txn, dense, row.projection);
        let attention = diagnose(ForwardPhase::Gdn, layer.get(), pos, step)?;
        attention.validate_origin(&binding.identity())?;
        attention.identity().validate(token, pos, layer)?;
        let (output, identity) = (attention.output(), attention.identity());
        let handoff = AttentionHandoff::new(residual, output, identity);
        let ffn = read_chunk_attention_ffn(binding, handoff, txn, dense, true)?;
        let routed = MoeRouteStage::route_from_ffn(binding, layer, ffn.ready(), txn, Some(dense));
        let route = diagnose(ForwardPhase::MoeRoute, layer.get(), pos, routed)?;
        let prepared = MoeExpertStage::prepare_chunk_row(binding, layer, ffn, route, txn)?;
        Ok((prepared, attention.into_edge()))
    }
}
