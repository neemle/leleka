//! STRA-338 size: the projected columns and the prepared FFN rows of one window of a prefill layer.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::gdn::chunk_device::{ChunkEdge, GdnChunkDevice};
use crate::qwen_forward::gr::DetachedGrRead;
use crate::qwen_forward::moe_expert::PreparedMoeRow;
use crate::qwen_forward::q6_attention_columns::ProjectionRow;
use crate::qwen_forward::session::chunk::{ChunkAttentionRow, ChunkFfnRow, GdnChunkRow};

/// The attention rows of a window and the projections computed for them.
type WindowRows<'s, 'm, 'ctx> = (&'s [ChunkAttentionRow], &'m mut [Vec<ProjectionRow<'s, 'ctx>>]);

/// The retained GR bank of the micro path and the owners its FFN rows are completed with.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type MicroOwners<'a, 'ctx, 'driver> =
    (MicroBank<'ctx>, (&'a mut Option<GdnChunkDevice<'ctx>>, &'a mut MoeWeightCache<'driver>));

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
        let columns = prepare_q6_layer_columns(env.binding, env.dense, chunk, layer, kind, attention, retain);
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
    /// `window_previous` holds the rows' previous residuals, which are released as the rows are consumed.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn prepare_window_ffn<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        target: (LayerId, BoundLayerKind),
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        window_previous: &mut [Option<InjectedResidual>],
        rows: WindowRows<'s, 'm, 'ctx>,
        bank: Option<MicroBank<'ctx>>,
        owners: (&mut Option<GdnChunkDevice<'ctx>>, &mut MoeWeightCache<'driver>),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<WindowFfn<'driver>> {
        let ffn_rows = Self::reserve_ffn_rows(window_previous.len())?;
        if let Some(bank) = bank {
            return Self::prepare_micro_window_ffn(
                env,
                target,
                chunk,
                window_previous,
                rows,
                (bank, owners),
                cancelled,
            );
        }
        Self::prepare_window_causal(env, target, chunk, window_previous, rows, (owners.0, ffn_rows), cancelled)
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn prepare_window_ffn<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        target: (LayerId, BoundLayerKind),
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        window_previous: &mut [Option<InjectedResidual>],
        rows: WindowRows<'s, 'm, 'ctx>,
        _bank: Option<MicroBank<'ctx>>,
        owners: (&mut Option<GdnChunkDevice<'ctx>>, &mut MoeWeightCache<'driver>),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<WindowFfn<'driver>> {
        let ffn_rows = Self::reserve_ffn_rows(window_previous.len())?;
        Self::prepare_window_causal(env, target, chunk, window_previous, rows, (owners.0, ffn_rows), cancelled)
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
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        window_previous: &mut [Option<InjectedResidual>],
        rows: WindowRows<'s, 'm, 'ctx>,
        (gdn_device, mut ffn_rows): (&mut Option<GdnChunkDevice<'ctx>>, Vec<ChunkFfnRow>),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<WindowFfn<'driver>> {
        if !env.micro_gr {
            let device = gdn_device.as_mut();
            Self::prepare_causal_rows(env, target, chunk, window_previous, rows, device, cancelled, &mut ffn_rows)?;
        }
        Ok((ffn_rows, None))
    }

    /// The micro path: the rows' previous residuals are released, then the retained GR bank completes the whole FFN.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn prepare_micro_window_ffn<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        window_previous: &mut [Option<InjectedResidual>],
        (attention, projected): WindowRows<'s, 'm, 'ctx>,
        (bank, (gdn_device, moe_cache)): MicroOwners<'_, 'ctx, 'driver>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<WindowFfn<'driver>> {
        for slot in window_previous.iter_mut() {
            let _ = slot.take();
        }
        prepare_micro_ffn_rows(
            (env.binding, layer, kind),
            chunk,
            (attention, projected),
            (bank, gdn_device.as_mut()),
            (env.dense, moe_cache),
            (env.native_prompt(), cancelled),
        )
    }

    /// Per-row causal attention and FFN preparation: every row consumes only the rolling state through its position.
    #[allow(clippy::too_many_arguments)]
    fn prepare_causal_rows<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        target: (LayerId, BoundLayerKind),
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        window_previous: &mut [Option<InjectedResidual>],
        (attention, projected): WindowRows<'s, 'm, 'ctx>,
        mut device: Option<&mut GdnChunkDevice<'ctx>>,
        cancelled: &mut impl FnMut() -> bool,
        ffn_rows: &mut Vec<ChunkFfnRow>,
    ) -> Result<()> {
        for (local, previous_slot) in window_previous.iter_mut().enumerate() {
            let (index, ids) = Self::claim_causal_row(chunk, cancelled, (local, previous_slot))?;
            let row = (&attention[local], &mut projected[local]);
            let prepared = Self::prepare_causal_row(env, target, chunk, (index, ids), row, device.as_deref_mut());
            ffn_rows.push(chunk_diagnostic("causal-attention-ffn", Some(target.0.get()), index, 1, prepared)?);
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
        (index, ids): (usize, (TokenId, Position)),
        (attention, projected): (&ChunkAttentionRow, &mut Vec<ProjectionRow<'s, 'ctx>>),
        device: Option<&mut GdnChunkDevice<'ctx>>,
    ) -> Result<ChunkFfnRow> {
        match device {
            Some(owner) => chunk.prepare_attention_ffn_device_gdn(index, layer, attention, |txn, residual, row| {
                Self::device_gdn_row(env, layer, ids, (txn, residual), (row, owner), projected.first_mut())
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
        (row, owner): (GdnChunkRow, &mut GdnChunkDevice<'ctx>),
        projection: Option<&mut ProjectionRow<'_, 'ctx>>,
    ) -> Result<(PreparedMoeRow, ChunkEdge)> {
        let (binding, dense) = (env.binding, env.dense);
        let step = GdnStage::step_chunk_selected(binding, layer, residual.ready(), txn, dense, owner, row, projection);
        let attention = diagnose(ForwardPhase::Gdn, layer.get(), pos, step)?;
        attention.validate_origin(&binding.identity())?;
        attention.identity().validate(token, pos, layer)?;
        let (output, identity) = (attention.output(), attention.identity());
        let ffn = read_chunk_attention_ffn(binding, residual, output, identity, txn, dense, true)?;
        let routed = MoeRouteStage::route_from_ffn(binding, layer, ffn.ready(), txn, Some(dense));
        let route = diagnose(ForwardPhase::MoeRoute, layer.get(), pos, routed)?;
        let prepared = MoeExpertStage::prepare_chunk_row(binding, layer, ffn, route, txn)?;
        Ok((prepared, attention.into_edge()))
    }
}
