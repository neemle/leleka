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

impl QwenForward {
    /// The scalar Q6 columns of the window; the native prompt and the native QSA decode project through GEMM chains.
    pub(super) fn project_window<'s, 'ctx>(
        env: ChunkEnv<'_, 'ctx, '_>,
        (layer, kind): (LayerId, BoundLayerKind),
        chunk: &QwenChunkTxn<'_, '_>,
        attention: &'s [ChunkAttentionRow],
        (retain_gdn, (first, count)): (bool, (usize, usize)),
    ) -> Result<Vec<Vec<ProjectionRow<'s, 'ctx>>>> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let native_decode_qsa = env.dense.has_native_qsa() && kind == BoundLayerKind::Qsa;
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let native_decode_qsa = false;
        if env.native_prompt() || native_decode_qsa {
            // Literal prompt projections are native GEMM chains;
            // the scalar Q6 column program is not also executed.
            return Ok((0..count).map(|_| Vec::new()).collect());
        }
        chunk_diagnostic(
            "q6-columns",
            Some(layer.get()),
            first,
            count,
            prepare_q6_layer_columns(
                env.binding,
                env.dense,
                chunk,
                layer,
                kind,
                attention,
                env.micro_gr && retain_gdn && !env.verifying,
            ),
        )
    }

    /// The FFN rows of the window: through the retained GR bank on the micro path, row by row otherwise.
    /// `window_previous` holds the rows' previous residuals, which are released as the rows are consumed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_window_ffn<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        target: (LayerId, BoundLayerKind),
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        window_previous: &mut [Option<InjectedResidual>],
        rows: WindowRows<'s, 'm, 'ctx>,
        #[cfg_attr(
            not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")),
            allow(unused_variables)
        )]
        bank: Option<MicroBank<'ctx>>,
        #[cfg_attr(
            not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")),
            allow(unused_variables)
        )]
        (gdn_device, moe_cache): (&mut Option<GdnChunkDevice<'ctx>>, &mut MoeWeightCache<'driver>),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<ChunkFfnRow>, Option<NativeMoe<'driver>>)> {
        let mut ffn_rows = Vec::new();
        ffn_rows.try_reserve_exact(window_previous.len()).map_err(|_| Error::InputAllocation)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(bank) = bank {
            let owners = (gdn_device, moe_cache);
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
    ) -> Result<(Vec<ChunkFfnRow>, Option<NativeMoe<'driver>>)> {
        for slot in window_previous.iter_mut() {
            let _ = slot.take();
        }
        prepare_micro_ffn_rows(
            env.binding,
            layer,
            kind,
            chunk,
            attention,
            projected,
            bank,
            gdn_device.as_mut(),
            env.dense,
            moe_cache,
            env.native_prompt(),
            cancelled,
        )
    }

    /// Per-row causal attention and FFN preparation: every row consumes only the rolling state through its position.
    #[allow(clippy::too_many_arguments)]
    fn prepare_causal_rows<'s, 'm, 'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        window_previous: &mut [Option<InjectedResidual>],
        (attention, projected): WindowRows<'s, 'm, 'ctx>,
        mut device: Option<&mut GdnChunkDevice<'ctx>>,
        cancelled: &mut impl FnMut() -> bool,
        ffn_rows: &mut Vec<ChunkFfnRow>,
    ) -> Result<()> {
        for (local, previous_slot) in window_previous.iter_mut().enumerate() {
            let index = chunk.micro_row_index(local)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let ids = chunk.row_ids(index)?;
            let _ = previous_slot.take();
            let prepared = chunk_diagnostic(
                "causal-attention-ffn",
                Some(layer.get()),
                index,
                1,
                Self::prepare_causal_row(
                    env,
                    (layer, kind),
                    chunk,
                    (index, ids),
                    (&attention[local], &mut projected[local]),
                    device.as_deref_mut(),
                ),
            )?;
            ffn_rows.push(prepared);
        }
        Ok(())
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
        let binding = env.binding;
        let attention = diagnose(
            ForwardPhase::Gdn,
            layer.get(),
            pos,
            GdnStage::step_chunk_selected(binding, layer, residual.ready(), txn, env.dense, owner, row, projection),
        )?;
        attention.validate_origin(&binding.identity())?;
        attention.identity().validate(token, pos, layer)?;
        let ffn = read_chunk_attention_ffn(
            binding,
            residual,
            attention.output(),
            attention.identity(),
            txn,
            env.dense,
            true,
        )?;
        let route = diagnose(
            ForwardPhase::MoeRoute,
            layer.get(),
            pos,
            MoeRouteStage::route_from_ffn(binding, layer, ffn.ready(), txn, Some(env.dense)),
        )?;
        let prepared = MoeExpertStage::prepare_chunk_row(binding, layer, ffn, route, txn)?;
        Ok((prepared, attention.into_edge()))
    }
}
