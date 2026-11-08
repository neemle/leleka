//! STRA-338 size: one layer of the prefill chunk, its GDN device owner and its windows.

use super::window_experts::ExpertRun;
use super::window_ffn::WindowOwners;
#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::gdn::chunk_device::GdnChunkDevice;
use crate::qwen_forward::moe_expert::ChunkFfnLayer;
use crate::qwen_forward::session::chunk::{ChunkFfnRow, ChunkMicroWindow};

impl QwenForward {
    /// Every layer of the binding in order. Returns true when a test boundary deliberately stops the chunk unfinished.
    pub(super) fn run_prefill_layers<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        plan: &GdnPlan<'ctx>,
        layer_bound: Dimension,
        run: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
    ) -> Result<bool> {
        for descriptor in env.binding.ordered_layers() {
            let layer = LayerId::new(u64::from(descriptor.index()), layer_bound)?;
            let target = (layer, descriptor.kind());
            if Self::run_prefill_layer(env, plan, target, run)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Genuine outer-layer/inner-row order. At a causal layer each row consumes only the rolling state through its own
    /// position. Returns true when a test boundary deliberately stops the chunk unfinished after the layer.
    fn run_prefill_layer<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        plan: &GdnPlan<'ctx>,
        (layer, kind): (LayerId, BoundLayerKind),
        run: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
    ) -> Result<bool> {
        let mut gdn_device = Self::open_gdn_device(env, plan, (layer, kind), &mut *run.chunk, &mut *run.moe_cache)?;
        // Complete all actual outer rows of this layer, releasing each
        // bounded window before the next. Kernel geometry remains<=64.
        let stride = Self::window_stride(env, run.chunk.len());
        for first in (0..run.chunk.len()).step_by(stride) {
            let window = if env.windowed { Some(run.chunk.open_micro_window(layer)?) } else { None };
            let target = (layer, kind);
            Self::run_window(env, target, run, &mut gdn_device, (first, window))?;
        }
        // The last real micro capability has closed and all actual FFN
        // rows completed. Only now materialize/adopt the canonical boundary.
        if let Some(owner) = gdn_device.take() {
            run.chunk.finish_gdn_chunk(owner, env.binding, env.dense)?;
        }
        Self::stop_after_layer(env, layer, &mut *run.chunk, &*run.previous)
    }

    /// A test boundary can stop the chunk unfinished after the first layer; production chunks never stop here.
    #[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn stop_after_layer(
        _env: ChunkEnv<'_, '_, '_>,
        _layer: LayerId,
        _chunk: &mut QwenChunkTxn<'_, '_>,
        _previous: &[Option<InjectedResidual>],
    ) -> Result<bool> {
        Ok(false)
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn stop_after_layer(
        env: ChunkEnv<'_, '_, '_>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, '_>,
        previous: &[Option<InjectedResidual>],
    ) -> Result<bool> {
        if matches!(env.boundary, Some(window_numeric::BoundaryPlan::FirstLayer)) && layer.get() == 0 {
            chunk.test_observe_first_layer(previous)?;
            return Ok(true);
        }
        Ok(false)
    }

    #[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn window_stride(env: ChunkEnv<'_, '_, '_>, rows: usize) -> usize {
        if env.windowed { 64 } else { rows }
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn window_stride(env: ChunkEnv<'_, '_, '_>, rows: usize) -> usize {
        let stride = if env.windowed { 64 } else { rows };
        if matches!(env.boundary, Some(window_numeric::BoundaryPlan::FullMicro2)) { 2 } else { stride }
    }

    /// The device GDN owner of a GDN layer: the verification one, or the recurrence one of the windowed native prompt.
    fn open_gdn_device<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        plan: &GdnPlan<'ctx>,
        (layer, kind): (LayerId, BoundLayerKind),
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
    ) -> Result<Option<GdnChunkDevice<'ctx>>> {
        if kind != BoundLayerKind::Gdn {
            return Ok(None);
        }
        if let (Some(context), Some(lease)) = (plan.verification, plan.lease.as_ref()) {
            let start = chunk.begin_gdn_chunk(layer)?;
            let owner = GdnChunkDevice::new_verification(env.binding, context, env.dense, start, lease.clone())?;
            return Ok(Some(owner));
        }
        match plan.recurrence {
            Some(context) => Self::open_recurrence_gdn(env, context, layer, chunk, moe_cache).map(Some),
            None => Ok(None),
        }
    }

    fn open_recurrence_gdn<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        context: &'ctx Context<'ctx>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
    ) -> Result<GdnChunkDevice<'ctx>> {
        // Both actual state owners/status coexist with the eager
        // prompt bank. No scalar four-input chain is loaned here.
        // Recheck after every intervening routed cache growth.
        let live_gdn = crate::qwen_forward::gdn::chunk_device::CHUNK_DEVICE_CHARGE;
        moe_cache.reserve_mmq_transient(env.binding, context, live_gdn)?;
        let start = chunk.begin_gdn_chunk(layer)?;
        #[cfg_attr(
            not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")),
            allow(unused_mut)
        )]
        let mut owner = GdnChunkDevice::new(env.binding, context, env.dense, start)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if env.micro_gr && !env.native_prompt() && env.dense.has_gdn_qk_workspace() {
            owner.enable_row_queue()?;
        }
        Ok(owner)
    }

    /// One bounded window of the layer: attention, FFN rows, experts and the batched FFN injection.
    fn run_window<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        run: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
        gdn_device: &mut Option<GdnChunkDevice<'ctx>>,
        (first, window): (usize, Option<ChunkMicroWindow>),
    ) -> Result<()> {
        let count = run.chunk.micro_len()?;
        let end = first.checked_add(count).ok_or(Error::Overflow)?;
        if end > run.chunk.len() || run.chunk.micro_row_index(0)? != first {
            return Err(Error::IdentityMismatch);
        }
        let target = (layer, kind);
        let rows = Self::prepare_window_rows(env, target, run, gdn_device, (first, end))?;
        Self::finish_window(env, layer, &mut run.window(first, end), (rows, first))?;
        // All temporaries/projection borrows were consumed or dropped.
        // Consuming this actual capability is the sole window transition.
        if let Some(window) = window {
            run.chunk.close_micro_window(window)?;
        }
        Ok(())
    }

    /// The experts of the window and the batched FFN injection that completes its layer rows.
    fn finish_window<'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        layer: LayerId,
        window: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
        ((ffn_rows, mut native_moe), first): ((Vec<ChunkFfnRow>, Option<NativeMoe<'driver>>), usize),
    ) -> Result<()> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        Self::test_layer0_stop(env, layer, &ffn_rows, window.chunk, window.moe_cache)?;
        let count = window.previous.len();
        let ffn = ChunkFfnLayer { binding: env.binding, layer, rows: &ffn_rows };
        let mut experts_run = ExpertRun {
            moe_cache: &mut *window.moe_cache,
            cancelled: &mut *window.cancelled,
            native_moe: &mut native_moe,
        };
        let experts = Self::run_window_experts(env, ffn, window.chunk, &mut experts_run, (first, count))?;
        let (chunk, previous, cancelled) = (&mut *window.chunk, &mut *window.previous, &mut *window.cancelled);
        Self::inject_window_ffn(env, layer, chunk, previous, cancelled, (ffn_rows, experts), first)
    }

    /// The attention reads, projected columns and prepared FFN rows of the window rows `first..end`.
    fn prepare_window_rows<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        run: &mut ChunkRun<'_, '_, 'driver, impl FnMut() -> bool>,
        gdn_device: &mut Option<GdnChunkDevice<'ctx>>,
        (first, end): (usize, usize),
    ) -> Result<(Vec<ChunkFfnRow>, Option<NativeMoe<'driver>>)> {
        let (chunk, previous, moe_cache) = (&mut *run.chunk, &*run.previous, &mut *run.moe_cache);
        let (attention, bank) =
            Self::read_window_attention(env, layer, chunk, previous, moe_cache, &mut *run.cancelled, (first, end))?;
        let retain_gdn = gdn_device.is_some();
        let mut projected =
            Self::project_window(env, (layer, kind), run.chunk, &attention, (retain_gdn, (first, end - first)))?;
        let rows = (attention.as_slice(), projected.as_mut_slice());
        let owners = WindowOwners { bank, gdn_device };
        let prepared = Self::prepare_window_ffn(env, (layer, kind), &mut run.window(first, end), rows, owners)?;
        drop(projected);
        drop(attention);
        Ok(prepared)
    }
}
