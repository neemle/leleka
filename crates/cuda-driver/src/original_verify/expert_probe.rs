//! Model-free device probe of the verify window's expert tier (feature `expert-tier-probe`; never a serving
//! path). One layer group of the window's `post` phase runs eagerly on a real verifier bank, with the very
//! launches the recorded graph makes (`moe` planners and the bank's own flag/plan/row kernels) and the very
//! host protocol `OriginalVerifier::run` follows around the pool callback:
//!
//! ```text
//! compute: quantize_expert_input | wait A | plan copy | VRAM groups | wait B | PCIe groups | wait M
//!          | copy cpu rows (only the CPU's) | hit add
//! host   : pool(rows, sink, copy)  [publishes the GPU plan (A), stages PCIe (B), writes its CPU rows]
//!          | empty plan unless published | M
//! ```
//!
//! The result is the group's `parts` rows (`rows * k * n` floats): what `combine` would weight. A runtime test
//! proves placement, the hit/miss split and the GPU-vs-CPU rounding bound with synthetic blobs and the real CPU pool.
use super::kernels::ArenaMap;
use super::moe::{self, MoeKnobs, OriginalVerifyExpertFormats};
use super::window_plan::PlanLayout;
use super::window_record::{ExpertTier, Rows};
use super::{
    Arg, Command, Context, Error, MappedAllocation, MappedRouteOperands, OriginalVerifyBank, OriginalVerifyCpuRows,
    OriginalVerifyCpuSink, OriginalVerifyGeometry, Physical, Result, RouteRowSpan, combine, command, handle, kernels,
};
use crate::{OriginalGpuStream, OriginalStreamKind};

mod probe_geometry;
pub use probe_geometry::expert_probe_geometry;

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod weight_file_kernels_gpu;

struct ProbeArena<'p, 'ctx>(&'p Physical<'ctx>);
impl ArenaMap for ProbeArena<'_, '_> {
    fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        self.0.span(name, offset, bytes)
    }
}

/// A verifier bank, its two streams and the window's MoE modules, for eager single-group runs.
pub struct OriginalExpertTierProbe<'ctx> {
    bank: Option<OriginalVerifyBank<'ctx>>,
    compute: Option<OriginalGpuStream<'ctx>>,
    copy: Option<OriginalGpuStream<'ctx>>,
    formats: OriginalVerifyExpertFormats,
}

impl<'ctx> Context<'ctx> {
    pub fn original_expert_tier_probe(
        &'ctx self,
        max_t: usize,
        max_expert_blob: usize,
        formats: OriginalVerifyExpertFormats,
    ) -> Result<OriginalExpertTierProbe<'ctx>> {
        self.expert_tier_probe_over(expert_probe_geometry(max_t, max_expert_blob), formats)
    }

    /// The probe over a window of `geometry`.
    fn expert_tier_probe_over(
        &'ctx self,
        geometry: OriginalVerifyGeometry,
        formats: OriginalVerifyExpertFormats,
    ) -> Result<OriginalExpertTierProbe<'ctx>> {
        let bank = self.original_verify_bank(geometry)?;
        let mut probe = OriginalExpertTierProbe { bank: Some(bank), compute: None, copy: None, formats };
        let opened = (|| {
            let mut assets = moe::assets();
            assets.extend(moe::trellis_assets(&probe.formats));
            probe.bank()?.physical.ensure_window_assets(&assets)?;
            probe.copy = Some(self.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
            probe.compute = Some(self.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
            Ok(())
        })();
        match opened {
            Ok(()) => Ok(probe),
            Err(primary) => combine(Err(primary), probe.close_inner()),
        }
    }
}

impl<'ctx> OriginalExpertTierProbe<'ctx> {
    fn bank(&self) -> Result<&OriginalVerifyBank<'ctx>> {
        self.bank.as_ref().ok_or(Error::ContextPoisoned)
    }
    fn launch_window(&mut self, launches: Vec<kernels::Launch>) -> Result<()> {
        let physical = self.bank()?.physical.clone();
        let modules = physical.window.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let compute = self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
        for launch in launches {
            let mut command = launch.command()?;
            let module = modules
                .iter()
                .find(|(n, _, _)| *n == launch.asset.key())
                .ok_or(Error::InvalidDriverValue(launch.asset.unsealed))?;
            compute.with_enqueue(|h| module.1.launch(h, &mut command))?;
        }
        Ok(())
    }
    fn bank_and_copy(&mut self) -> Result<(&mut OriginalVerifyBank<'ctx>, &mut OriginalGpuStream<'ctx>)> {
        let bank = self.bank.as_mut().ok_or(Error::ContextPoisoned)?;
        let copy = self.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        Ok((bank, copy))
    }
    fn launch_bank(&mut self, mut commands: Vec<Command>) -> Result<()> {
        let physical = self.bank()?.physical.clone();
        let module = physical.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let compute = self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
        for command in &mut commands {
            compute.with_enqueue(|h| module.launch(h, command))?;
        }
        Ok(())
    }
    fn write_mapped(&self, index: usize, offset: usize, bytes: &[u8]) -> Result<()> {
        let physical = &self.bank()?.physical;
        let mut slot = physical.mapped[index].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        slot.as_mut().ok_or(Error::ContextPoisoned)?.write(offset, bytes)
    }
    fn flag(&self, index: usize, value: u32) -> Result<()> {
        let physical = &self.bank()?.physical;
        let mut slot = physical.mapped[index].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        slot.as_mut().ok_or(Error::ContextPoisoned)?.publish_u32(0, value)
    }
    fn arena_handle(&self, name: &str, offset: usize, bytes: usize) -> Result<crate::ffi::BufferHandle> {
        let physical = &self.bank()?.physical;
        let span = physical.layout.span(name)?;
        if offset.checked_add(bytes).is_none_or(|end| end > span.bytes) {
            return Err(Error::InvalidSize);
        }
        let arena = physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        handle(arena)?.checked_subspan(arena.len(), span.offset + offset, bytes)
    }

    /// Run one window group of `rows = ids.len() / k` rows (group 0, layer `layer`): `activation` is the FFN
    /// input `mixed` (`rows * n`), `ids` the router's top-k per row. `pool` is called exactly like the
    /// verifier's pool callback (its rows, the sink, the copy stream). Returns the group's `parts`.
    pub fn run_group(
        &mut self,
        layer: usize,
        activation: &[f32],
        ids: &[i32],
        pool: impl FnOnce(
            OriginalVerifyCpuRows<'_>,
            &mut OriginalVerifyCpuSink<'_, 'ctx>,
            &mut OriginalGpuStream<'ctx>,
        ) -> Result<()>,
    ) -> Result<Vec<f32>> {
        let g = self.bank()?.geometry();
        let rows = check_group_request(&g, layer, activation, ids)?;
        let context = self.bank()?.physical.context;
        let ring = 1u32;
        self.stage_group(context, rows, activation, ids)?;
        // compute side, in the recorded order of `post`
        let plans = self.group_plans(&g, layer, Rows { begin: 0, end: rows, group: 0 })?;
        let physical = self.bank()?.physical.clone();
        let commands = group_commands(&physical, &g, rows)?;
        let enqueued = self.enqueue_group(&physical, plans, commands, ring);
        // host side: the pool callback, then the run loop's empty plan and M
        let served = enqueued.and_then(|()| self.serve_pool(&physical, (layer, rows, ring), pool));
        let finished = served.and_then(|()| self.finish_group(&physical, context, rows, ring));
        if finished.is_err() {
            self.abort_group();
        }
        finished
    }
    /// The doorbell's publication and the device FFN input, then known `parts` / `hit_out` contents.
    fn stage_group(&self, context: &Context<'_>, rows: usize, activation: &[f32], ids: &[i32]) -> Result<()> {
        let k = self.bank()?.geometry().k;
        for flag in 9..=12 {
            self.flag(flag, 0)?;
        }
        self.write_mapped(6, 0, &f32_bytes(activation))?;
        self.write_mapped(7, 0, &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        self.write_mapped(8, 0, &f32_bytes(&vec![1.0 / k as f32; rows * k]))?;
        self.seed_group_buffers(context, rows, activation)
    }
    fn seed_group_buffers(&self, context: &Context<'_>, rows: usize, activation: &[f32]) -> Result<()> {
        let g = self.bank()?.geometry();
        let mixed = self.arena_handle("mixed", 0, rows * g.n * 4)?;
        let guard = context.enter()?;
        let copy = context.driver.api.copy_from(mixed, &f32_bytes(activation));
        combine(copy, guard.finish())?;
        // parts / hit_out start from a known state, as a reused window would not guarantee
        for name in ["parts", "hit_out"] {
            let h = self.arena_handle(name, 0, rows * g.k * g.n * 4)?;
            let guard = context.enter()?;
            let z = context.driver.api.zero(h.qwen_address(), rows * g.k * g.n * 4);
            combine(z, guard.finish())?;
        }
        Ok(())
    }
    fn group_plans(&self, g: &OriginalVerifyGeometry, layer: usize, group: Rows) -> Result<GroupPlans> {
        let knobs = MoeKnobs::mode17();
        let arena = ProbeArena(&self.bank()?.physical);
        Ok(GroupPlans {
            quantize: moe::plan_quantize_expert_input(&arena, g, &knobs, group)?,
            vram: moe::plan_expert_groups(
                &arena,
                g,
                &knobs,
                &self.formats,
                moe::ExpertGroupSite { layer, rows: group, tier: ExpertTier::Vram, down_sub16: false },
            )?,
            pcie: moe::plan_expert_groups(
                &arena,
                g,
                &knobs,
                &self.formats,
                moe::ExpertGroupSite { layer, rows: group, tier: ExpertTier::Pcie, down_sub16: false },
            )?,
            hit_add: moe::plan_hit_add(&arena, g, group)?,
        })
    }
    /// quantize_expert_input | wait A | plan copy | VRAM groups | wait B | PCIe groups | wait M | copy cpu rows | hit
    /// add
    fn enqueue_group(
        &mut self,
        physical: &Physical<'ctx>,
        plans: GroupPlans,
        (plan_copy, copy_rows): (Command, Command),
        ring: u32,
    ) -> Result<()> {
        self.launch_window(plans.quantize)?;
        self.launch_bank(vec![wait_command(physical, 11, ring)?, plan_copy])?;
        self.launch_window(plans.vram)?;
        self.launch_bank(vec![wait_command(physical, 12, ring)?])?;
        self.launch_window(plans.pcie)?;
        self.launch_bank(vec![wait_command(physical, 10, ring)?, copy_rows])?;
        self.launch_window(plans.hit_add)
    }
    /// The pool callback over the group's mapped rows, with the sink and the copy stream.
    fn serve_pool(
        &mut self,
        physical: &Physical<'ctx>,
        (layer, rows, ring): (usize, usize, u32),
        pool: impl FnOnce(
            OriginalVerifyCpuRows<'_>,
            &mut OriginalVerifyCpuSink<'_, 'ctx>,
            &mut OriginalGpuStream<'ctx>,
        ) -> Result<()>,
    ) -> Result<()> {
        let g = &physical.layout.geometry;
        let (bank, copy) = self.bank_and_copy()?;
        let (x, ids_m, w) = mapped_rows(physical)?;
        MappedAllocation::with_cpu_rows(
            MappedRouteOperands {
                activation: x.as_ref().ok_or(Error::ContextPoisoned)?,
                ids: ids_m.as_ref().ok_or(Error::ContextPoisoned)?,
                weights: w.as_ref().ok_or(Error::ContextPoisoned)?,
            },
            RouteRowSpan { first: 0, rows, hidden_width: g.n, top_k: g.k },
            |activation, ids, route_weights| {
                pool(
                    OriginalVerifyCpuRows { layer, group: 0, first_row: 0, activation, ids, route_weights },
                    &mut OriginalVerifyCpuSink { bank, first: 0, rows, layer, group: 0, groups: 1, ring },
                    copy,
                )
            },
        )
    }
    /// The run loop's empty plan unless published, M, the drains, then the group's `parts` rows.
    fn finish_group(
        &mut self,
        physical: &Physical<'ctx>,
        context: &Context<'_>,
        rows: usize,
        ring: u32,
    ) -> Result<Vec<f32>> {
        let a = published_ring(physical)?;
        if a != ring {
            self.bank.as_mut().ok_or(Error::ContextPoisoned)?.publish_empty_plan(0, ring)?;
        }
        self.flag(10, ring)?;
        self.drain_streams()?;
        self.bank.as_mut().ok_or(Error::ContextPoisoned)?.release_pcie_sources();
        self.read_parts(context, rows)
    }
    fn drain_streams(&self) -> Result<()> {
        self.compute.as_ref().ok_or(Error::ContextPoisoned)?.synchronize()?;
        self.copy.as_ref().ok_or(Error::ContextPoisoned)?.synchronize()?;
        Ok(())
    }
    fn read_parts(&self, context: &Context<'_>, rows: usize) -> Result<Vec<f32>> {
        let g = self.bank()?.geometry();
        let parts = self.arena_handle("parts", 0, rows * g.k * g.n * 4)?;
        let mut bytes = vec![0u8; rows * g.k * g.n * 4];
        let guard = context.enter()?;
        let read = context.driver.api.copy_to(parts, &mut bytes);
        combine(read, guard.finish())?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap_or([0; 4]))).collect())
    }
    /// No spin kernel may outlive a failed probe: raise every flag and drain both streams.
    fn abort_group(&mut self) {
        let _ = self.bank.as_mut().map(OriginalVerifyBank::release_gpu_waits);
        let _ = self.compute.as_ref().map(OriginalGpuStream::synchronize);
        let _ = self.copy.as_ref().map(OriginalGpuStream::synchronize);
    }
    fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        for stream in [self.compute.take(), self.copy.take()].into_iter().flatten() {
            result = combine(result, stream.close());
        }
        if let Some(bank) = self.bank.take() {
            result = combine(result, bank.close());
        }
        result
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
impl Drop for OriginalExpertTierProbe<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// The group's row count after the shape checks.
fn check_group_request(g: &OriginalVerifyGeometry, layer: usize, activation: &[f32], ids: &[i32]) -> Result<usize> {
    let (n, k) = (g.n, g.k);
    let rows = ids.len() / k;
    if rows == 0 || rows > g.max_t || ids.len() != rows * k || activation.len() != rows * n || layer >= g.layers {
        return Err(Error::InvalidQwenShape);
    }
    Ok(rows)
}

type MappedRef<'a> = std::cell::Ref<'a, Option<MappedAllocation>>;

/// The mapped activation, route id and route weight rows of a group, borrowed for the pool callback.
fn mapped_rows<'a>(physical: &'a Physical<'_>) -> Result<(MappedRef<'a>, MappedRef<'a>, MappedRef<'a>)> {
    let x = physical.mapped[6].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
    let ids = physical.mapped[7].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
    let w = physical.mapped[8].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
    Ok((x, ids, w))
}

/// The ring number the mapped plan staging last published.
fn published_ring(physical: &Physical<'_>) -> Result<u32> {
    physical.mapped[11]
        .try_borrow()
        .map_err(|_| Error::InvalidQwenShape)?
        .as_ref()
        .ok_or(Error::ContextPoisoned)?
        .read_u32(0)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The launches of the four phases of one group.
struct GroupPlans {
    quantize: Vec<kernels::Launch>,
    vram: Vec<kernels::Launch>,
    pcie: Vec<kernels::Launch>,
    hit_add: Vec<kernels::Launch>,
}

fn wait_command(physical: &Physical<'_>, index: usize, ring: u32) -> Result<Command> {
    command(
        "verify_wait_flag_ge_kernel",
        [1, 1, 1],
        [1, 1, 1],
        vec![Arg::Address(physical.mapped_address(index, 0, 4)?), Arg::I32(ring as i32)],
    )
}

/// The plan copy and the CPU rows copy of a group of `rows` rows.
fn group_commands(physical: &Physical<'_>, g: &OriginalVerifyGeometry, rows: usize) -> Result<(Command, Command)> {
    let (n, k) = (g.n, g.k);
    let layout = PlanLayout::new(g.max_t * k);
    let plan_copy = command(
        "verify_copy_i32_from_mapped_kernel",
        [1, 1, 1],
        [128, 1, 1],
        vec![
            Arg::Address(physical.span("plan", 0, layout.words * 4)?),
            Arg::Address(physical.mapped_address(14, 0, layout.words * 4)?),
            Arg::I32(layout.words as i32),
        ],
    )?;
    let plan_word = |word: usize| physical.span("plan", word * 4, 4);
    let copy_rows = command(
        "verify_copy_rows_from_mapped_kernel",
        [(rows * k) as u32, 1, 1],
        [128, 1, 1],
        vec![
            Arg::Address(physical.span("parts", 0, rows * k * n * 4)?),
            Arg::Address(physical.mapped_address(13, 0, rows * k * n * 4)?),
            Arg::I64((n / 4) as i64),
            Arg::Address(plan_word(layout.dst)?),
            Arg::Address(plan_word(layout.counts + 1)?),
        ],
    )?;
    Ok((plan_copy, copy_rows))
}
