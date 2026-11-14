//! The uploaded rows of one chunk and their ungrouped/grouped execution (STRA-338 size: extract-method only).

use super::direct_packets_fns::PacketRun;
use super::finish_shared_with::RowTail;
use super::{
    ActualDown, ChunkFfnRow, Context, DownOrigin, DownScope, Error, ExpertGroup, ExpertReady, K, ModelBinding,
    MoeExpertSelection, MoeWeightCache, PackedDown, Pair, QwenChunkTxn, Rc, Result, RoutedGateUpQ8, Stage, StepCuda,
    TransportBuffer, adaptive, execute_cuda_cached, finish_shared, grouped_pairs, project_group, prompt_finish,
    use_direct_packets, uses_adaptive,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::{LoadedArms, direct_gpu};

/// The uploaded rows of one chunk: activations and Q8 owners all alive for the whole execution.
pub(super) struct BoundRows<'a, 'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) activations: &'a [TransportBuffer<'ctx>],
    pub(super) prepared: &'a [RoutedGateUpQ8<'a>],
    /// Whether the rows run as sorted expert groups instead of row by row.
    pub(super) grouped: bool,
}

/// The inputs only the direct-packet path consumes: the sealed chunk transaction its packets are validated
/// against (absent on the ordinary path) and the optional native prompt finish.
pub(super) struct DirectPacketInputs<'a, 'session, 'ctx, 'dense> {
    pub(super) actual: Option<&'a QwenChunkTxn<'session, 'ctx>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) native: Option<prompt_finish::NativePromptFinish<'a, 'ctx, 'dense>>,
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) marker: std::marker::PhantomData<&'dense ()>,
}

/// The expert groups of the chunk rows, in ascending expert order, and the Down origin of every row.
#[derive(Clone, Copy)]
pub(super) struct ExpertGroupPlan<'a> {
    pub(super) groups: &'a [Vec<Pair>],
    pub(super) origins: &'a [Rc<DownOrigin>],
}

/// What the scalar-Down path projects the expert groups into: the per-row Down cells, following the plan.
struct GroupProjection<'a, 'session, 'ctx> {
    plan: ExpertGroupPlan<'a>,
    actual: Option<&'a QwenChunkTxn<'session, 'ctx>>,
    down: &'a mut [[Option<ActualDown<'ctx>>; K]],
}

impl<'a, 'ctx> BoundRows<'a, 'ctx> {
    pub(super) fn execute(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        direct: DirectPacketInputs<'_, '_, 'ctx, '_>,
    ) -> Result<Vec<ExpertReady>> {
        if !self.grouped {
            return self.execute_ungrouped(cache, cancelled, direct);
        }
        self.execute_grouped(cache, cancelled, direct)
    }

    fn execute_ungrouped(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        direct: DirectPacketInputs<'_, '_, 'ctx, '_>,
    ) -> Result<Vec<ExpertReady>> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if direct.native.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let rows = self.rows;
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for i in 0..rows.len() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            outputs.push(self.ungrouped_row(cache, i)?);
        }
        Ok(outputs)
    }

    fn ungrouped_row(&self, cache: &mut MoeWeightCache<'ctx>, i: usize) -> Result<ExpertReady> {
        let row = self.rows[i].row();
        let step = StepCuda {
            context: self.context,
            binding: self.binding,
            weights: &row.weights,
            activation: self.activations[i].buffer()?,
            route: &row.route,
        };
        let values = execute_cuda_cached(&step, cache, Some(&self.prepared[i]))?;
        ExpertReady::from_completed(self.binding.identity(), row.route.identity(), values)
    }

    fn execute_grouped(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        direct: DirectPacketInputs<'_, '_, 'ctx, '_>,
    ) -> Result<Vec<ExpertReady>> {
        let groups = route_groups(self.rows)?;
        let origins = down_origins(self.binding, self.rows)?;
        if use_direct_packets(cache) {
            let run = PacketRun {
                context: self.context,
                binding: self.binding,
                rows: self.rows,
                scope: self.scope,
                origins: &origins,
                activations: self.activations,
                groups: &groups,
                prepared: self.prepared,
                actual: direct.actual.ok_or(Error::IdentityMismatch)?,
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                native: direct.native,
                #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                marker: std::marker::PhantomData,
            };
            return run.execute(cache, cancelled);
        }
        let plan = ExpertGroupPlan { groups: &groups, origins: &origins };
        self.execute_scalar_down(cache, cancelled, direct.actual, plan)
    }

    fn execute_scalar_down(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        plan: ExpertGroupPlan<'_>,
    ) -> Result<Vec<ExpertReady>> {
        let mut down = Vec::new();
        down.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
        down.resize_with(self.rows.len(), || std::array::from_fn::<_, K, _>(|_| None));
        let mut projection = GroupProjection { plan, actual, down: &mut down };
        let operation = self.project_and_combine(cache, cancelled, &mut projection);
        let mut close = Ok(());
        for actual in down.into_iter().flatten().flatten() {
            let next = actual.output.close();
            if close.is_ok() {
                close = next;
            }
        }
        operation.and_then(|values| close.map(|()| values))
    }

    /// Project every expert group (adaptive producer first when selected), then combine row by row.
    fn project_and_combine(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        projection: &mut GroupProjection<'_, '_, 'ctx>,
    ) -> Result<Vec<ExpertReady>> {
        self.project_groups(cache, cancelled, projection)?;
        let rows = self.rows;
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        // Sorting compute by expert never changes the original slot 0..9
        // order of the exact f64 combine kernel.
        for i in 0..rows.len() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            outputs.push(self.combine_row(cache, i, &mut projection.down[i], &projection.plan.origins[i])?);
        }
        Ok(outputs)
    }

    fn project_groups(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        projection: &mut GroupProjection<'_, '_, 'ctx>,
    ) -> Result<()> {
        self.project_adaptive(cache, cancelled, projection)?;
        let (context, binding, rows, scope) = (self.context, self.binding, self.rows, self.scope);
        let ExpertGroupPlan { groups, origins } = projection.plan;
        let adaptive_done = uses_adaptive(cache);
        for pairs in groups.iter().filter(|group| !group.is_empty() && !adaptive_done) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let group = ExpertGroup { context, binding, rows, pairs, scope, origins };
            project_group(group, cache, self.prepared, &mut *projection.down, cancelled)?;
        }
        Ok(())
    }

    /// The adaptive producer runs first when the cache selects it.
    #[cfg_attr(
        not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")),
        allow(unused_variables)
    )]
    fn project_adaptive(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        projection: &mut GroupProjection<'_, '_, 'ctx>,
    ) -> Result<()> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if cache.uses_strata_adaptive_experts() {
            let (context, binding, rows, scope) = (self.context, self.binding, self.rows, self.scope);
            let prepared = self.prepared;
            let ExpertGroupPlan { groups, origins } = projection.plan;
            let (actual, down) = (projection.actual, &mut *projection.down);
            let wave = adaptive::AdaptiveWave { context, binding, rows, scope, origins, prepared, actual };
            adaptive::project_adaptive_groups(wave, groups, adaptive::WaveState { cache, down, cancelled })?;
        }
        Ok(())
    }

    fn combine_row(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        i: usize,
        down_row: &mut [Option<ActualDown<'ctx>>; K],
        origin: &Rc<DownOrigin>,
    ) -> Result<ExpertReady> {
        let (context, binding, scope) = (self.context, self.binding, self.scope);
        let row = self.rows[i].row();
        let mut packed = PackedDown::new(scope)?;
        let output = (|| {
            for (slot, cell) in down_row.iter_mut().enumerate() {
                let actual = cell.take().ok_or(Error::IdentityMismatch)?;
                packed.pack(
                    scope,
                    actual.take(origin, binding, row.route.identity(), MoeExpertSelection::Routed { slot })?,
                )?;
            }
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            packed.with_completed(scope, |packet| direct_gpu::observe_packet(packet))?;
            let activation = self.activations[i].buffer()?;
            finish_shared(RowTail { context, binding, row, activation, scope, origin }, cache, &packed)
        })();
        let close = packed.close();
        let values = output?;
        close?;
        ExpertReady::from_completed(binding.identity(), row.route.identity(), values)
    }
}

/// The expert groups of the chunk rows, in ascending expert order.
fn route_groups(rows: &[ChunkFfnRow]) -> Result<Vec<Vec<Pair>>> {
    let mut ids = Vec::new();
    ids.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    for row in rows {
        ids.push(std::array::from_fn(|i| row.row().route.experts()[i].get()));
    }
    grouped_pairs(&ids)
}

fn down_origins(binding: &ModelBinding, rows: &[ChunkFfnRow]) -> Result<Vec<Rc<DownOrigin>>> {
    let mut origins = Vec::new();
    origins.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    for row in rows {
        origins.push(Rc::new(DownOrigin { binding: binding.identity(), identity: row.row().route.identity() }));
    }
    Ok(origins)
}
