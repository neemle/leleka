//! The uploaded rows of one chunk and their ungrouped/grouped execution (STRA-338 size: extract-method only).

use super::direct_packets_fns::PacketRun;
#[allow(unused_imports)]
use super::*;

/// The uploaded rows of one chunk: activations and Q8 owners all alive for the whole execution.
pub(super) struct BoundRows<'a, 'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) activations: &'a [TransportBuffer<'ctx>],
    pub(super) prepared: &'a [RoutedGateUpQ8<'a>],
}

impl<'a, 'ctx> BoundRows<'a, 'ctx> {
    pub(super) fn execute(
        &self,
        grouped: bool,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        if !grouped {
            return self.execute_ungrouped(
                cache,
                cancelled,
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                native,
            );
        }
        self.execute_grouped(
            cache,
            cancelled,
            actual,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native,
        )
    }

    fn execute_ungrouped(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if native.is_some() {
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
        let values = execute_cuda_cached(
            self.context,
            self.binding,
            &row.weights,
            self.activations[i].buffer()?,
            &row.route,
            cache,
            Some(&self.prepared[i]),
        )?;
        ExpertReady::from_completed(self.binding.identity(), row.route.identity(), values)
    }

    fn execute_grouped(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        let groups = route_groups(self.rows)?;
        let origins = down_origins(self.binding, self.rows)?;
        if use_direct_packets(cache) {
            let run = self.packet_run(
                &groups,
                &origins,
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                native,
            );
            return execute_direct_packets(run, cache, cancelled, actual.ok_or(Error::IdentityMismatch)?);
        }
        self.execute_scalar_down(cache, cancelled, actual, &groups, &origins)
    }

    /// The rows of this chunk as one direct-packet batch over their expert `groups` and row `origins`.
    fn packet_run<'g, 'l, 'd>(
        &self,
        groups: &'g [Vec<Pair>],
        origins: &'g [Rc<DownOrigin>],
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            prompt_finish::NativePromptFinish<'l, 'ctx, 'd>,
        >,
    ) -> PacketRun<'g, 'ctx, 'l, 'd>
    where
        'a: 'g,
    {
        PacketRun {
            context: self.context,
            binding: self.binding,
            rows: self.rows,
            groups,
            scope: self.scope,
            origins,
            activations: self.activations,
            prepared: self.prepared,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native,
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
            marker: std::marker::PhantomData,
        }
    }

    fn execute_scalar_down(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        groups: &[Vec<Pair>],
        origins: &[Rc<DownOrigin>],
    ) -> Result<Vec<ExpertReady>> {
        let mut down = Vec::new();
        down.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
        down.resize_with(self.rows.len(), || std::array::from_fn::<_, K, _>(|_| None));
        let operation = self.project_and_combine(cache, cancelled, actual, groups, origins, &mut down);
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
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        groups: &[Vec<Pair>],
        origins: &[Rc<DownOrigin>],
        down: &mut Vec<[Option<ActualDown<'ctx>>; K]>,
    ) -> Result<Vec<ExpertReady>> {
        self.project_groups(cache, cancelled, actual, groups, origins, down)?;
        let rows = self.rows;
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        // Sorting compute by expert never changes the original slot 0..9
        // order of the exact f64 combine kernel.
        for i in 0..rows.len() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            outputs.push(self.combine_row(cache, i, &mut down[i], &origins[i])?);
        }
        Ok(outputs)
    }

    fn project_groups(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        groups: &[Vec<Pair>],
        origins: &[Rc<DownOrigin>],
        down: &mut [[Option<ActualDown<'ctx>>; K]],
    ) -> Result<()> {
        self.project_adaptive(cache, cancelled, actual, groups, origins, down)?;
        let (context, binding, rows, scope) = (self.context, self.binding, self.rows, self.scope);
        let adaptive_done = uses_adaptive(cache);
        for pairs in groups.iter().filter(|group| !group.is_empty() && !adaptive_done) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            project_group(context, binding, rows, pairs, cache, self.prepared, scope, origins, down, cancelled)?;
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
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        groups: &[Vec<Pair>],
        origins: &[Rc<DownOrigin>],
        down: &mut [[Option<ActualDown<'ctx>>; K]],
    ) -> Result<()> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if cache.uses_strata_adaptive_experts() {
            let (context, binding, rows, scope) = (self.context, self.binding, self.rows, self.scope);
            let prepared = self.prepared;
            let wave = adaptive::AdaptiveWave { context, binding, rows, scope, origins, prepared };
            adaptive::project_adaptive_groups(wave, groups, cache, adaptive::AdaptiveRun { down, cancelled, actual })?;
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
            finish_shared(context, binding, row, self.activations[i].buffer()?, cache, scope, origin, &packed)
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
