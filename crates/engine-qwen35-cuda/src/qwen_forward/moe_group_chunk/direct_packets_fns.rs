//! Phases of `execute_direct_packets` (STRA-338 size: extract-method only).

#[allow(unused_imports)]
use super::ordered_down_refusal_fn::close_packets;
use super::*;

/// The sealed rows, their origins and shared activations of one direct-packet layer batch.
pub(super) struct PacketRun<'a, 'ctx, 'l, 'd> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) origins: &'a [Rc<DownOrigin>],
    pub(super) activations: &'a [TransportBuffer<'ctx>],
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) native: Option<prompt_finish::NativePromptFinish<'l, 'ctx, 'd>>,
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) marker: std::marker::PhantomData<(&'l (), &'d ())>,
}

impl<'ctx> PacketRun<'_, 'ctx, '_, '_> {
    /// Reserve the packets, run the batch and close every packet whatever the outcome.
    pub(super) fn execute(
        self,
        groups: &[Vec<Pair>],
        cache: &mut MoeWeightCache<'ctx>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, 'ctx>,
    ) -> Result<Vec<ExpertReady>> {
        let mut packets = Vec::new();
        packets.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
        let scope = self.scope;
        let operation = self.operate(&mut packets, groups, cache, prepared, cancelled, actual);
        scope.record(&operation);
        let cleanup = close_packets(packets);
        operation.and_then(|values| cleanup.map(|()| values))
    }

    /// Initialise the packets, project the groups, then finish natively or row by row.
    fn operate(
        mut self,
        packets: &mut Vec<ActualSlotPacket<'ctx>>,
        groups: &[Vec<Pair>],
        cache: &mut MoeWeightCache<'ctx>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, 'ctx>,
    ) -> Result<Vec<ExpertReady>> {
        self.init_packets(packets)?;
        self.project_groups(packets, groups, cache, prepared, cancelled, actual)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(mut finish) = self.native.take() {
            return self.finish_native(packets, cache, &mut finish, cancelled, actual);
        }
        self.finish_rows(packets, cache, cancelled, actual)
    }

    /// One empty packet per authenticated row.
    pub(super) fn init_packets(&self, packets: &mut Vec<ActualSlotPacket<'ctx>>) -> Result<()> {
        for (index, row) in self.rows.iter().enumerate() {
            let identity = row.row().route.identity();
            row.row().validate(&self.binding.identity(), identity.token(), identity.position(), identity.layer())?;
            packets.push(ActualSlotPacket {
                origin: Rc::clone(&self.origins[index]),
                packet: super::super::moe_down::ResidentPackedDown::new(self.scope)?,
            });
        }
        Ok(())
    }

    /// The adaptive producer (when selected) or every non-empty expert group, one at a time.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_groups(
        &self,
        packets: &mut [ActualSlotPacket<'ctx>],
        groups: &[Vec<Pair>],
        cache: &mut MoeWeightCache<'ctx>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, 'ctx>,
    ) -> Result<()> {
        let adaptive = uses_adaptive(cache);
        self.project_adaptive(adaptive, packets, groups, cache, prepared, cancelled, actual)?;
        for pairs in groups.iter().filter(|group| !group.is_empty() && !adaptive) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.project_one(pairs, packets, cache, prepared, cancelled, actual)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(
        not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")),
        allow(unused_variables)
    )]
    fn project_adaptive(
        &self,
        adaptive: bool,
        packets: &mut [ActualSlotPacket<'ctx>],
        groups: &[Vec<Pair>],
        cache: &mut MoeWeightCache<'ctx>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, 'ctx>,
    ) -> Result<()> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if adaptive {
            let (context, binding, rows, scope) = (self.context, self.binding, self.rows, self.scope);
            adaptive_packets::project_adaptive_packets(
                context,
                binding,
                rows,
                groups,
                cache,
                prepared,
                scope,
                self.origins,
                packets,
                cancelled,
                actual,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_one(
        &self,
        pairs: &[Pair],
        packets: &mut [ActualSlotPacket<'ctx>],
        cache: &mut MoeWeightCache<'ctx>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, 'ctx>,
    ) -> Result<()> {
        let (context, binding, rows, scope, origins) =
            (self.context, self.binding, self.rows, self.scope, self.origins);
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        return project_group_source_fenced(
            context, binding, rows, pairs, cache, prepared, scope, origins, packets, cancelled, actual,
        );
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        return project_group_direct(
            context, binding, rows, pairs, cache, prepared, scope, origins, packets, cancelled, actual,
        );
    }

    /// The native prompt finish consumes the completed packets of every row.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn finish_native(
        &self,
        packets: &[ActualSlotPacket<'ctx>],
        cache: &mut MoeWeightCache<'ctx>,
        finish: &mut prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, 'ctx>,
    ) -> Result<Vec<ExpertReady>> {
        let (rows, binding) = (self.rows, self.binding);
        let layer = rows[0].row().route.identity().layer();
        let mut refs = Vec::new();
        refs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, packet) in packets.iter().enumerate() {
            actual.validate_ffn_row(actual.micro_row_index(index)?, layer, &rows[index])?;
            packet.validate(&self.origins[index], binding, rows[index].row().route.identity())?;
            refs.push(&packet.packet);
        }
        let window =
            prompt_finish::PromptRows { context: self.context, binding, layer, rows, txn: actual, scope: self.scope };
        prompt_finish::finish(window, &refs, cache, finish, cancelled)
    }

    /// Complete each row's packet and run the shared tail, row by row.
    pub(super) fn finish_rows(
        &self,
        packets: &[ActualSlotPacket<'ctx>],
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, 'ctx>,
    ) -> Result<Vec<ExpertReady>> {
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, row) in self.rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            actual.validate_ffn_row(actual.micro_row_index(index)?, row.row().route.identity().layer(), row)?;
            let values = self.finish_row(index, row.row(), &packets[index], cache)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            outputs.push(ExpertReady::from_completed(self.binding.identity(), row.row().route.identity(), values)?);
        }
        Ok(outputs)
    }

    fn finish_row(
        &self,
        index: usize,
        row: &PreparedMoeRow,
        packet: &ActualSlotPacket<'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
    ) -> Result<Box<[f32]>> {
        let (context, binding, scope, origin) = (self.context, self.binding, self.scope, &self.origins[index]);
        packet.validate(origin, binding, row.route.identity())?;
        packet.packet.complete(scope)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        packet.packet.with_completed(scope, |packet| direct_gpu::observe_packet(packet))?;
        let activation = self.activations[index].buffer()?;
        if use_shared_tail(cache) {
            return packet.packet.with_completed(scope, |completed| {
                finish_shared_queued(context, binding, row, activation, cache, scope, origin, completed)
            });
        }
        finish_shared_with(context, binding, row, activation, cache, scope, origin, |weights, scaled| {
            packet.packet.combine(scope, weights, scaled)
        })
    }
}
