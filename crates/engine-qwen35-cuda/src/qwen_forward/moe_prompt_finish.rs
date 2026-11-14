//! Closed native prompt finish over actual complete, unweighted Down packets.
use super::super::super::dense_weight_cache::DenseWeightCache;
use super::super::super::moe_prefill_batch::{
    CombineInput, CombineWindow, MoeMicroProducts, MoePrefillStage, PrefillLoans,
};
use super::super::moe_down::ResidentPackedDown;
use super::{
    ChunkFfnRow, Context, DeviceBuffer, DownScope, Error, ExpertReady, K, LayerId, ModelBinding, MoeWeightCache, N,
    QwenChunkTxn, Result, Stage, TokenLayer, TransportBuffer, download_f32, driver_error,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;

pub(in crate::qwen_forward) struct NativePromptFinish<'loan, 'ctx, 'dense> {
    pub(in crate::qwen_forward) products: &'loan mut MoeMicroProducts<'ctx>,
    pub(in crate::qwen_forward) dense: &'loan DenseWeightCache<'dense>,
}

/// The sealed window rows one native prompt finish is checked against.
pub(super) struct PromptRows<'a, 'session, 'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) layer: LayerId,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) txn: &'a QwenChunkTxn<'session, 'ctx>,
    pub(super) scope: &'a DownScope<'ctx>,
}

/// The complete Down packets of a window, the token-layer identities they were validated against and the transport
/// buffer they are gathered into for the combine.
struct PacketBank<'a, 'ctx> {
    packets: &'a [&'a ResidentPackedDown<'ctx>],
    expected: &'a [TokenLayer],
    dm: &'a mut TransportBuffer<'ctx>,
}
impl<'ctx> PromptRows<'_, '_, 'ctx> {
    fn validate_shape(&self, packets: &[&ResidentPackedDown<'ctx>]) -> Result<()> {
        if self.rows.len() != self.txn.micro_len()?
            || self.rows.len() != packets.len()
            || !(1..=64).contains(&self.rows.len())
            || !std::ptr::eq(self.context, self.txn.context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn expected(&self, packets: &[&ResidentPackedDown<'ctx>]) -> Result<Vec<TokenLayer>> {
        let mut expected = Vec::new();
        expected.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, (row, packet)) in self.rows.iter().zip(packets).enumerate() {
            self.txn.validate_ffn_row(self.txn.micro_row_index(index)?, self.layer, row)?;
            let identity = row.row().route.identity();
            row.row().validate(&self.binding.identity(), identity.token(), identity.position(), self.layer)?;
            packet.complete(self.scope)?;
            expected.push(identity);
        }
        Ok(expected)
    }
    /// The route that drove each expert slot is the producer's same real route,
    /// including bit-exact weights. A same-sized packet bank is insufficient.
    fn check_routes(&self, products: &MoeMicroProducts<'ctx>) -> Result<()> {
        for (row, route) in self.rows.iter().zip(products.rows()) {
            for slot in 0..K {
                if route.ids[slot] != row.row().route.experts()[slot].get() as i32
                    || route.weights[slot].to_bits() != row.row().route.weights()[slot].get().to_bits()
                {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        Ok(())
    }
    /// Both actual packet storage and the produced shared/route owners already
    /// exist. Reserve the simultaneous gathered Dm and whole Bo before allocation.
    fn reserve_dm(&self, cache: &mut MoeWeightCache<'ctx>) -> Result<usize> {
        let (context, rows) = (self.context, self.rows);
        let dm_bytes = rows.len().checked_mul(K * N * 4).ok_or(Error::Overflow)?;
        let extra = dm_bytes.checked_add(rows.len() * N * 4).ok_or(Error::Overflow)?;
        cache.reserve_mmq_transient(self.binding, context, extra)?;
        let needed =
            extra.checked_add(super::super::super::moe_weight_cache::WORKING_RESERVE).ok_or(Error::Overflow)?;
        if context.allocated_bytes().checked_add(needed).is_none_or(|n| n > context.budget_bytes())
            || context.memory_info().map_err(driver_error)?.0 < needed
        {
            return Err(Error::InputAllocation);
        }
        Ok(dm_bytes)
    }
    fn gather_sources<'p>(
        &self,
        packets: &[&'p ResidentPackedDown<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<&'p DeviceBuffer<'ctx>>> {
        let mut sources = Vec::new();
        sources.try_reserve_exact(packets.len()).map_err(|_| Error::InputAllocation)?;
        for (index, packet) in packets.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.txn.validate_ffn_row(self.txn.micro_row_index(index)?, self.layer, &self.rows[index])?;
            sources.push(packet.completed_buffer(self.scope)?);
        }
        Ok(sources)
    }
    fn copy_packets_into(
        &self,
        packets: &[&ResidentPackedDown<'ctx>],
        dm: &mut TransportBuffer<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let sources = self.gather_sources(packets, cancelled)?;
        self.context.copy_moe_prompt_packets(&sources, dm.buffer_mut()?).map_err(driver_error)?;
        for (index, packet) in packets.iter().enumerate() {
            packet.complete(self.scope)?;
            self.txn.validate_ffn_row(self.txn.micro_row_index(index)?, self.layer, &self.rows[index])?;
        }
        Ok(())
    }
    fn slot_indices(&self) -> Result<Vec<i32>> {
        let mut slots = Vec::new();
        slots.try_reserve_exact(self.rows.len() * K).map_err(|_| Error::InputAllocation)?;
        for slot in 0..self.rows.len() * K {
            slots.push(i32::try_from(slot).map_err(|_| Error::Overflow)?);
        }
        Ok(slots)
    }
    fn combine(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        finish: &mut NativePromptFinish<'_, 'ctx, '_>,
        expected: &[TokenLayer],
        (dm, slots): (&TransportBuffer<'ctx>, &[i32]),
    ) -> Result<()> {
        let (binding, context) = (self.binding, self.context);
        let mut resources = cache.native_prefill_resources(binding, context)?;
        let mut workspace = finish.dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        let gemm = workspace.gdn_gemm().map_err(driver_error)?;
        let window = CombineWindow { binding, layer: self.layer, expected };
        let loans = PrefillLoans { current: context, resources: &mut resources, gemm: &gemm };
        MoePrefillStage::combine_micro(window, finish.products, CombineInput { dm: dm.buffer()?, slot: slots }, loans)
    }
    fn collect_outputs(
        &self,
        products: &MoeMicroProducts<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        let values = download_f32(products.combined().ok_or(Error::IdentityMismatch)?, self.rows.len() * N)?;
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, row) in self.rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.txn.validate_ffn_row(self.txn.micro_row_index(index)?, self.layer, row)?;
            let start = index * N;
            let mut actual = Vec::new();
            actual.try_reserve_exact(N).map_err(|_| Error::InputAllocation)?;
            actual.extend_from_slice(&values[start..start + N]);
            let identity = row.row().route.identity();
            outputs.push(ExpertReady::from_completed(self.binding.identity(), identity, actual.into_boxed_slice())?);
        }
        Ok(outputs)
    }
    fn run(
        &self,
        bank: PacketBank<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        finish: &mut NativePromptFinish<'_, 'ctx, '_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        let PacketBank { packets, expected, dm } = bank;
        self.copy_packets_into(packets, dm, cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let slots = self.slot_indices()?;
        self.combine(cache, finish, expected, (dm, &slots))?;
        self.collect_outputs(finish.products, cancelled)
    }
    fn finish(
        &self,
        packets: &[&ResidentPackedDown<'ctx>],
        cache: &mut MoeWeightCache<'ctx>,
        finish: &mut NativePromptFinish<'_, 'ctx, '_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        self.validate_shape(packets)?;
        cache.validate(self.binding, self.context)?;
        finish.dense.retained_context(self.binding, self.context)?;
        let expected = self.expected(packets)?;
        finish.products.validate_window(&self.binding.identity(), self.layer, &expected)?;
        self.check_routes(finish.products)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let dm_bytes = self.reserve_dm(cache)?;
        let mut dm = self.scope.allocate(dm_bytes)?;
        let operation = self.run(PacketBank { packets, expected: &expected, dm: &mut dm }, cache, finish, cancelled);
        self.scope.record(&operation);
        let cleanup = dm.close();
        operation.and_then(|values| cleanup.map(|()| values))
    }
}

/// Finish the native prompt window of `rows` over its complete Down packets.
pub(super) fn finish<'ctx>(
    rows: PromptRows<'_, '_, 'ctx>,
    packets: &[&ResidentPackedDown<'ctx>],
    cache: &mut MoeWeightCache<'ctx>,
    finish: &mut NativePromptFinish<'_, 'ctx, '_>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<ExpertReady>> {
    rows.finish(packets, cache, finish, cancelled)
}
