//! Bring-up and kernel-command plumbing of OriginalMtpPrefill: loads the five sealed PTX assets, allocates scratch and
//! status words, and offers the kernel/finite command builders plus the weight and scratch alias checks.

use super::{
    A, Args, BufferHandle, Cmd, Context, DeviceBuffer, ENTRIES, Error, FLAG_WORDS, KernelAt, KernelShape, Mod,
    NativeBatchWorkspace, OriginalMtpPrefill, OriginalPromptRows, OriginalPromptSpan, RESERVE_BYTES, Result, combine,
    symbols,
};

impl<'ctx> OriginalMtpPrefill<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let assets = Self::sealed_assets()?;
        let mut owner = Self {
            context,
            shape: context.serving().draft_shape(),
            modules: std::array::from_fn(|_| None),
            status: None,
            tmp: None,
            sms: 0,
            shared_limit: 0,
            failed: false,
        };
        if let Err(e) = owner.open(&assets) {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    fn sealed_assets() -> Result<[&'static [u8]; 5]> {
        let assets = [
            include_bytes!("../../../../mtp_original_prefill.ptx").as_slice(),
            include_bytes!("../../../../mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("../../../../mtp_original_prefill_quant.ptx").as_slice(),
            include_bytes!("../../../../mtp_original_prefill_mmq.ptx").as_slice(),
            include_bytes!("../../../../mtp_original_prefill_fixup.ptx").as_slice(),
        ];
        if assets.iter().any(|a| a.windows(8).any(|w| w == b"UNSEALED")) {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(assets)
    }
    fn open(&mut self, assets: &[&'static [u8]; 5]) -> Result<()> {
        let g = self.context.enter()?;
        let load = self.load_modules(assets);
        let pop = g.finish();
        if pop.is_err()
            || load.as_ref().is_err_and(|e| matches!(e, Error::Driver { .. } | Error::InvalidDriverValue(_)))
        {
            self.poison();
        }
        combine(load, pop)?;
        self.allocate_scratch()
    }
    fn load_modules(&mut self, assets: &[&'static [u8]; 5]) -> Result<()> {
        self.modules[0] = Some(Mod::load(assets[0], ENTRIES)?);
        self.modules[1] = Some(Mod::load(assets[1], &[c"mtp_prefill_native_embedding"])?);
        self.modules[2] = Some(Mod::load(assets[2], &[c"mtp_prefill_q8"])?);
        self.modules[3] = Some(Mod::load(assets[3], symbols::PROJECT)?);
        self.modules[4] = Some(Mod::load(assets[4], symbols::FIXUP)?);
        let (sms, limit) = self.module(0)?.info()?;
        crate::arch_ptx::latch_stream_k_policy();
        self.sms = sms;
        self.shared_limit = limit;
        Ok(())
    }
    fn allocate_scratch(&mut self) -> Result<()> {
        let context = self.context;
        let charge = self
            .sms
            .checked_mul(128 * 128 * 4)
            .and_then(|n| n.checked_add(FLAG_WORDS * 4))
            .ok_or(Error::BudgetExceeded)?;
        let required = charge.checked_add(RESERVE_BYTES).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        self.status = Some(context.allocate(FLAG_WORDS * 4)?);
        self.tmp = Some(context.allocate(charge - FLAG_WORDS * 4)?);
        Ok(())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len) + self.tmp.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(in super::super) fn poison(&mut self) {
        self.failed = true;
        self.context.poison();
        self.context.retain_driver();
    }
    pub(in super::super) fn module(&self, i: usize) -> Result<&Mod> {
        self.modules.get(i).and_then(Option::as_ref).ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn status(&self, i: usize) -> Result<BufferHandle> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, i * 4, 4)
    }
    pub(in super::super) fn kernel(cmds: &mut Vec<Cmd>, at: KernelAt, shape: KernelShape, args: Vec<A>) -> Result<()> {
        let KernelAt { asset, index } = at;
        let KernelShape { grid, block, shared } = shape;
        cmds.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        cmds.push(Cmd::Kernel { asset, index, grid, block, shared, args: Args::new(args)? });
        Ok(())
    }
    pub(in super::super) fn finite(&self, cmds: &mut Vec<Cmd>, data: u64, words: usize, stage: usize) -> Result<()> {
        Self::kernel(
            cmds,
            KernelAt::new(0, 8),
            KernelShape { grid: [(words.div_ceil(256)) as u32, 1, 1], block: [256, 1, 1], shared: 0 },
            vec![A::U64(data), A::I32(words as i32), A::U64(self.status(stage)?.qwen_address())],
        )
    }
    pub(in super::super) fn weight(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        w: &NativeBatchWorkspace<'_>,
        b: &DeviceBuffer<'_>,
        bytes: usize,
    ) -> Result<BufferHandle> {
        if b.bytes != bytes || !std::ptr::eq(b.context, self.context) {
            return Err(Error::InvalidProjectionShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, 2)?;
        w.reject_alias(h, bytes)?;
        self.reject_scratch_alias(rows, h, bytes)?;
        Ok(h)
    }
    /// The weight overlaps neither the draft KV region, the R span, the status word nor the temporary buffer.
    fn reject_scratch_alias(&self, rows: &OriginalPromptRows<'_, '_, '_>, h: BufferHandle, bytes: usize) -> Result<()> {
        let (region, n) = rows.draft_kv_region()?;
        let (r, rn) = rows.common_span(OriginalPromptSpan::R)?;
        for (a, len) in [
            (region, n),
            (r, rn),
            (self.status.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?, FLAG_WORDS * 4),
            (
                self.tmp.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?,
                self.sms * 128 * 128 * 4,
            ),
        ] {
            if h.overlaps(bytes, a, len) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
}
