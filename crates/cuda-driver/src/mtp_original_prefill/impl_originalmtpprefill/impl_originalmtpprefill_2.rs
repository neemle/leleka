//! Moved out of the parent module by STRA-338: impl OriginalMtpPrefill.

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMtpPrefill<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let assets = [
            include_bytes!("../../mtp_original_prefill.ptx").as_slice(),
            include_bytes!("../../mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("../../mtp_original_prefill_quant.ptx").as_slice(),
            include_bytes!("../../mtp_original_prefill_mmq.ptx").as_slice(),
            include_bytes!("../../mtp_original_prefill_fixup.ptx").as_slice(),
        ];
        if assets
            .iter()
            .any(|a| a.windows(8).any(|w| w == b"UNSEALED"))
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let mut owner = Self {
            context,
            modules: std::array::from_fn(|_| None),
            status: None,
            tmp: None,
            sms: 0,
            shared_limit: 0,
            failed: false,
        };
        let result = (|| {
            let g = context.enter()?;
            let load = (|| {
                owner.modules[0] = Some(Mod::load(assets[0], ENTRIES)?);
                owner.modules[1] = Some(Mod::load(assets[1], &[c"mtp_prefill_native_embedding"])?);
                owner.modules[2] = Some(Mod::load(assets[2], &[c"mtp_prefill_q8"])?);
                owner.modules[3] = Some(Mod::load(assets[3], symbols::PROJECT)?);
                owner.modules[4] = Some(Mod::load(assets[4], symbols::FIXUP)?);
                let (sms, limit) = owner.module(0)?.info()?;
                crate::arch_ptx::latch_stream_k_policy();
                owner.sms = sms;
                owner.shared_limit = limit;
                Ok(())
            })();
            let pop = g.finish();
            if pop.is_err()
                || load.as_ref().is_err_and(|e| {
                    matches!(e, Error::Driver { .. } | Error::InvalidDriverValue(_))
                })
            {
                owner.poison();
            }
            combine(load, pop)?;
            let charge = owner
                .sms
                .checked_mul(128 * 128 * 4)
                .and_then(|n| n.checked_add(FLAG_WORDS * 4))
                .ok_or(Error::BudgetExceeded)?;
            let required = charge
                .checked_add(RESERVE_BYTES)
                .ok_or(Error::BudgetExceeded)?;
            if context
                .allocated_bytes()
                .checked_add(required)
                .is_none_or(|n| n > context.budget_bytes())
                || context.memory_info()?.0 < required
            {
                return Err(Error::BudgetExceeded);
            }
            owner.status = Some(context.allocate(FLAG_WORDS * 4)?);
            owner.tmp = Some(context.allocate(charge - FLAG_WORDS * 4)?);
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len)
            + self.tmp.as_ref().map_or(0, DeviceBuffer::len)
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
        self.modules
            .get(i)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn status(&self, i: usize) -> Result<BufferHandle> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, i * 4, 4)
    }
    pub(in super::super) fn kernel(
        cmds: &mut Vec<Cmd>,
        asset: usize,
        index: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        args: Vec<A>,
    ) -> Result<()> {
        cmds.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        cmds.push(Cmd::Kernel {
            asset,
            index,
            grid,
            block,
            shared,
            args: Args::new(args)?,
        });
        Ok(())
    }
    pub(in super::super) fn finite(&self, cmds: &mut Vec<Cmd>, data: u64, words: usize, stage: usize) -> Result<()> {
        Self::kernel(
            cmds,
            0,
            8,
            [(words.div_ceil(256)) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                A::U64(data),
                A::I32(words as i32),
                A::U64(self.status(stage)?.qwen_address()),
            ],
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
        let (region, n) = rows.draft_kv_region()?;
        let (r, rn) = rows.common_span(OriginalPromptSpan::R)?;
        for (a, len) in [
            (region, n),
            (r, rn),
            (
                self.status
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?
                    .handle
                    .ok_or(Error::ContextPoisoned)?,
                FLAG_WORDS * 4,
            ),
            (
                self.tmp
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?
                    .handle
                    .ok_or(Error::ContextPoisoned)?,
                self.sms * 128 * 128 * 4,
            ),
        ] {
            if h.overlaps(bytes, a, len) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
}
