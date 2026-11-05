//! Moved out of the parent module by STRA-338: fn asset, fn sizes, fn original_mmq_group_bank_bytes, impl OriginalGroupBank, impl Drop_for_OriginalGroupBank.

#[allow(unused_imports)]
use super::*;

pub(crate) fn asset(kind: u32) -> Result<&'static [u8]> {
    let bytes: &[u8] = match kind {
        0 => include_bytes!("../mmq_original_group_swiglu.ptx"),
        1 => include_bytes!("../mmq_original_group_mul.ptx"),
        2 => include_bytes!("../mmq_original_group_fixup.ptx"),
        _ => return Err(Error::InvalidProjectionShape),
    };
    let (size, sha) =
        SEALED[kind as usize].ok_or(Error::InvalidDriverValue("unsealed Original MMQ group"))?;
    if bytes.len() != size
        || bytes.last() != Some(&0)
        || !bytes[..bytes.len() - 1].is_ascii()
        || bytes[..bytes.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&bytes[..bytes.len() - 1]) != sha
    {
        return Err(Error::InvalidDriverValue("Original MMQ group asset digest"));
    }
    Ok(bytes)
}
pub(super) fn sizes(capacity: u32, sms: u32) -> Result<[usize; 12]> {
    if !(1..=8192).contains(&capacity) || !(1..=4096).contains(&sms) {
        return Err(Error::InvalidProjectionShape);
    }
    let t = capacity as usize;
    let pairs = t.checked_mul(10).ok_or(Error::BudgetExceeded)?;
    Ok([
        t * 10240,
        pairs * 4,
        pairs * 4,
        1057 * 4,
        16 * 1843200 + 4096,
        16 * 921600 + 4096,
        pairs * 1280 * 4,
        pairs * 640 * 4,
        pairs * 8 * 144 + 128 * 144,
        pairs * 20 * 144 + 128 * 144,
        pairs * 2560 * 4,
        sms as usize * 128 * 128 * 4,
    ])
}
/// Actual eager group-bank charge; scratch depends on the real SM count, not a
/// guessed device. This excludes unchanged existing workspace/native owners.
pub fn original_mmq_group_bank_bytes(capacity: u32, sms: u32) -> Result<usize> {
    sizes(capacity, sms)?
        .into_iter()
        .try_fold(0usize, |a, b| a.checked_add(b).ok_or(Error::BudgetExceeded))
}
impl<'ctx> OriginalGroupBank<'ctx> {
    pub(super) fn new(
        context: &'ctx Context<'ctx>,
        sms: u32,
        capacity: u32,
        arena_only: bool,
    ) -> Result<Self> {
        for k in 0..3 {
            asset(k)?;
        }
        crate::bringup_trace!("PROBE group bank new: sms={sms} capacity={capacity}");
        let sizes = sizes(capacity, sms)?;
        let charge = if arena_only {
            sizes[TMP]
        } else {
            original_mmq_group_bank_bytes(capacity, sms)?
        };
        if context
            .allocated_bytes()
            .checked_add(charge)
            .and_then(|n| n.checked_add(128 * 1024 * 1024))
            .is_none_or(|n| n > context.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        if context.memory_info()?.0
            < charge
                .checked_add(128 * 1024 * 1024)
                .ok_or(Error::BudgetExceeded)?
        {
            return Err(Error::BudgetExceeded);
        }
        let mut bank = Self {
            context,
            capacity,
            arena_only,
            buffers: std::array::from_fn(|_| None),
            modules: [None; 3],
            swiglu: None,
            gather: None,
            gu_finite: None,
            functions: [[None; 11]; 7],
            fixups: [[None; 11]; 7],
            failed: false,
        };
        let result = (|| {
            let guard = context.enter()?;
            crate::arch_ptx::latch_stream_k_policy();
            let operation = (|| {
                let limit = context.driver.api.mmq_original_group_shared_limit()?;
                for k in 0..3 {
                    bank.modules[k] = Some(context.driver.api.load_mmq_original_group(k as u32)?);
                }
                bank.swiglu = Some(context.driver.api.mmq_original_group_function(
                    bank.modules[0].ok_or(Error::ContextPoisoned)?,
                    0,
                    0,
                    false,
                )?);
                bank.gather = Some(context.driver.api.mmq_original_group_function(
                    bank.modules[0].ok_or(Error::ContextPoisoned)?,
                    1,
                    0,
                    false,
                )?);
                bank.gu_finite = Some(context.driver.api.mmq_original_group_function(
                    bank.modules[0].ok_or(Error::ContextPoisoned)?,
                    2,
                    0,
                    false,
                )?);
                for (i, format) in FORMATS.into_iter().enumerate() {
                    for (j, width) in WIDTHS.into_iter().enumerate() {
                        let shared = shared(format, width);
                        if shared > limit {
                            continue;
                        }
                        let kind = kind(format);
                        crate::bringup_trace!("PROBE group i={i} j={j} kind={kind} width={width} shared={shared} limit={limit}");
                        let f = context.driver.api.mmq_original_group_function(
                            bank.modules[1].ok_or(Error::ContextPoisoned)?,
                            kind,
                            width,
                            false,
                        )?;
                        context.driver.api.mmq_shared(f, shared)?;
                        bank.functions[i][j] = Some(f);
                        bank.fixups[i][j] = Some(context.driver.api.mmq_original_group_function(
                            bank.modules[2].ok_or(Error::ContextPoisoned)?,
                            kind,
                            width,
                            true,
                        )?);
                    }
                    if bank.functions[i].iter().all(Option::is_none) {
                        return Err(Error::UnsupportedProjection);
                    }
                }
                Ok(())
            })();
            if let Err(e) = &operation { crate::bringup_trace!("PROBE group operation err: {e:?}"); }
            let pop = guard.finish();
            if operation.is_err() || pop.is_err() {
                context.poisoned.set(true);
            }
            combine(operation, pop)?;
            // Module residency is not an invented typed charge. Requery actual physical
            // room after the real loads before allocating this complete charged bank.
            let required = charge
                .checked_add(128 * 1024 * 1024)
                .ok_or(Error::BudgetExceeded)?;
            if context.memory_info()?.0 < required
                || context
                    .allocated_bytes()
                    .checked_add(required)
                    .is_none_or(|n| n > context.budget)
            {
                return Err(Error::BudgetExceeded);
            }
            for (i, bytes) in sizes.into_iter().enumerate() {
                if !arena_only || i == TMP {
                    bank.buffers[i] = Some(context.allocate(bytes)?);
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), bank.close());
        }
        Ok(bank)
    }
    pub(super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.buffers
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    pub(super) fn handle(
        &self,
        index: usize,
        offset: usize,
        bytes: usize,
        align: u64,
    ) -> Result<ffi::BufferHandle> {
        let b = self.buffer(index)?;
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(b.bytes, align)?;
        let h = h.checked_subspan(b.bytes, offset, bytes)?;
        h.validate_projection_extent(bytes, align)?;
        Ok(h)
    }
    pub(in super::super) fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum()
    }
    pub(in super::super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for b in &mut self.buffers {
            if let Some(b) = b.take() {
                let step = b.release();
                if step.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, step);
            }
        }
        for m in &mut self.modules {
            if let Some(m) = m.take() {
                let step = match self.context.enter() {
                    Ok(g) => combine(self.context.driver.api.unload(m), g.finish()),
                    Err(e) => Err(e),
                };
                if step.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, step);
            }
        }
        result
    }
}
impl Drop for OriginalGroupBank<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
