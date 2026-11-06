//! Moved out of the parent module by STRA-338: impl OriginalQsaPromptDevice.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        // Only real index images and a <=256 score tile persist. All row
        // projection/normalized/IDs/attn/Out payloads are actual arena spans.
        (SCRATCH
            + {
                let z = sizes();
                z[0] + z[1] + z[2] + z[3]
            }
            + 5 * 4
            + 64)
            .checked_add(capacity.min(256) * max_blocks() * 4)
            .and_then(|x| x.checked_add(capacity * 16))
            .ok_or(Error::BudgetExceeded)
    }
    pub(super) fn new(context: &'ctx Context<'ctx>, capacity: usize, packing: QsaNativePacking) -> Result<Self> {
        let required = Self::device_bytes(capacity)?.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if GATE_PTX.len() < 2
            || GATE_PTX.last() != Some(&0)
            || GATE_PTX[..GATE_PTX.len() - 1].contains(&0)
            || crate::qwen_ffi::sha256(&GATE_PTX[..GATE_PTX.len() - 1]) != GATE_SHA
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        if [INDEX, SELECT, POSTOPS, DECODE_POSTOPS].iter().any(|x| x.starts_with(b"// UNSEALED")) {
            return Err(Error::UnsupportedQwenOperation);
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(required).is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut sizes = sizes();
        for i in [4, 5, 6, 7, 8] {
            sizes[i] = 4
        }
        sizes[9] = capacity.min(256) * max_blocks() * 4;
        let index = QsaPromptIndexWorkspace {
            capacity,
            sizes,
            context,
            buffers: std::array::from_fn(|_| None),
            module: None,
            late: None,
            failed: false,
        };
        let mut owner = Self {
            context,
            capacity,
            packing,
            index: Some(index),
            scratch: None,
            steps: None,
            dequant: None,
            pack: None,
            gate: None,
            failed: false,
        };
        let operation = (|| -> Result<()> {
            for (i, n) in sizes.into_iter().enumerate() {
                owner.index.as_mut().ok_or(Error::ContextPoisoned)?.buffers[i] = Some(context.allocate(n)?)
            }
            owner.scratch = Some(context.allocate(SCRATCH)?);
            owner.steps = Some(context.allocate(capacity * 16)?);
            let guard = context.enter().map_err(|e| {
                context.poison();
                context.retain_driver();
                e
            })?;
            let load = (|| -> Result<()> {
                owner.index.as_mut().ok_or(Error::ContextPoisoned)?.module =
                    Some(Module::load(INDEX, SELECT, POSTOPS, DECODE_POSTOPS)?);
                owner.dequant = Some(if crate::prefill_stage::fast_dequant() {
                    KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES)?
                } else {
                    KernelModule::load(
                        concat!(include_str!("../offline_native_dequant_f16.ptx"), "\0").as_bytes(),
                        &[
                            c"leleka_native_dequant_f16_q4_k",
                            c"leleka_native_dequant_f16_q5_k",
                            c"leleka_native_dequant_f16_q6_k",
                            c"leleka_native_dequant_f16_iq4_xs",
                        ],
                    )?
                });
                owner.pack = Some(KernelModule::load(
                    concat!(include_str!("../qsa_native_batch.ptx"), "\0").as_bytes(),
                    &[c"qsa_pack", c"qsa_gate_pack", c"qsa_scan_half"],
                )?);
                owner.gate = Some(KernelModule::load(GATE_PTX, &[c"qsa_prompt_device_gate"])?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poison();
                context.retain_driver()
            }
            combine(load, pop)?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = operation {
            let _ = owner.close();
            return Err(e);
        }
        Ok(owner)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.index.as_ref().is_none_or(QsaPromptIndexWorkspace::is_failed)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.index.as_ref().map_or(0, QsaPromptIndexWorkspace::allocated_bytes)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
            + self.steps.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(super) fn own(&self, b: &DeviceBuffer<'_>, bytes: usize, alignment: u64) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.len() != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, alignment)?;
        Ok(h)
    }
    pub(super) fn admit(
        &self,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
        w: &OriginalQsaPromptWeights<'_, 'ctx>,
        ws: &NativeBatchWorkspace<'_>,
    ) -> Result<([ffi::BufferHandle; 6], [ffi::BufferHandle; 4])> {
        if self.is_failed() || read.lease().is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !read.context_matches(self.context) {
            return Err(Error::ContextMismatch);
        }
        if !(1..=self.capacity).contains(&read.rows()) {
            return Err(Error::InvalidQwenShape);
        }
        ws.validate_context(self.context)?;
        let sizes = [
            512 * (2560 / 256) * native_block(w.kinds[0]),
            512 * (2560 / 256) * native_block(w.kinds[1]),
            12288 * (2560 / 256) * native_block(w.kinds[2]),
            128 * 2560 * 2,
            512 * 2560 * 2,
            2560 * (6144 / 256) * native_block(w.kinds[3]),
        ];
        let mut matrices = [self.own(w.projections[0], sizes[0], 2)?; 6];
        for (i, b) in w.projections.iter().enumerate() {
            matrices[i] = self.own(b, sizes[i], 2)?;
            ws.reject_alias(matrices[i], sizes[i])?;
        }
        let mut norms = [matrices[0]; 4];
        for (i, b) in w.norms.iter().enumerate() {
            let n = if i < 2 { 1024 } else { 512 };
            norms[i] = self.own(b, n, 4)?;
            ws.reject_alias(norms[i], n)?;
        }
        let mut all = Vec::new();
        all.try_reserve_exact(32).map_err(|_| Error::HostAllocation)?;
        for b in self
            .index
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .buffers
            .iter()
            .flatten()
            .chain(self.scratch.iter())
            .chain(self.steps.iter())
        {
            all.push((self.own(b, b.len(), 4)?, b.len()));
        }
        for (role, width) in [(S::MixedHalf, 5120), (S::MixedHigh, 5120), (S::Block, 10240)] {
            all.push((common(read, role, width)?, read.rows() * width));
        }
        if self.packing == QsaNativePacking::HighAndLow {
            all.push((common(read, S::MixedLow, 5120)?, read.rows() * 5120));
        }
        for (name, width) in [
            ("Kc", 2048),
            ("Vc", 2048),
            ("Qf", 49152),
            ("q", 24576),
            ("idx_raw", 512),
            ("q_idx", 2048),
            ("attn", 24576),
            ("attn_h", 12288),
            ("sel_ids", CAP * 4),
        ] {
            all.push((arena_span(read, name, width)?, read.rows() * width));
        }
        for (i, (h, n)) in all.iter().enumerate() {
            h.validate_projection_extent(*n, 2)?;
            ws.reject_alias(*h, *n)?;
            for (a, b) in &all[..i] {
                if h.overlaps(*n, *a, *b) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for (j, wh) in matrices.iter().enumerate() {
                if h.overlaps(*n, *wh, sizes[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for (j, wh) in norms.iter().enumerate() {
                if h.overlaps(*n, *wh, if j < 2 { 1024 } else { 512 }) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok((matrices, norms))
    }
}
