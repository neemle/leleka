//! Moved out of the parent module by STRA-338: impl OriginalQsaPromptDevice.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub(super) fn new_resident(
        context: &'ctx Context<'ctx>,
        capacity: usize,
        packing: QsaNativePacking,
    ) -> Result<Self> {
        let required = OriginalQsaResidentPromptDevice::device_bytes(capacity)?
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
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
        for n in &mut sizes[..4] {
            *n = 4;
        }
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
}
