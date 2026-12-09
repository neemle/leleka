//! The EXPERIMENTAL tensor-core scan of the prompt GDN recurrence, device-owner side (`LELEKA_PREFILL_GDN_TC`, off
//! by default; kernels and launch list: `gdn_prefill_tc.rs` / `gdn_prefill_tc.cu`, ledger row U1). It loads the
//! sealed module once, reads the device, and decides once whether this device takes the scan. Nothing here
//! allocates: the scan runs in the dequantization scratch the owner already holds, which is idle during the
//! recurrence (every command of a run is on one stream; the projections' dequantization wrote it before and the
//! output projection's rewrites it after), so it costs no device memory and the prefill budget is unchanged.

#[cfg(test)]
use super::GdnPromptOptions;
use super::{Error, KernelArguments, KernelModule, OriginalGdnPromptDevice, Result, combine};
use crate::gdn_prefill_tc as tc;
use crate::ple_batch_ffi::LinearLaunch;

/// The loaded module and the plan the device admitted.
pub(in super::super) struct TensorCoreScan {
    pub(super) module: KernelModule,
    pub(super) plan: tc::ScanPlan,
}

/// `Off` until asked for; `Pending` until the first run decides; then `Ready` or `Refused` for good.
pub(in super::super) enum TensorCoreState {
    Off,
    Pending,
    Ready(TensorCoreScan),
    Refused,
}

impl TensorCoreState {
    pub(in super::super) fn new(requested: bool) -> Self {
        if requested { Self::Pending } else { Self::Off }
    }
    /// The plan of the scan when this device runs it.
    pub(super) fn plan(&self) -> Option<tc::ScanPlan> {
        match self {
            Self::Ready(scan) => Some(scan.plan),
            _ => None,
        }
    }
}

impl<'ctx> OriginalGdnPromptDevice<'ctx> {
    /// Decides once, before the first command list of the device is recorded. A device that does not fit the scan
    /// (or a module that does not load) keeps the sequential kernel and says so once on stderr; only a context
    /// failure is an error.
    pub(in super::super) fn prepare_tensor_core(&mut self) -> Result<()> {
        if !matches!(self.tensor_core, TensorCoreState::Pending) {
            return Ok(());
        }
        let guard = self.context.enter()?;
        let probed = combine(Self::probe_tensor_core(self.widths().scratch_bytes()), guard.finish());
        if probed.is_err() {
            self.fail_context();
        }
        self.tensor_core = match probed? {
            Ok(scan) => {
                Self::say_tensor_core_taken(&scan.plan);
                TensorCoreState::Ready(scan)
            }
            Err(why) => {
                eprintln!("leleka: LELEKA_PREFILL_GDN_TC=1 requested, the sequential GDN recurrence stays: {why}");
                TensorCoreState::Refused
            }
        };
        Ok(())
    }
    fn say_tensor_core_taken(plan: &tc::ScanPlan) {
        eprintln!(
            "leleka: LELEKA_PREFILL_GDN_TC=1 (EXPERIMENTAL, LOSSY): the prompt GDN recurrence of runs of {} tokens \
             and more runs on the tensor cores ({} value tile(s) a head, {} chunks of {} tokens a super-block)",
            tc::MIN_TOKENS,
            plan.tiles(),
            plan.chunks(),
            tc::CHUNK_TOKENS
        );
    }
    /// Loads the module and reads the device (the context is current). `Err(reason)` inside is a refusal, not a
    /// failure.
    fn probe_tensor_core(scratch: usize) -> Result<std::result::Result<TensorCoreScan, String>> {
        let set = crate::arch_ptx::active_kernel_set();
        if set.absent.contains(&leleka_model_profile::SpecialisedKernel::GdnPrefillTensorCore) {
            return Ok(Err(format!("kernel set {} has no tensor-core scan", set.id)));
        }
        if let Err(e) = tc::admit() {
            return Ok(Err(format!("the sealed PTX does not match its pin ({e:?})")));
        }
        let module = match KernelModule::load(tc::PTX, tc::ENTRIES) {
            Ok(m) => m,
            Err(e) => return Ok(Err(format!("the module does not load on this device ({e:?})"))),
        };
        let geometry = module.device_geometry()?;
        Ok(match tc::plan(true, geometry, scratch) {
            Ok(plan) => Ok(TensorCoreScan { module, plan }),
            Err(refusal) => {
                module.close()?;
                Err(refusal.to_string())
            }
        })
    }
    /// Closes the scan's module (the owner's `close_inner`).
    pub(in super::super) fn release_tensor_core(&mut self) -> Result<()> {
        match std::mem::replace(&mut self.tensor_core, TensorCoreState::Refused) {
            TensorCoreState::Ready(scan) => self.release_stage(scan.module),
            _ => Ok(()),
        }
    }
    /// One command of the scan on the batch stream: `(entry, grid, block, dynamic shared bytes)`.
    pub(in super::super) fn launch_tensor_core(
        &self,
        blas: &crate::ple_batch_ffi::Blas,
        (entry, grid, block, smem): (usize, u32, u32, u32),
        args: &mut KernelArguments,
    ) -> Result<()> {
        let TensorCoreState::Ready(scan) = &self.tensor_core else { return Err(Error::ContextPoisoned) };
        scan.module.launch_dynamic(entry, LinearLaunch::new(grid, block, blas.stream()), smem, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scan_is_off_unless_the_options_ask_for_it() {
        assert!(!GdnPromptOptions::default().tensor_core_scan);
        assert!(matches!(TensorCoreState::new(false), TensorCoreState::Off));
        assert!(matches!(TensorCoreState::new(true), TensorCoreState::Pending));
        for state in [TensorCoreState::Off, TensorCoreState::Pending, TensorCoreState::Refused] {
            assert!(state.plan().is_none(), "only a Ready scan has a plan");
        }
    }
}
