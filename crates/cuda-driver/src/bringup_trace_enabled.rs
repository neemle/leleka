//! Driver bring-up core: Driver::load/device, Device::create_context and the Context constructor, the poison flag
//! (PoisonCell) with its trace, the prompt-sync trace guard, and the scratch release of RoutedGateUpQ8.

use super::{
    Cell, Context, Device, Driver, Error, PoisonCell, PromptSyncTrace, Rc, Result, RoutedGateUpQ8, ffi, qwen_dispatch,
};
use leleka_cuda_model::serving_context::ServingContext;
use std::io::Write;

impl PromptSyncTrace {
    pub fn enter() -> Self {
        #[cfg(windows)]
        libc::cuda_trace_set_sync(true);
        Self(())
    }
}
impl Drop for PromptSyncTrace {
    fn drop(&mut self) {
        #[cfg(windows)]
        libc::cuda_trace_set_sync(false);
    }
}

pub(super) fn combine<T>(primary: Result<T>, secondary: Result<()>) -> Result<T> {
    match (primary, secondary) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(primary), Err(secondary)) => {
            Err(Error::Multiple { primary: Box::new(primary), secondary: Box::new(secondary) })
        }
    }
}
pub(super) fn valid_size(bytes: usize) -> Result<()> {
    if bytes == 0 || bytes > isize::MAX as usize { Err(Error::InvalidSize) } else { Ok(()) }
}
impl Driver {
    /// Resolve the entire fixed ABI before initializing CUDA.
    pub fn load() -> Result<Self> {
        let api = Rc::new(ffi::Api::load()?);
        api.init()?;
        let version = api.version()?;
        Ok(Self { api, version })
    }
    pub fn version(&self) -> i32 {
        self.version
    }
    pub fn device(&self, ordinal: i32) -> Result<Device<'_>> {
        if ordinal < 0 {
            return Err(Error::InvalidOrdinal);
        }
        Ok(Device { driver: self, handle: self.api.device(ordinal)?, ordinal })
    }
}
impl<'driver> Device<'driver> {
    /// A context of the trained serving context (262144 cells, identity RoPE); the serving engine creates its
    /// contexts with [`Device::create_context_serving`].
    pub fn create_context(&self, byte_budget: usize) -> Result<Context<'driver>> {
        self.create_context_serving(byte_budget, ServingContext::trained())
    }
    /// A context whose buffers are sized and whose rotating kernels are parameterized for `serving`.
    pub fn create_context_serving(&self, byte_budget: usize, serving: ServingContext) -> Result<Context<'driver>> {
        valid_size(byte_budget)?;
        let api = &self.driver.api;
        let handle = api.create(self.handle)?;
        let restore =
            api.pop().and_then(|popped| if popped == handle { Ok(()) } else { Err(Error::UnexpectedContext) });
        if let Err(error) = restore {
            let cleanup = api.destroy(handle);
            if cleanup.is_err() {
                // The driver may still own a live context; keep its ABI loaded.
                std::mem::forget(Rc::clone(api));
            }
            return combine(Err(error), cleanup);
        }
        let mut context = Context::fresh(self.driver, handle, self.ordinal, byte_budget);
        context.retained.serving = serving;
        crate::arch_ptx::select_kernel_set(serving.kernel_set);
        Ok(context)
    }
}
impl<'driver> Context<'driver> {
    pub(super) fn fresh(driver: &'driver Driver, handle: ffi::ContextHandle, ordinal: i32, budget: usize) -> Self {
        Context {
            driver,
            handle: Some(handle),
            ordinal,
            budget,
            allocated: Cell::new(0),
            poisoned: PoisonCell::new(false),
            vector_add_kernel: Cell::new(None),
            matvec_kernel: Cell::new(None),
            q5_k_kernel: Cell::new(None),
            q6_k_kernel: Cell::new(None),
            common_quantizer: Cell::new(None),
            grouped_iq3: Cell::new(None),
            grouped_iq2: Cell::new(None),
            grouped_iq3_s: Cell::new(None),
            grouped_iq4_xs: Cell::new(None),
            grouped_iq3_s_nc4: Cell::new(None),
            grouped_iq4_xs_nc4: Cell::new(None),
            grouped_swiglu: Cell::new(None),
            grouped_down_iq4: Cell::new(None),
            grouped_down_q2: Cell::new(None),
            gr_read_guard_kernel: Cell::new(None),
            projection_kernels: std::array::from_fn(|_| Cell::new(None)),
            qwen_kernels: qwen_dispatch::Cache::new(),
            kar_levels: Cell::new(None),
            experimental: std::array::from_fn(|_| Cell::new(None)),
            retained: crate::prompt_sync_trace_types::Retained::new(ServingContext::trained()),
        }
    }
}
impl PoisonCell {
    pub(crate) fn new(v: bool) -> Self {
        Self(Cell::new(v))
    }
    pub(crate) fn get(&self) -> bool {
        self.0.get()
    }
    /// The writer of the sticky flag. The first `true` of a context prints one `leleka-serve context poison:` line
    /// naming the call site that wrote it: once the flag is set every later CUDA call in the process refuses, and
    /// until STRA-507 nothing said who wrote it, when, or with what was still outstanding.
    #[track_caller]
    pub(crate) fn set(&self, v: bool) {
        self.write(v, "", "", "", std::panic::Location::caller());
    }
    /// `set(true)` by a writer that can say why it gave up and what was still outstanding on the device when it did.
    pub(crate) fn poison_at(&self, reason: &str, phase: &str, outstanding: &str, site: &std::panic::Location<'_>) {
        self.write(true, reason, phase, outstanding, site);
    }
    /// One line per context, at the transition: a later poison of a poisoned context names nothing new. Whether this
    /// call is that transition is what it returns, so the rule itself has a test.
    fn write(&self, v: bool, reason: &str, phase: &str, outstanding: &str, site: &std::panic::Location<'_>) -> bool {
        let first = v && !self.0.get();
        if first {
            let line = poison_line(reason, phase, &format!("{}:{}", site.file(), site.line()), outstanding);
            let _ = writeln!(std::io::stderr().lock(), "{line}");
            if crate::settings::var_os("LELEKA_TRACE_POISON").is_some() {
                crate::bringup_trace!(
                    "DBG context poisoned here:
{}",
                    std::backtrace::Backtrace::force_capture()
                );
            }
        }
        self.0.set(v);
        first
    }
}

/// What the first poison of a context prints: why the writer gave up, which call site wrote the flag, and what was
/// still outstanding. A writer that cannot say something leaves that field out rather than guessing; no request
/// content is ever part of the line.
pub(crate) fn poison_line(reason: &str, phase: &str, site: &str, outstanding: &str) -> String {
    let mut line = String::from("leleka-serve context poison:");
    for (field, value) in [("reason", reason), ("phase", phase), ("site", site), ("outstanding", outstanding)] {
        if !value.is_empty() {
            line.push_str(&format!(" {field}={value}"));
        }
    }
    line
}

impl RoutedGateUpQ8<'_> {
    /// Consume the owner and report its one scratch release attempt.
    pub fn close(mut self) -> Result<()> {
        self.release()
    }
    pub(super) fn release(&mut self) -> Result<()> {
        let Some(scratch) = self.scratch.take() else {
            return Ok(());
        };
        if scratch.context.poisoned.get() {
            // Unknown work retains the allocation and charge until containment
            // by context destruction; no free against an uncertain context.
            std::mem::forget(scratch);
            return Err(Error::ContextPoisoned);
        }
        scratch.release()
    }
}
impl Drop for RoutedGateUpQ8<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

#[cfg(test)]
mod poison_tests {
    use super::PoisonCell;

    // STRA-507: the engine log said only `ContextPoisoned`, repeated down the whole chain of the teardown. The line
    // has to name the site that set the flag and what it found there.
    #[test]
    fn the_poison_line_names_the_reason_the_site_and_what_was_outstanding() {
        let line = super::poison_line(
            "the bounded 5 s drain found a stream that never idled",
            "verifier.close",
            "crates/cuda-driver/src/original_verify/schedule/verifier_logits_diagnostics_close.rs:166",
            "window_ready=true commit_pending=false graphs_in_flight=2",
        );
        assert!(line.starts_with("leleka-serve context poison: "), "{line}");
        assert!(line.contains("reason=the bounded 5 s drain found a stream that never idled"), "{line}");
        assert!(line.contains("phase=verifier.close"), "{line}");
        assert!(line.contains("site=crates/cuda-driver/src/original_verify"), "{line}");
        assert!(line.ends_with("outstanding=window_ready=true commit_pending=false graphs_in_flight=2"), "{line}");
        // a writer that knows only where it stands still says that, and invents nothing else
        assert_eq!(
            super::poison_line("", "", "crates/cuda-driver/src/context.rs:120", ""),
            "leleka-serve context poison: site=crates/cuda-driver/src/context.rs:120"
        );
    }

    #[test]
    fn only_the_call_that_poisons_the_context_is_the_one_that_prints() {
        let cell = PoisonCell::new(false);
        let site = std::panic::Location::caller();
        assert!(cell.write(true, "first", "", "", site), "the transition prints");
        assert!(cell.get());
        assert!(!cell.write(true, "again", "", "", site), "a poisoned context gains no second line");
        let healthy = PoisonCell::new(false);
        assert!(!healthy.write(false, "", "", "", site), "clearing the flag is not a poison");
        assert!(!healthy.get());
    }
}
