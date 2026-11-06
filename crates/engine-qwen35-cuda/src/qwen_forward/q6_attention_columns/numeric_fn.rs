//! Moved out of the parent module by STRA-338: fn numeric, fn numeric_retained.

#[allow(unused_imports)]
use super::*;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::q6_layer_preview::{Batch, Prepared};

/// The three buffers of one Q6 column projection: the input upload, the quantized activation and the output.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[derive(Default)]
struct Q6Buffers<'ctx> {
    x: Option<DeviceBuffer<'ctx>>,
    q: Option<Prepared<'ctx>>,
    y: Option<DeviceBuffer<'ctx>>,
}

/// One Q6 column projection: `tokens` columns of 2560 values through a `rows`-row matrix.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
struct Q6Job<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    matrix: &'a DeviceBuffer<'a>,
    columns: &'a [f32],
    rows: usize,
    tokens: usize,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> Q6Job<'_, 'ctx> {
    /// The refusal of a projection after the shared fence failed.
    fn fence_refusal(&self) -> Error {
        #[cfg(test)]
        eprintln!(
            "PUBLIC CUDA stage=q6-shared-fence rows={} columns={} allocated={} budget={} context_poisoned={}",
            self.rows,
            self.tokens,
            self.context.allocated_bytes(),
            self.context.budget_bytes(),
            self.context.is_poisoned()
        );
        Error::CudaExecution
    }
    fn admit_budget(&self) -> Result<()> {
        let context = self.context;
        if context.allocated_bytes().checked_add(128 * 1024 * 1024).is_none_or(|value| value > context.budget_bytes()) {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    /// Upload, allocate, quantize and project; `mark` is told which step is about to run.
    fn project(
        &self,
        buffers: &mut Q6Buffers<'ctx>,
        engine: &Batch<'ctx>,
        mark: &mut impl FnMut(&'static str),
    ) -> Result<()> {
        let (context, rows, tokens) = (self.context, self.rows, self.tokens);
        buffers.x = Some(super::super::qsa_index::upload(context, self.columns)?);
        mark("q6-output-allocate");
        buffers.y = Some(
            context
                .allocate(tokens.checked_mul(rows).and_then(|n| n.checked_mul(4)).ok_or(Error::Overflow)?)
                .map_err(driver_error)?,
        );
        mark("q6-quantize");
        let x = buffers.x.as_ref().ok_or(Error::IdentityMismatch)?;
        buffers.q = Some(engine.prepare(x, rows, 2560, tokens).map_err(driver_error)?);
        mark("q6-project");
        let (q, y) = (buffers.q.as_ref().ok_or(Error::IdentityMismatch)?, buffers.y.as_mut());
        engine.project(self.matrix, q, y.ok_or(Error::IdentityMismatch)?).map_err(driver_error)
    }
    /// The projection read back to the host.
    fn download(&self, buffers: &mut Q6Buffers<'ctx>, engine: &Batch<'ctx>, failed: &Cell<bool>) -> Result<Box<[f32]>> {
        #[cfg(test)]
        let mut driver_stage = "q6-input-upload";
        #[cfg(test)]
        let mut mark = |stage: &'static str| driver_stage = stage;
        #[cfg(not(test))]
        let mut mark = |_stage: &'static str| {};
        let operation = (|| {
            self.project(buffers, engine, &mut mark)?;
            mark("q6-output-download");
            let count = self.tokens.checked_mul(self.rows).ok_or(Error::Overflow)?;
            download(buffers.y.as_ref().ok_or(Error::IdentityMismatch)?, count)
        })();
        #[cfg(test)]
        if let Err(error) = &operation {
            eprintln!(
                "PUBLIC CUDA stage={driver_stage} rows={} columns={} allocated={} budget={} shared_failed={} \
                 context_poisoned={} error={error:?}",
                self.rows,
                self.tokens,
                self.context.allocated_bytes(),
                self.context.budget_bytes(),
                failed.get(),
                self.context.is_poisoned()
            );
        }
        let _ = failed;
        operation
    }
    /// Releases the upload (and the output when `release_output`) and closes the activation; every failure marks the
    /// shared fence failed, the first one is returned.
    fn close(&self, buffers: &mut Q6Buffers<'ctx>, failed: &Cell<bool>, release_output: bool) -> Result<()> {
        let mut cleanup = Ok(());
        let mut settle = |what: &'static str, result: std::result::Result<(), leleka_cuda_driver::Error>| {
            if let Err(error) = result {
                #[cfg(test)]
                if release_output {
                    eprintln!("PUBLIC CUDA stage={what} rows={} columns={} error={error:?}", self.rows, self.tokens);
                }
                let _ = what;
                failed.set(true);
                if cleanup.is_ok() {
                    cleanup = Err(driver_error(error));
                }
            }
        };
        let output = if release_output { buffers.y.take() } else { None };
        for buffer in [output, buffers.x.take()].into_iter().flatten() {
            settle("q6-buffer-release", buffer.release());
        }
        if let Some(prepared) = buffers.q.take() {
            settle("q6-prepared-close", prepared.close());
        }
        cleanup
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn numeric<'ctx>(
    context: &'ctx Context<'ctx>,
    matrix: &DeviceBuffer<'_>,
    columns: &[f32],
    rows: usize,
    tokens: usize,
    modules: &super::super::chunk_modules::ChunkModules<'ctx>,
) -> Result<Box<[f32]>> {
    let job = Q6Job { context, matrix, columns, rows, tokens };
    let failed = modules.failure_flag();
    if failed.get() {
        return Err(job.fence_refusal());
    }
    job.admit_budget()?;
    let batch = modules.q6(context)?;
    let mut buffers = Q6Buffers::default();
    let operation = job.download(&mut buffers, &batch, failed);
    if matches!(operation, Err(Error::CudaExecution)) {
        failed.set(true);
    }
    let cleanup = job.close(&mut buffers, failed, true);
    operation.and_then(|output| cleanup.map(|()| output))
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(super) fn numeric<'ctx>(
    context: &'ctx Context<'ctx>,
    matrix: &DeviceBuffer<'_>,
    columns: &[f32],
    rows: usize,
    tokens: usize,
    modules: &super::super::chunk_modules::ChunkModules<'ctx>,
) -> Result<Box<[f32]>> {
    let _ = (context, matrix, columns, rows, tokens, modules);
    Err(Error::Unsupported(Stage::Executor))
}

// Identical admission, quantization and Q6 projection as `numeric`; the only
// difference is the end: the completed whole output allocation is returned
// un-downloaded (and un-scanned: the queued row scans its own range), while the
// input upload and the prepared activation are closed exactly as before.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn numeric_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    matrix: &DeviceBuffer<'_>,
    columns: &[f32],
    rows: usize,
    tokens: usize,
    modules: &super::super::chunk_modules::ChunkModules<'ctx>,
) -> Result<DeviceBuffer<'ctx>> {
    let job = Q6Job { context, matrix, columns, rows, tokens };
    let failed = modules.failure_flag();
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    job.admit_budget()?;
    let batch = modules.q6(context)?;
    let mut buffers = Q6Buffers::default();
    let operation = job.project(&mut buffers, &batch, &mut |_stage| {});
    if matches!(operation, Err(Error::CudaExecution)) {
        failed.set(true);
    }
    let cleanup = job.close(&mut buffers, failed, false);
    keep_output(buffers.y.take(), operation.and(cleanup), failed)
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(super) fn numeric_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    matrix: &DeviceBuffer<'_>,
    columns: &[f32],
    rows: usize,
    tokens: usize,
    modules: &super::super::chunk_modules::ChunkModules<'ctx>,
) -> Result<DeviceBuffer<'ctx>> {
    let _ = (context, matrix, columns, rows, tokens, modules);
    Err(Error::Unsupported(Stage::Executor))
}

/// The output is kept only when the projection AND every cleanup were
/// clean; otherwise it is released here and the primary error returned.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn keep_output<'ctx>(
    output: Option<DeviceBuffer<'ctx>>,
    outcome: Result<()>,
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    match outcome {
        Ok(()) => output.ok_or(Error::IdentityMismatch),
        Err(primary) => {
            if let Some(buffer) = output
                && buffer.release().is_err()
            {
                failed.set(true);
            }
            Err(primary)
        }
    }
}
