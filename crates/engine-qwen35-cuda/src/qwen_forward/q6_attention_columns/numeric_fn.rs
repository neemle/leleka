//! Moved out of the parent module by STRA-338: fn numeric, fn numeric_retained.

#[allow(unused_imports)]
use super::*;


pub(super) fn numeric<'ctx>(
    context: &'ctx Context<'ctx>,
    matrix: &DeviceBuffer<'_>,
    columns: &[f32],
    rows: usize,
    tokens: usize,
    modules: &super::super::chunk_modules::ChunkModules<'ctx>,
) -> Result<Box<[f32]>> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    {
        let failed = modules.failure_flag();
        use leleka_cuda_driver::q6_layer_preview::Prepared;
        if failed.get() {
            #[cfg(test)]
            eprintln!(
                "PUBLIC CUDA stage=q6-shared-fence rows={rows} columns={tokens} allocated={} budget={} context_poisoned={}",
                context.allocated_bytes(),
                context.budget_bytes(),
                context.is_poisoned()
            );
            return Err(Error::CudaExecution);
        }
        if context
            .allocated_bytes()
            .checked_add(128 * 1024 * 1024)
            .is_none_or(|value| value > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        let batch = modules.q6(context)?;
        let mut x: Option<DeviceBuffer<'ctx>> = None;
        let mut q: Option<Prepared<'ctx>> = None;
        let mut y: Option<DeviceBuffer<'ctx>> = None;
        #[cfg(test)]
        let mut driver_stage = "q6-input-upload";
        let operation = (|| {
            x = Some(super::super::qsa_index::upload(context, columns)?);
            #[cfg(test)]
            {
                driver_stage = "q6-output-allocate";
            }
            y = Some(
                context
                    .allocate(
                        tokens
                            .checked_mul(rows)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or(Error::Overflow)?,
                    )
                    .map_err(driver_error)?,
            );
            let engine = &*batch;
            #[cfg(test)]
            {
                driver_stage = "q6-quantize";
            }
            q = Some(
                engine
                    .prepare(
                        x.as_ref().ok_or(Error::IdentityMismatch)?,
                        rows,
                        2560,
                        tokens,
                    )
                    .map_err(driver_error)?,
            );
            #[cfg(test)]
            {
                driver_stage = "q6-project";
            }
            engine
                .project(
                    matrix,
                    q.as_ref().ok_or(Error::IdentityMismatch)?,
                    y.as_mut().ok_or(Error::IdentityMismatch)?,
                )
                .map_err(driver_error)?;
            #[cfg(test)]
            {
                driver_stage = "q6-output-download";
            }
            download(
                y.as_ref().ok_or(Error::IdentityMismatch)?,
                tokens.checked_mul(rows).ok_or(Error::Overflow)?,
            )
        })();
        #[cfg(test)]
        if let Err(error) = &operation {
            eprintln!(
                "PUBLIC CUDA stage={driver_stage} rows={rows} columns={tokens} allocated={} budget={} shared_failed={} context_poisoned={} error={error:?}",
                context.allocated_bytes(),
                context.budget_bytes(),
                failed.get(),
                context.is_poisoned()
            );
        }
        if matches!(operation, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        let mut cleanup = Ok(());
        for buffer in [y.take(), x.take()].into_iter().flatten() {
            if let Err(error) = buffer.release() {
                #[cfg(test)]
                eprintln!(
                    "PUBLIC CUDA stage=q6-buffer-release rows={rows} columns={tokens} error={error:?}"
                );
                failed.set(true);
                if cleanup.is_ok() {
                    cleanup = Err(driver_error(error));
                }
            }
        }
        if let Some(prepared) = q.take()
            && let Err(error) = prepared.close()
        {
            #[cfg(test)]
            eprintln!(
                "PUBLIC CUDA stage=q6-prepared-close rows={rows} columns={tokens} error={error:?}"
            );
            failed.set(true);
            if cleanup.is_ok() {
                cleanup = Err(driver_error(error));
            }
        }
        operation.and_then(|output| cleanup.map(|()| output))
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    {
        let _ = (context, matrix, columns, rows, tokens, modules);
        Err(Error::Unsupported(Stage::Executor))
    }
}

// Identical admission, quantization and Q6 projection as `numeric`; the only
// difference is the end: the completed whole output allocation is returned
// un-downloaded (and un-scanned: the queued row scans its own range), while the
// input upload and the prepared activation are closed exactly as before.
pub(super) fn numeric_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    matrix: &DeviceBuffer<'_>,
    columns: &[f32],
    rows: usize,
    tokens: usize,
    modules: &super::super::chunk_modules::ChunkModules<'ctx>,
) -> Result<DeviceBuffer<'ctx>> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    {
        let failed = modules.failure_flag();
        use leleka_cuda_driver::q6_layer_preview::Prepared;
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        if context
            .allocated_bytes()
            .checked_add(128 * 1024 * 1024)
            .is_none_or(|value| value > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        let batch = modules.q6(context)?;
        let mut x: Option<DeviceBuffer<'ctx>> = None;
        let mut q: Option<Prepared<'ctx>> = None;
        let mut y: Option<DeviceBuffer<'ctx>> = None;
        let operation = (|| {
            x = Some(super::super::qsa_index::upload(context, columns)?);
            y = Some(
                context
                    .allocate(
                        tokens
                            .checked_mul(rows)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or(Error::Overflow)?,
                    )
                    .map_err(driver_error)?,
            );
            let engine = &*batch;
            q = Some(
                engine
                    .prepare(
                        x.as_ref().ok_or(Error::IdentityMismatch)?,
                        rows,
                        2560,
                        tokens,
                    )
                    .map_err(driver_error)?,
            );
            engine
                .project(
                    matrix,
                    q.as_ref().ok_or(Error::IdentityMismatch)?,
                    y.as_mut().ok_or(Error::IdentityMismatch)?,
                )
                .map_err(driver_error)
        })();
        if matches!(operation, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        let mut cleanup = Ok(());
        if let Some(buffer) = x.take()
            && let Err(error) = buffer.release()
        {
            failed.set(true);
            cleanup = Err(driver_error(error));
        }
        if let Some(prepared) = q.take()
            && let Err(error) = prepared.close()
        {
            failed.set(true);
            if cleanup.is_ok() {
                cleanup = Err(driver_error(error));
            }
        }
        // The output is kept only when the projection AND every cleanup were
        // clean; otherwise it is released here and the primary error returned.
        match operation.and(cleanup) {
            Ok(()) => y.take().ok_or(Error::IdentityMismatch),
            Err(primary) => {
                if let Some(buffer) = y.take()
                    && buffer.release().is_err()
                {
                    failed.set(true);
                }
                Err(primary)
            }
        }
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    {
        let _ = (context, matrix, columns, rows, tokens, modules);
        Err(Error::Unsupported(Stage::Executor))
    }
}
