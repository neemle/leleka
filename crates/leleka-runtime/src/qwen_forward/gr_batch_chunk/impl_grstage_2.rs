//! Moved out of the parent module by STRA-338: impl GrStage.

#[allow(unused_imports)]
use super::*;

impl GrStage {
    pub(in crate::qwen_forward) fn prepare_detached_batch_injection(
        binding: &ModelBinding,
        owner: DetachedGrRead,
        block: &[f32],
        identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrBatchRow> {
        let ready = owner.into_ffn_ready(binding, txn)?;
        if ready.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        validate_values(block, 2560)?;
        let mut saved = Vec::new();
        saved
            .try_reserve_exact(2560)
            .map_err(|_| Error::InputAllocation)?;
        saved.extend_from_slice(block);
        Ok(GrBatchRow {
            ready,
            block: saved.into_boxed_slice(),
        })
    }
    pub(in crate::qwen_forward) fn prepare_batch_injection(
        binding: &ModelBinding,
        owner: GrRead<'_, '_>,
        block: &[f32],
        block_identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrBatchRow> {
        if owner.injected {
            return Err(Error::IdentityMismatch);
        }
        let read = &owner.ready;
        txn.validate_binding(&binding.identity())?;
        read.validate_origin(
            &binding.identity(),
            GrRole::Ffn(read.identity.layer().get()),
        )?;
        read.identity
            .validate(txn.token(), txn.position(), read.identity.layer())?;
        if read.identity != block_identity {
            return Err(Error::IdentityMismatch);
        }
        validate_streams(&read.streams)?;
        validate_values(&read.inject, 4)?;
        validate_values(block, 2560)?;
        let context = txn.cuda_context()?;
        if let Some(scratch) = owner.scratch.as_ref() {
            if !scratch.binding.matches(&read.binding) {
                return Err(Error::IdentityMismatch);
            }
            scratch.buffer(context)?;
        }
        let mut saved = Vec::new();
        saved
            .try_reserve_exact(2560)
            .map_err(|_| Error::InputAllocation)?;
        saved.extend_from_slice(block);
        // End the exclusive residual scratch lease. The immutable host ready
        // producer retains the exact original bytes for the batch injection.
        Ok(GrBatchRow {
            ready: owner.ready,
            block: saved.into_boxed_slice(),
        })
    }
    pub(in crate::qwen_forward) fn inject_batch(
        binding: &ModelBinding,
        context: &Context<'_>,
        rows: Vec<GrBatchRow>,
        cache: &DenseWeightCache<'_>,
    ) -> Result<Vec<InjectedResidual>> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Gr,
        );
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        if !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        let role = rows[0].ready.role;
        let layer = rows[0].ready.identity.layer();
        let first = rows[0].ready.identity.position().get();
        let mut streams = Vec::new();
        let mut blocks = Vec::new();
        let mut injects = Vec::new();
        streams
            .try_reserve_exact(rows.len() * 10240)
            .map_err(|_| Error::InputAllocation)?;
        blocks
            .try_reserve_exact(rows.len() * 2560)
            .map_err(|_| Error::InputAllocation)?;
        injects
            .try_reserve_exact(rows.len() * 4)
            .map_err(|_| Error::InputAllocation)?;
        for (i, row) in rows.iter().enumerate() {
            row.ready.validate_origin(&binding.identity(), role)?;
            if row.ready.identity.layer() != layer
                || row.ready.identity.position().get() != first + i as u64
            {
                return Err(Error::IdentityMismatch);
            }
            validate_streams(&row.ready.streams)?;
            validate_values(&row.block, 2560)?;
            validate_values(&row.ready.inject, 4)?;
            streams.extend_from_slice(&row.ready.streams);
            blocks.extend_from_slice(&row.block);
            injects.extend_from_slice(&row.ready.inject);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            let shape = match rows.len() {
                1 => Some(leleka_cuda_driver::GrBatchInjectShape::T1),
                2 => Some(leleka_cuda_driver::GrBatchInjectShape::T2),
                3 => Some(leleka_cuda_driver::GrBatchInjectShape::T3),
                _ => None,
            };
            let queued = if let Some(shape) = shape
                && let Some(mut workspace) = cache.gr_batch_workspace(binding, context)?
            {
                let result = workspace
                    .inject(context, shape, &streams, &blocks, &injects)
                    .map_err(|error| match error {
                        leleka_cuda_driver::Error::InvalidDriverValue(
                            "GR batch injection finite input",
                        ) => Error::NonFinite,
                        other => driver_error(other),
                    });
                if workspace.is_failed() || context.is_poisoned() {
                    failed.set(true);
                }
                Some(result)
            } else {
                None
            };
            // The exclusive scratch lease ends before host finite validation
            // or publication of any original row capability.
            if let Some(values) = queued {
                let values = values?;
                if values.len() != rows.len() * 10240 {
                    return Err(Error::InvalidDimension);
                }
                validate_values(&values, rows.len() * 10240)?;
                let mut completed = Vec::new();
                completed
                    .try_reserve_exact(rows.len())
                    .map_err(|_| Error::InputAllocation)?;
                for (row, column) in rows.into_iter().zip(values.as_chunks::<10240>().0) {
                    let mut copied = Vec::new();
                    copied
                        .try_reserve_exact(10240)
                        .map_err(|_| Error::InputAllocation)?;
                    copied.extend_from_slice(column);
                    completed.push(InjectedResidual::from_candidates(
                        row.ready.identity,
                        row.ready.binding,
                        row.ready.role,
                        copied.into_boxed_slice(),
                    )?);
                }
                cache.retained_context(binding, context)?;
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                cache.test_record_gr_batch_completed(binding, context)?;
                return Ok(completed);
            }
        }
        admit_budget(context, rows.len() * (2 * 40960 + 10240 + 16))?;
        let (mut residual, mut output, mut injection, mut candidate) = (None, None, None, None);
        let result = (|| {
            residual = Some(upload_f32(context, &streams)?);
            output = Some(upload_f32(context, &blocks)?);
            injection = Some(upload_f32(context, &injects)?);
            candidate = Some(context.allocate(rows.len() * 40960).map_err(driver_error)?);
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            cache
                .chunk_modules(binding, context)?
                .gr(context)?
                .inject(
                    rows.len(),
                    residual.as_ref().ok_or(Error::CudaExecution)?,
                    output.as_ref().ok_or(Error::CudaExecution)?,
                    injection.as_ref().ok_or(Error::CudaExecution)?,
                    candidate.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error)?;
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
            context
                .gr_batch_inject_residual_f32(
                    rows.len(),
                    residual.as_ref().ok_or(Error::CudaExecution)?,
                    output.as_ref().ok_or(Error::CudaExecution)?,
                    injection.as_ref().ok_or(Error::CudaExecution)?,
                    candidate.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error)?;
            let values = download_f32(
                candidate.as_ref().ok_or(Error::CudaExecution)?,
                rows.len() * 10240,
            )?;
            let mut completed = Vec::new();
            completed
                .try_reserve_exact(rows.len())
                .map_err(|_| Error::InputAllocation)?;
            for (row, column) in rows.into_iter().zip(values.as_chunks::<10240>().0) {
                let mut copied = Vec::new();
                copied
                    .try_reserve_exact(10240)
                    .map_err(|_| Error::InputAllocation)?;
                copied.extend_from_slice(column);
                completed.push(InjectedResidual::from_candidates(
                    row.ready.identity,
                    row.ready.binding,
                    row.ready.role,
                    copied.into_boxed_slice(),
                )?);
            }
            Ok(completed)
        })();
        // Attempt every owned release even after a CUDA or finite refusal.
        let mut cleanup = Ok(());
        for buffer in [candidate, injection, output, residual]
            .into_iter()
            .flatten()
        {
            let released = buffer.release().map_err(driver_error);
            if cleanup.is_ok() {
                cleanup = released;
            }
        }
        if cleanup.is_err() || matches!(result, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        result.and_then(|value| cleanup.map(|()| value))
    }
}
