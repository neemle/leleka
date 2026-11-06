//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;
use leleka_cuda_driver::Driver;

#[test]
#[ignore = "Root-only changed persistent GR outputs, no model/old-suite replay"]
fn original_first_fixed_outputs_repeat_overwrite_abort_and_cleanup() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_GR_OUTPUT_WORKSPACE").as_deref(),
        Ok("yes")
    );
    let driver = Driver::load().expect("actual driver");
    let device = driver.device(0).expect("device");
    let context = device
        .create_context(160 * 1024 * 1024)
        .expect("bounded context");
    let foreign = device
        .create_context(160 * 1024 * 1024)
        .expect("foreign context");
    let binding = BindingIdentity::test_identity(); // CPU owner tag, NOT actual ModelBinding.
    let failed = Rc::new(Cell::new(false));
    let mut scratch = None;
    let mut matrices = Vec::new();
    let operation: Result<(usize, usize, usize)> = (|| {
        scratch = Some(RefCell::new(GrScratch::new_identity(
            binding.clone(),
            &context,
            failed.clone(),
        )?));
        matrices.push(upload_f32(&context, &vec![1.0; 10240])?);
        for (count, seed) in [(3276800, 0), (3276800, 1), (40960, 2)] {
            let values: Vec<u16> = (0..count)
                .map(|i| if (i + seed) % 3 == 0 { 0x3b00 } else { 0xbb00 })
                .collect();
            matrices.push(upload_bf16(&context, &values)?);
        }
        let cell = scratch.as_ref().ok_or(Error::CudaExecution)?;
        let charged = context.allocated_bytes();
        let mut differences = 0;
        let mut words = 0;
        let mut guards = 0;
        for pattern in [0, 1, 1, 2] {
            let mut lease = cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            lease.write(&binding, &context, &streams(pattern))?;
            let weights: &[DeviceBuffer<'_>; 4] = matrices
                .as_slice()
                .try_into()
                .map_err(|_| Error::InvalidDimension)?;
            let expected = fresh_read(&context, lease.buffer(&context)?, weights)?;
            let block = block(pattern);
            let expected_injected = fresh_inject(
                &context,
                lease.buffer(&context)?,
                &block,
                &coefficients(&expected)?,
            )?;
            // Poison every retained byte BEFORE candidate, proving all
            // six fixed outputs overwrite rather than reuse old results.
            for buffer in lease
                .outputs
                .as_ref()
                .ok_or(Error::CudaExecution)?
                .borrow_mut()
                .iter_mut()
            {
                buffer
                    .copy_from(&f32::NAN.to_le_bytes().repeat(buffer.len() / 4))
                    .map_err(driver_error)?;
            }
            lease
                .read_inject
                .as_ref()
                .ok_or(Error::CudaExecution)?
                .borrow_mut()
                .copy_from(&f32::NAN.to_le_bytes().repeat(4))
                .map_err(driver_error)?;
            for buffer in lease
                .injection
                .as_ref()
                .ok_or(Error::CudaExecution)?
                .borrow_mut()
                .iter_mut()
            {
                buffer
                    .copy_from(&f32::NAN.to_le_bytes().repeat(buffer.len() / 4))
                    .map_err(driver_error)?;
            }
            let actual = read_cached_cuda(
                &context,
                1e-6,
                true,
                &lease,
                [
                    Some(&weights[0]),
                    Some(&weights[1]),
                    Some(&weights[2]),
                    Some(&weights[3]),
                ],
            )?;
            let outputs = lease.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow();
            for (buffer, expected) in outputs.iter().zip(&expected) {
                let mut bytes = vec![0; buffer.len()];
                buffer.copy_to(&mut bytes).map_err(driver_error)?;
                differences += bytes
                    .chunks_exact(4)
                    .zip(expected.chunks_exact(4))
                    .filter(|(a, b)| a != b)
                    .count();
                words += bytes.len() / 4;
            }
            let mixed: Vec<u8> = actual.mixed.iter().flat_map(|v| v.to_le_bytes()).collect();
            if mixed != expected[5] {
                differences += 1;
            }
            let injected: Vec<u8> = actual
                .inject
                .ok_or(Error::InvalidDimension)?
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            differences += injected
                .chunks_exact(4)
                .zip(expected[6].chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            words += 4;
            let injected = inject_cached_cuda(
                &context,
                &lease,
                &block,
                &actual.inject.ok_or(Error::InvalidDimension)?,
            )?;
            differences += injected
                .iter()
                .zip(expected_injected.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            words += injected.len();
            if cell.try_borrow_mut().is_ok() || context.allocated_bytes() != charged {
                differences += 1;
            }
            guards += 1;
            drop(outputs);
            // No finish/publication: dropping the genuine lease is abort.
            drop(lease);
        }
        let mut lease = cell.borrow_mut();
        let before = context.allocated_bytes();
        for (owner, ctx) in [
            (&BindingIdentity::test_identity(), &context),
            (&binding, &foreign),
        ] {
            if lease.write(owner, ctx, &streams(1)) != Err(Error::IdentityMismatch) {
                differences += 1;
            }
            guards += 1;
        }
        let weights: &[DeviceBuffer<'_>; 4] = matrices
            .as_slice()
            .try_into()
            .map_err(|_| Error::InvalidDimension)?;
        let held = lease
            .outputs
            .as_ref()
            .ok_or(Error::CudaExecution)?
            .borrow_mut();
        if read_cached_cuda(
            &context,
            1e-6,
            true,
            &lease,
            [
                Some(&weights[0]),
                Some(&weights[1]),
                Some(&weights[2]),
                Some(&weights[3]),
            ],
        )
        .err()
            != Some(Error::IdentityMismatch)
        {
            differences += 1;
        }
        guards += 1;
        drop(held);
        let mut gamma = vec![1.0f32; 10240];
        gamma[10239] = f32::NAN;
        matrices[0]
            .copy_from(
                &gamma
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .map_err(driver_error)?;
        let weights: &[DeviceBuffer<'_>; 4] = matrices
            .as_slice()
            .try_into()
            .map_err(|_| Error::InvalidDimension)?;
        if read_cached_cuda(
            &context,
            1e-6,
            true,
            &lease,
            [
                Some(&weights[0]),
                Some(&weights[1]),
                Some(&weights[2]),
                Some(&weights[3]),
            ],
        )
        .err()
            != Some(Error::NonFinite)
            || failed.get()
        {
            differences += 1;
        }
        guards += 1;
        matrices[0]
            .copy_from(&1.0f32.to_le_bytes().repeat(10240))
            .map_err(driver_error)?;
        let weights: &[DeviceBuffer<'_>; 4] = matrices
            .as_slice()
            .try_into()
            .map_err(|_| Error::InvalidDimension)?;
        lease.write(&binding, &context, &streams(3))?;
        let expected = fresh_read(&context, lease.buffer(&context)?, weights)?;
        let block = block(3);
        let expected_injected = fresh_inject(
            &context,
            lease.buffer(&context)?,
            &block,
            &coefficients(&expected)?,
        )?;
        let recovered = read_cached_cuda(
            &context,
            1e-6,
            true,
            &lease,
            [
                Some(&weights[0]),
                Some(&weights[1]),
                Some(&weights[2]),
                Some(&weights[3]),
            ],
        )?;
        let outputs = lease.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow();
        for (buffer, expected) in outputs.iter().zip(&expected) {
            let mut bytes = vec![0; buffer.len()];
            buffer.copy_to(&mut bytes).map_err(driver_error)?;
            differences += bytes
                .chunks_exact(4)
                .zip(expected.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            words += bytes.len() / 4;
        }
        let injection: Vec<u8> = recovered
            .inject
            .ok_or(Error::InvalidDimension)?
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        differences += injection
            .chunks_exact(4)
            .zip(expected[6].chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        words += 4;
        drop(outputs);
        let actual_injected = inject_cached_cuda(
            &context,
            &lease,
            &block,
            &recovered.inject.ok_or(Error::InvalidDimension)?,
        )?;
        differences += actual_injected
            .iter()
            .zip(expected_injected.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        words += actual_injected.len();
        if context.allocated_bytes() != before {
            differences += 1;
        }
        guards += 1;
        let held = lease
            .read_inject
            .as_ref()
            .ok_or(Error::CudaExecution)?
            .borrow_mut();
        if read_cached_cuda(
            &context,
            1e-6,
            true,
            &lease,
            [
                Some(&weights[0]),
                Some(&weights[1]),
                Some(&weights[2]),
                Some(&weights[3]),
            ],
        )
        .err()
            != Some(Error::IdentityMismatch)
        {
            differences += 1;
        }
        guards += 1;
        drop(held);
        let held = lease
            .injection
            .as_ref()
            .ok_or(Error::CudaExecution)?
            .borrow_mut();
        if inject_cached_cuda(&context, &lease, &block, &coefficients(&expected)?).err()
            != Some(Error::IdentityMismatch)
        {
            differences += 1;
        }
        guards += 1;
        drop(held);
        let before_refusal = download_f32(
            &lease
                .injection
                .as_ref()
                .ok_or(Error::CudaExecution)?
                .borrow()[2],
            10240,
        )?;
        if inject_cached_cuda(&context, &lease, &block[..2559], &coefficients(&expected)?).err()
            != Some(Error::InvalidDimension)
        {
            differences += 1;
        }
        guards += 1;
        let mut invalid = block.clone();
        invalid[2559] = f32::NAN;
        if inject_cached_cuda(&context, &lease, &invalid, &coefficients(&expected)?).err()
            != Some(Error::NonFinite)
            || failed.get()
        {
            differences += 1;
        }
        guards += 1;
        let after_refusal = download_f32(
            &lease
                .injection
                .as_ref()
                .ok_or(Error::CudaExecution)?
                .borrow()[2],
            10240,
        )?;
        differences += before_refusal
            .iter()
            .zip(after_refusal.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        for pattern in [0, 1, 1, 2] {
            let (checked, different) =
                check_handoff(&mut lease, &context, &binding, weights, pattern)?;
            words += checked;
            differences += different;
            if context.allocated_bytes() != before || cell.try_borrow_mut().is_ok() {
                differences += 1;
            }
            guards += 1;
        }
        let sentinel = download_f32(lease.buffer(&context)?, 10240)?;
        let input = streams(1);
        let block = self::block(1);
        let coefficients = [0.5, -0.25, 0.0, 1.0];
        for (ctx, current, expected) in [
            (&foreign, &block[..], Error::IdentityMismatch),
            (&context, &block[..2559], Error::InvalidDimension),
        ] {
            if retained_handoff::inject_replace_residual(
                &mut lease,
                ctx,
                &input,
                current,
                &coefficients,
            )
            .err()
                != Some(expected)
            {
                differences += 1;
            }
            guards += 1;
        }
        let mut invalid = block.clone();
        invalid[2559] = f32::NAN;
        if retained_handoff::inject_replace_residual(
            &mut lease,
            &context,
            &input,
            &invalid,
            &coefficients,
        )
        .err()
            != Some(Error::NonFinite)
        {
            differences += 1;
        }
        guards += 1;
        let after = download_f32(lease.buffer(&context)?, 10240)?;
        differences += sentinel
            .iter()
            .zip(&after)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        words += 10240;
        // Valid finite inputs producing a genuinely nonfinite output must
        // refuse BEFORE the residual swap; the current input remains.
        let overflow = vec![f32::MAX; 2560];
        if retained_handoff::inject_replace_residual(
            &mut lease, &context, &input, &overflow, &[20.0; 4],
        )
        .err()
            != Some(Error::NonFinite)
            || failed.get()
        {
            differences += 1;
        }
        let after = download_f32(lease.buffer(&context)?, 10240)?;
        differences += input
            .iter()
            .zip(&after)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        words += 10240;
        guards += 1;
        // Abort exposes no readiness capability. Next actual call fully
        // overwrites the failed candidate and all FFN read outputs.
        drop(lease);
        let mut lease = cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let (checked, different) = check_handoff(&mut lease, &context, &binding, weights, 3)?;
        words += checked;
        differences += different;
        if context.allocated_bytes() != before || failed.get() {
            differences += 1;
        }
        guards += 1;
        drop(lease);
        Ok((words, differences, guards))
    })();
    let mut cleanup = Ok(());
    for buffer in matrices.into_iter().rev() {
        let result = buffer.release().map_err(driver_error);
        if cleanup.is_ok() {
            cleanup = result;
        }
    }
    if let Some(scratch) = scratch.take() {
        let result = scratch.into_inner().close();
        if cleanup.is_ok() {
            cleanup = result;
        }
    }
    drop(scratch);
    let allocated = context.allocated_bytes();
    let foreign_allocated = foreign.allocated_bytes();
    let closed = context.close().map_err(driver_error);
    let foreign_closed = foreign.close().map_err(driver_error);
    let (words, differences, guards) = operation.expect("completed changed boundary");
    cleanup.expect("attempted all resource cleanup");
    closed.expect("context closed");
    foreign_closed.expect("foreign context closed");
    assert_eq!(allocated, 0);
    assert_eq!(foreign_allocated, 0);
    assert_eq!(words, 564520);
    assert_eq!(differences, 0);
    assert_eq!(guards, 22);
    eprintln!(
        "GR_OUTPUT_WORKSPACE PASS exact_words={words} guards={guards} allocated0=true original_first=true full_overwrite=true"
    );
}

mod fresh_read_fn;
#[allow(unused_imports)]
use fresh_read_fn::fresh_read;
#[allow(unused_imports)]
use fresh_read_fn::fresh_inject;
#[allow(unused_imports)]
use fresh_read_fn::block;
#[allow(unused_imports)]
use fresh_read_fn::coefficients;
#[allow(unused_imports)]
use fresh_read_fn::streams;
mod check_handoff_fn;
#[allow(unused_imports)]
use check_handoff_fn::check_handoff;
