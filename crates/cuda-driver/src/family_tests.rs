//! Tests of the common projection family: geometry and launch grids equal the frozen native layouts, invalid shapes
//! give fixed errors, misaligned ranges are refused, and quantizer launch / sync / restore errors keep their order.

use super::*;
const KINDS: [ProjectionKind; 10] = [
    ProjectionKind::Dense(DenseFormat::Q8_0),
    ProjectionKind::Dense(DenseFormat::Q4_K),
    ProjectionKind::Routed(RoutedFormat::IQ3_XXS),
    ProjectionKind::Routed(RoutedFormat::IQ3_S),
    ProjectionKind::Routed(RoutedFormat::IQ2_S),
    ProjectionKind::Dense(DenseFormat::IQ4_NL),
    ProjectionKind::Routed(RoutedFormat::IQ4_NL),
    ProjectionKind::Dense(DenseFormat::IQ4_XS),
    ProjectionKind::Routed(RoutedFormat::IQ4_XS),
    ProjectionKind::Routed(RoutedFormat::Q2_0),
];
#[test]
fn common_checked_geometry_matches_frozen_native_layouts() {
    for (kind, index) in KINDS.into_iter().zip([0, 1, 2, 3, 4, 5, 5, 6, 6, 7]) {
        let shape = projection_shape(ProjectionSpec { kind, rows: 5, columns: 256 }).unwrap();
        assert_eq!(
            shape.weight_bytes,
            5 * (256 / family_expectations::LAYOUTS[index].0) * family_expectations::LAYOUTS[index].1
        );
        assert_eq!(
            (shape.activation_bytes, shape.output_bytes, shape.scratch_bytes, shape.temporary_bytes),
            (1024, 20, 288, 292)
        );
    }
    for (n, bytes, grid) in family_expectations::TAILS {
        let shape = projection_shape(ProjectionSpec { kind: KINDS[0], rows: 5, columns: n }).unwrap();
        assert_eq!((shape.scratch_bytes, shape.quant_grid, shape.projection_grid), (bytes, grid as u32, 2));
    }
    for (kind, limit) in [(KINDS[0], 1024), (KINDS[1], 2048), (KINDS[5], 2048), (KINDS[7], 4096)] {
        for (n, grid) in [(limit - 256, 2), (limit, 5), (limit + 256, 5)] {
            assert_eq!(projection_shape(ProjectionSpec { kind, rows: 5, columns: n }).unwrap().projection_grid, grid);
        }
    }
    for kind in [KINDS[2], KINDS[3], KINDS[4], KINDS[6], KINDS[8], KINDS[9]] {
        assert_eq!(projection_shape(ProjectionSpec { kind, rows: 5, columns: 6144 }).unwrap().projection_grid, 2);
    }
}
#[test]
fn common_invalid_shapes_have_fixed_errors() {
    for kind in KINDS {
        for (m, n) in
            [(0, 256), (1, 0), (1, 31), (1, 33), (usize::MAX, 256), (1, usize::MAX), (i32::MAX as usize + 1, 256)]
        {
            assert_eq!(
                projection_shape(ProjectionSpec { kind, rows: m, columns: n }),
                Err(Error::InvalidProjectionShape)
            );
        }
    }
    assert_eq!(
        projection_shape(ProjectionSpec { kind: KINDS[1], rows: 1, columns: 32 }),
        Err(Error::InvalidProjectionShape)
    );
}

const BLOCK_BYTES: usize = 144;
const ROWS_PER_CTA: usize = 4;
const MAX_BLOCK_INDEX: usize = i32::MAX as usize / BLOCK_BYTES;

fn q4_k_spec(rows: usize, columns: usize) -> ProjectionSpec {
    ProjectionSpec { kind: ProjectionKind::Dense(DenseFormat::Q4_K), rows, columns }
}

fn assert_small_n_stays_on_a_four_row_boundary() {
    // At N=256 the kernel launches four output rows per CTA and computes
    // all four row-arm offsets before guarding the final partial CTA.
    // The largest admitted padded row count therefore stays on a four
    // row boundary and its post-loop signed offset fits i32.
    // Include the common final +8-block PTX increment after the last
    // iteration, then round the small-N four-row CTA down to its boundary.
    let max_padded_rows = ((MAX_BLOCK_INDEX.saturating_sub(7) / ROWS_PER_CTA) * ROWS_PER_CTA).max(ROWS_PER_CTA);
    let at_limit_offset = (max_padded_rows + 7) * BLOCK_BYTES;
    assert!(at_limit_offset <= i32::MAX as usize);
    assert!(q4_k_native_indices_fit(max_padded_rows - ROWS_PER_CTA, 256));
    assert!(q4_k_native_indices_fit(max_padded_rows, 256));
    assert!(!q4_k_native_indices_fit(max_padded_rows + 1, 256));
    assert!(projection_shape(q4_k_spec(max_padded_rows, 256)).is_ok());
}

fn assert_large_n_materializes_the_next_rows() {
    // The large-N launch uses one CTA per row but still materializes
    // row+1 through row+3 and the final offsets of all eight lane groups.
    let blocks_per_row = 2048 / 256;
    let max_large_n_rows = ((MAX_BLOCK_INDEX - (blocks_per_row + 7)) / blocks_per_row) - 2;
    assert!(q4_k_native_indices_fit(max_large_n_rows - 1, 2048));
    assert!(q4_k_native_indices_fit(max_large_n_rows, 2048));
    assert!(!q4_k_native_indices_fit(max_large_n_rows + 1, 2048));
    assert!(projection_shape(q4_k_spec(max_large_n_rows, 2048)).is_ok());
    assert_eq!(projection_shape(q4_k_spec(max_large_n_rows + 1, 2048)), Err(Error::InvalidProjectionShape));
}

fn assert_final_loop_index_bounds_the_rows(columns: usize, expected_final_index: usize) {
    let blocks_per_row: usize = columns / 256;
    let final_loop_index = blocks_per_row + 7;
    assert_eq!(final_loop_index, expected_final_index);
    let max_nonwrapping_rows = ((MAX_BLOCK_INDEX - final_loop_index) / blocks_per_row) - 2;
    assert!(q4_k_native_indices_fit(max_nonwrapping_rows, columns));
    assert!(!q4_k_native_indices_fit(max_nonwrapping_rows + 1, columns));
}

fn assert_the_qa_counterexample_is_refused() {
    // The independent QA counterexample and its adjacent valid-row
    // boundary are rejected before any context, cache, or allocation work.
    for rows in [14_913_081, 14_913_082] {
        assert!(!q4_k_native_indices_fit(rows, 256));
        assert_eq!(projection_shape(q4_k_spec(rows, 256)), Err(Error::InvalidProjectionShape));
    }
}

fn assert_one_row_and_huge_n_is_structural() {
    // With one row, a large N may have a large total extent while every
    // native signed packed-byte base remains representable. This case is
    // structural only and deliberately allocates no host or device data.
    let large_n = 256 * 3_000_000;
    assert!(q4_k_native_indices_fit(1, large_n));
    assert!(projection_shape(q4_k_spec(1, large_n)).is_ok());
    // Positive individually-valid M and N still refuse when their Q4_K
    // row/block product would overflow the native signed byte offset.
    let max_i32_n = (i32::MAX as usize / 256) * 256;
    assert!(!q4_k_native_indices_fit(2, max_i32_n));
    assert_eq!(projection_shape(q4_k_spec(2, max_i32_n)), Err(Error::InvalidProjectionShape));
}

#[test]
fn q4_k_admission_bounds_every_padded_cta_byte_offset() {
    assert_small_n_stays_on_a_four_row_boundary();
    assert_large_n_materializes_the_next_rows();
    // N=2304 has nine blocks: lane group 0 visits 0 and 8 then reaches
    // 16, the maximum final index across groups 0..7.
    assert_final_loop_index_bounds_the_rows(2304, 16);
    // For sixteen blocks, lane group 7 visits block 15 and increments to
    // 23; checking only the block-zero loop would miss this signed offset.
    assert_final_loop_index_bounds_the_rows(4096, 23);
    assert_the_qa_counterexample_is_refused();
    assert_one_row_and_huge_n_is_structural();
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
fn assert_misaligned_ranges_are_refused_without_driver_work(context: &Context<'_>, trace_path: &str, before: &[u8]) {
    for (kind, alignment) in KINDS.into_iter().zip([2, 4, 2, 2, 2, 2, 2, 4, 4, 2]) {
        let shape = projection_shape(ProjectionSpec { kind, rows: 1, columns: 256 }).unwrap();
        let addresses =
            [ffi::BufferHandle::synthetic(2), ffi::BufferHandle::synthetic(4096), ffi::BufferHandle::synthetic(8192)];
        assert_eq!(
            projection_ranges(kind, &shape, addresses),
            if alignment == 4 { Err(Error::InvalidProjectionShape) } else { Ok(()) }
        );
        assert_eq!(std::fs::read(trace_path).unwrap(), before);
        assert_eq!(context.allocated_bytes(), 0);
        assert!(context.common_quantizer.get().is_none());
        assert!(context.projection_kernels.iter().all(|slot| slot.get().is_none()));
    }
}

/// The three device buffers of one common-quantize launch.
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
struct QuantizeBuffers<'a, 'c> {
    input: &'a DeviceBuffer<'c>,
    scratch: &'a DeviceBuffer<'c>,
    status: &'a mut DeviceBuffer<'c>,
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
fn quantize_through_the_mock(context: &Context<'_>, buffers: QuantizeBuffers<'_, '_>, n: usize) -> Result<()> {
    let QuantizeBuffers { input, scratch, status } = buffers;
    status.copy_from(&[0; 4])?;
    let guard = context.enter()?;
    let kernel = match context.fixed_kernel(FixedOperation::CommonQuantize) {
        Ok(k) => k,
        Err(e) => return combine(Err(e), guard.finish()),
    };
    combine(Ok(()), guard.finish())?;
    let mut args =
        ffi::Q8QuantizeArguments::new(input.handle.unwrap(), scratch.handle.unwrap(), status.handle.unwrap(), n as u32);
    let guard = context.enter()?;
    let launch = context.driver.api.launch_q8_quantize(kernel.function, n.div_ceil(256) as u32, &mut args);
    context.complete_launch(launch, args, guard)?;
    let mut bytes = [0; 4];
    status.copy_to(&mut bytes)?;
    let expected = std::env::var("MOCK_FAMILY_STATUS").unwrap_or_else(|_| "0".into()).parse::<u32>().unwrap();
    assert_eq!(u32::from_le_bytes(bytes), expected);
    Ok(())
}

/// The bytes the context still charges after the injected failure `base` / `family`.
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
fn expected_charge_after(base: &str, family: &str, n: usize) -> usize {
    if family.contains("quant_sync") || family.contains("quant_restore") || base == "lookup:1,unload:1" {
        4 * n + n / 32 * 36 + 4
    } else if base == "free:1" {
        4 * n + 4
    } else if base == "free:2" {
        4 * n + n / 32 * 36
    } else {
        4 * n
    }
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
fn assert_launch_sync_restore_errors_keep_their_order(result: &Result<()>) {
    let error = format!("{result:?}");
    let launch = error.find("cuLaunchKernel").unwrap();
    let sync = error.find("cuCtxSynchronize").unwrap();
    let restore = error.find("cuCtxPopCurrent_v2").unwrap();
    assert!(launch < sync && sync < restore);
}

/// Close the context; the injected close failure must surface, any other close must succeed unless the run failed.
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
fn close_and_check(context: Context<'_>, failure: bool) {
    let close = context.close();
    let close_failure = std::env::var("LELEKA_FAMILY_CLOSE_FAILURE").as_deref() == Ok("1");
    if close_failure {
        assert!(close.is_err());
    } else if !failure {
        close.unwrap();
    }
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[test]
#[ignore = "private quantizer transport only; isolated CPU mock, not GPU math"]
fn family_quantizer_transport_child() {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(), Ok("1"));
    let n: usize = std::env::var("LELEKA_FAMILY_N").unwrap().parse().unwrap();
    let driver = Driver::load().unwrap();
    let context = driver.device(0).unwrap().create_context(8192).unwrap();
    let trace_path = std::env::var("MOCK_CUDA_TRACE").unwrap();
    let before = std::fs::read(&trace_path).unwrap();
    assert_misaligned_ranges_are_refused_without_driver_work(&context, &trace_path, &before);
    let mut input = context.allocate(4 * n).unwrap();
    input.copy_from(&vec![0; 4 * n]).unwrap();
    let scratch = context.allocate(n / 32 * 36).unwrap();
    let mut status = context.allocate(4).unwrap();
    let operation = quantize_through_the_mock(
        &context,
        QuantizeBuffers { input: &input, scratch: &scratch, status: &mut status },
        n,
    );
    let result = context.release_quantized_temporaries(operation, scratch, status);
    let failure = std::env::var("LELEKA_FAMILY_EXPECT_FAILURE").as_deref() == Ok("1");
    assert_eq!(result.is_err(), failure, "result={result:?}");
    let base = std::env::var("MOCK_CUDA_FAIL").unwrap_or_default();
    let family = std::env::var("MOCK_CUDA_FAMILY_FAIL").unwrap_or_default();
    assert_eq!(context.allocated_bytes(), expected_charge_after(&base, &family, n));
    if family == "quant_launch,quant_sync,quant_restore" {
        assert_launch_sync_restore_errors_keep_their_order(&result);
    }
    drop(input);
    close_and_check(context, failure);
}
