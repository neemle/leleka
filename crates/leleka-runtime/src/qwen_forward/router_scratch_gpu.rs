//! Synthetic numerical storage proof only; no model binding or source product is fabricated.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::*;
use leleka_cuda_driver::Driver;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

const BUDGET: usize = 160 * 1024 * 1024;
const ENABLE: &str = "LELEKA_STRA169_RUN_ROUTER_SCRATCH";

#[derive(Default)]
struct Report {
    cases: usize,
    logits_words: usize,
    weight_words: usize,
    ids: usize,
    differences: usize,
    guards: usize,
    failed_guards: usize,
    resets: usize,
    ties: usize,
}
impl Report {
    fn guard(&mut self, passed: bool) {
        self.guards += 1;
        self.failed_guards += usize::from(!passed);
    }
    fn compare(
        &mut self,
        expected: &([f32; 512], [i32; 10], [f32; 10]),
        actual: &([f32; 512], [i32; 10], [f32; 10]),
    ) {
        self.guard(valid_product(expected));
        self.guard(valid_product(actual));
        self.cases += 1;
        self.logits_words += 512;
        self.ids += 10;
        self.weight_words += 10;
        self.differences += expected
            .0
            .iter()
            .zip(actual.0)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        self.differences += expected
            .1
            .iter()
            .zip(actual.1)
            .filter(|(a, b)| **a != *b)
            .count();
        self.differences += expected
            .2
            .iter()
            .zip(actual.2)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
}

fn valid_product(product: &([f32; 512], [i32; 10], [f32; 10])) -> bool {
    if product.0.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut seen = [false; 512];
    for (rank, (&id, &weight)) in product.1.iter().zip(&product.2).enumerate() {
        if !(0..512).contains(&id) || !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return false;
        }
        let slot = id as usize;
        if seen[slot] || (rank > 0 && weight > product.2[rank - 1]) {
            return false;
        }
        seen[slot] = true;
    }
    true
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn close_all(buffers: &mut [Option<DeviceBuffer<'_>>]) -> Result<()> {
    let mut primary = None;
    for buffer in buffers.iter_mut().rev().filter_map(Option::take) {
        if let Err(error) = buffer.release() {
            primary.get_or_insert(map_driver_error(error));
        }
    }
    primary.map_or(Ok(()), Err)
}
fn finish<T>(operation: Result<T>, cleanup: Result<()>) -> Result<T> {
    match operation {
        Err(primary) => Err(primary),
        Ok(value) => cleanup.map(|()| value),
    }
}

// Original cached-matrix numerical path, independent per-call transport owners.
// SAME original bf16_f32, full512 D2H, releases, finite validation before routing.
fn original_project(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    values: &[f32],
) -> Result<[f32; 512]> {
    validate_activation(values)?;
    if matrix.len() != MATRIX_BYTES {
        return Err(Error::InvalidDimension);
    }
    let mut buffers: [Option<DeviceBuffer<'_>>; 2] = std::array::from_fn(|_| None);
    let operation = (|| {
        buffers[0] = Some(context.allocate(10240).map_err(map_driver_error)?);
        buffers[1] = Some(context.allocate(2048).map_err(map_driver_error)?);
        let [input, output] = &mut buffers;
        let input = input.as_mut().ok_or(Error::IdentityMismatch)?;
        let output = output.as_mut().ok_or(Error::IdentityMismatch)?;
        input
            .copy_from(&float_bytes(values))
            .map_err(map_driver_error)?;
        context
            .bf16_f32(
                matrix,
                input,
                output,
                Bf16ProjectionShape {
                    rows: 512,
                    columns: 2560,
                },
            )
            .map_err(map_driver_error)?;
        let mut bytes = [0u8; 2048];
        output.copy_to(&mut bytes).map_err(map_driver_error)?;
        Ok(std::array::from_fn(|i| {
            f32::from_le_bytes(
                bytes[i * 4..i * 4 + 4]
                    .try_into()
                    .expect("whole router word"),
            )
        }))
    })();
    let cleanup = close_all(&mut buffers);
    let values = finish(operation, cleanup)?;
    validate_logits(&values)?;
    Ok(values)
}

// Original run_cuda transport sequence, called only after full host finite check.
fn original_route(context: &Context<'_>, values: &[f32; 512]) -> Result<([i32; 10], [f32; 10])> {
    validate_logits(values)?;
    let mut buffers: [Option<DeviceBuffer<'_>>; 3] = std::array::from_fn(|_| None);
    let operation = (|| {
        buffers[0] = Some(context.allocate(2048).map_err(map_driver_error)?);
        buffers[1] = Some(context.allocate(40).map_err(map_driver_error)?);
        buffers[2] = Some(context.allocate(40).map_err(map_driver_error)?);
        let [input, ids, weights] = &mut buffers;
        let input = input.as_mut().ok_or(Error::IdentityMismatch)?;
        let ids = ids.as_mut().ok_or(Error::IdentityMismatch)?;
        let weights = weights.as_mut().ok_or(Error::IdentityMismatch)?;
        input
            .copy_from(
                &values
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<_>>(),
            )
            .map_err(map_driver_error)?;
        context
            .qwen_route_top10(input, ids, weights)
            .map_err(map_driver_error)?;
        let mut id_bytes = [0u8; 40];
        let mut weight_bytes = [0u8; 40];
        ids.copy_to(&mut id_bytes).map_err(map_driver_error)?;
        weights
            .copy_to(&mut weight_bytes)
            .map_err(map_driver_error)?;
        Ok((
            std::array::from_fn(|i| {
                i32::from_ne_bytes(id_bytes[i * 4..i * 4 + 4].try_into().expect("whole ID"))
            }),
            std::array::from_fn(|i| {
                f32::from_ne_bytes(
                    weight_bytes[i * 4..i * 4 + 4]
                        .try_into()
                        .expect("whole weight"),
                )
            }),
        ))
    })();
    let cleanup = close_all(&mut buffers);
    finish(operation, cleanup)
}
fn original(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    values: &[f32],
) -> Result<([f32; 512], [i32; 10], [f32; 10])> {
    let logits = original_project(context, matrix, values)?;
    let (ids, weights) = original_route(context, &logits)?;
    Ok((logits, ids, weights))
}
fn candidate(
    workspace: &mut RouterBuffers<'_>,
    matrix: &DeviceBuffer<'_>,
    values: &[f32],
) -> Result<([f32; 512], [i32; 10], [f32; 10])> {
    let logits = workspace.project(matrix, values)?;
    let (ids, weights) = workspace.route(&logits)?;
    Ok((logits, ids, weights))
}
fn snapshot(workspace: &RouterBuffers<'_>) -> Result<Vec<Vec<u8>>> {
    workspace
        .slots
        .iter()
        .map(|slot| {
            let buffer = slot.as_ref().ok_or(Error::IdentityMismatch)?;
            let mut bytes = vec![0; buffer.len()];
            buffer.copy_to(&mut bytes).map_err(map_driver_error)?;
            Ok(bytes)
        })
        .collect()
}
fn matrix_bytes() -> Vec<u8> {
    (0..512)
        .flat_map(|row| {
            (0..2560).flat_map(move |column| {
                let value = (((row % 17 * 13 + column * 7) % 31) as f32 - 15.0) / 128.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}
fn activation(arm: usize) -> Vec<f32> {
    (0usize..2560)
        .map(|i| match arm {
            0 => (((i * 37 + 11) % 257) as f32 - 128.0) / 64.0,
            1 => {
                if i.is_multiple_of(2) {
                    0.0
                } else {
                    -0.0
                }
            }
            2 => 0.0,
            _ => (((i * 19 + 3) % 251) as f32 - 125.0) / 32.0,
        })
        .collect()
}
fn healthy(workspace: &RouterBuffers<'_>, context: &Context<'_>, report: &mut Report) {
    report.guard(!workspace.failed.get() && !context.is_poisoned());
}
fn valid_reset(
    workspace: &mut RouterBuffers<'_>,
    matrix: &DeviceBuffer<'_>,
    values: &[f32],
    context: &Context<'_>,
    report: &mut Report,
) -> Result<()> {
    let expected = original(context, matrix, values)?; // ORIGINAL FIRST for every reset.
    let actual = candidate(workspace, matrix, values)?;
    report.compare(&expected, &actual);
    report.resets += 1;
    healthy(workspace, context, report);
    Ok(())
}

fn numeric<'ctx>(
    context: &'ctx Context<'ctx>,
    foreign_context: &Context<'_>,
    report: &mut Report,
) -> Result<()> {
    let mut buffers: [Option<DeviceBuffer<'ctx>>; 2] = std::array::from_fn(|_| None);
    let mut foreign = None;
    let mut workspace = None;
    let operation: Result<()> = (|| {
        buffers[0] = Some(context.allocate(MATRIX_BYTES).map_err(map_driver_error)?);
        buffers[1] = Some(
            context
                .allocate(MATRIX_BYTES - 2)
                .map_err(map_driver_error)?,
        );
        foreign = Some(
            foreign_context
                .allocate(MATRIX_BYTES)
                .map_err(map_driver_error)?,
        );
        let baseline = matrix_bytes();
        let [matrix, short] = &mut buffers;
        let matrix = matrix.as_mut().ok_or(Error::IdentityMismatch)?;
        let short = short.as_ref().ok_or(Error::IdentityMismatch)?;
        matrix.copy_from(&baseline).map_err(map_driver_error)?;
        foreign
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .copy_from(&baseline)
            .map_err(map_driver_error)?;
        let before = context.allocated_bytes();
        workspace = Some(RouterBuffers::new(context, Rc::new(Cell::new(false)))?);
        report.guard(context.allocated_bytes() == before + ROUTER_BYTES);
        let workspace = workspace.as_mut().ok_or(Error::IdentityMismatch)?;
        for (slot, extent) in workspace.slots.iter().zip(EXTENTS) {
            report.guard(slot.as_ref().is_some_and(|b| b.len() == extent));
        }
        let inputs: [Vec<f32>; 4] = std::array::from_fn(activation);
        let mut expected = Vec::new();
        // All four independent original producer products exist before candidate work.
        for values in &inputs {
            expected.push(original(context, matrix, values)?);
        }
        report.guard(expected[2].1 == std::array::from_fn(|i| i as i32));
        report.ties += 1;
        let charged = context.allocated_bytes();
        for arm in [0, 1, 2, 3, 0] {
            let actual = candidate(workspace, matrix, &inputs[arm])?;
            report.compare(&expected[arm], &actual);
            report.guard(context.allocated_bytes() == charged);
        }
        // Change the last matrix row, independently capture it, then restore and repeat.
        let mut changed = baseline.clone();
        for half in changed[MATRIX_BYTES - 5120..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
        {
            *half = 0x3f80u16.to_le_bytes();
        }
        matrix.copy_from(&changed).map_err(map_driver_error)?;
        let changed_input = vec![1.0; 2560];
        let changed_expected = original(context, matrix, &changed_input)?;
        let changed_actual = candidate(workspace, matrix, &changed_input)?;
        report.compare(&changed_expected, &changed_actual);
        report.guard(changed_expected.1[0] == 511);
        matrix.copy_from(&baseline).map_err(map_driver_error)?;
        valid_reset(workspace, matrix, &inputs[0], context, report)?;

        // Prewrite host/whole-extent refusal preserves every retained slot byte.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = inputs[0].clone();
            values[2559] = bad;
            let old = original_project(context, matrix, &values).err();
            let before = snapshot(workspace)?;
            let actual = workspace.project(matrix, &values).err();
            report.guard(
                old == Some(Error::NonFinite) && actual == old && snapshot(workspace)? == before,
            );
            valid_reset(workspace, matrix, &inputs[0], context, report)?;
            let mut logits = expected[0].0;
            logits[511] = bad;
            let old = original_route(context, &logits).err();
            let before = snapshot(workspace)?;
            let actual = workspace.route(&logits).err();
            report.guard(
                old == Some(Error::NonFinite) && actual == old && snapshot(workspace)? == before,
            );
            valid_reset(workspace, matrix, &inputs[0], context, report)?;
        }
        for values in [&inputs[0][..2559], &inputs[0][..0]] {
            let old = original_project(context, matrix, values).err();
            let before = snapshot(workspace)?;
            let actual = workspace.project(matrix, values).err();
            report.guard(
                old == Some(Error::InvalidDimension)
                    && actual == old
                    && snapshot(workspace)? == before,
            );
        }
        let old = original_project(context, short, &inputs[0]).err();
        let before = snapshot(workspace)?;
        let actual = workspace.project(short, &inputs[0]).err();
        report.guard(
            old == Some(Error::InvalidDimension) && actual == old && snapshot(workspace)? == before,
        );

        // Actual late projection NaN/Inf is detected by full512 readback, then reset.
        for half in [0x7fc1u16, 0x7f80u16, 0xff80u16] {
            let mut poisoned = baseline.clone();
            poisoned[MATRIX_BYTES - 2..].copy_from_slice(&half.to_le_bytes());
            matrix.copy_from(&poisoned).map_err(map_driver_error)?;
            let mut values = inputs[0].clone();
            values[2559] = 1.0;
            let old = original_project(context, matrix, &values).err();
            let actual = workspace.project(matrix, &values).err();
            report.guard(old == Some(Error::NonFinite) && actual == old);
            healthy(workspace, context, report);
            matrix.copy_from(&baseline).map_err(map_driver_error)?;
            valid_reset(workspace, matrix, &inputs[0], context, report)?;
        }
        // Genuine foreign matrix: driver's refusal may follow scratch input upload.
        // Do not assert nonexistent prewrite provenance or fabricate a model owner.
        let foreign_matrix = foreign.as_ref().ok_or(Error::IdentityMismatch)?;
        let old = original_project(context, foreign_matrix, &inputs[0]).err();
        let actual = workspace.project(foreign_matrix, &inputs[0]).err();
        report.guard(old == Some(Error::IdentityMismatch) && actual == old);
        healthy(workspace, context, report);
        valid_reset(workspace, matrix, &inputs[0], context, report)?;
        report.guard(context.allocated_bytes() == charged);
        let before = context.allocated_bytes();
        report.guard(RouterBuffers::new(context, Rc::new(Cell::new(true))).is_err());
        report.guard(context.allocated_bytes() == before);
        Ok(())
    })();
    let mut primary_cleanup = None;
    if let Some(owner) = workspace.take() {
        if let Err(error) = owner.close() {
            primary_cleanup = Some(error);
        }
    }
    if let Err(error) = close_all(&mut buffers) {
        primary_cleanup.get_or_insert(error);
    }
    if let Some(buffer) = foreign.take() {
        if let Err(error) = buffer.release() {
            primary_cleanup.get_or_insert(map_driver_error(error));
        }
    }
    drop(workspace);
    drop(foreign);
    drop(buffers);
    finish(operation, primary_cleanup.map_or(Ok(()), Err))
}

#[test]
#[ignore]
fn original_first_fixed_router_all_logits_routes_repeat_reset_and_cleanup() {
    if std::env::var(ENABLE).as_deref() != Ok("yes") {
        println!("SKIP: {ENABLE}=yes required");
        return;
    }
    let driver = Driver::load().expect("actual CUDA driver");
    let device = driver.device(0).expect("actual CUDA device");
    let context = device.create_context(BUDGET).expect("main numeric context");
    let foreign_context = device
        .create_context(16 * 1024 * 1024)
        .expect("foreign numeric context");
    let small_context = device
        .create_context(RESERVE + ROUTER_BYTES - 1)
        .expect("budget refusal context");
    let mut report = Report::default();
    let small_before = small_context.allocated_bytes();
    let small = RouterBuffers::new(&small_context, Rc::new(Cell::new(false)));
    report.guard(matches!(small, Err(Error::InputAllocation)));
    drop(small);
    report.guard(small_context.allocated_bytes() == small_before);
    let small_sync = small_context.synchronize();
    let small_allocated = small_context.allocated_bytes();
    let small_close = small_context.close();
    let operation = catch_unwind(AssertUnwindSafe(|| {
        numeric(&context, &foreign_context, &mut report)
    }));
    let main_sync = context.synchronize();
    let foreign_sync = foreign_context.synchronize();
    let main_allocated = context.allocated_bytes();
    let foreign_allocated = foreign_context.allocated_bytes();
    let main_close = context.close();
    let foreign_close = foreign_context.close();
    match operation {
        Err(panic) => resume_unwind(panic),
        Ok(Err(error)) => panic!("original-first router operation refused: {error:?}"),
        Ok(Ok(())) => {}
    }
    assert!(
        small_sync.is_ok()
            && small_close.is_ok()
            && main_sync.is_ok()
            && foreign_sync.is_ok()
            && main_close.is_ok()
            && foreign_close.is_ok()
    );
    assert_eq!(
        (small_allocated, main_allocated, foreign_allocated),
        (0, 0, 0)
    );
    println!(
        "ROUTER_SCRATCH_COMPLETE cases={} logits_words={} ids={} weights={} differences={} guards={} failed_guards={} resets={} ties={} allocated=0 component_only=true",
        report.cases,
        report.logits_words,
        report.ids,
        report.weight_words,
        report.differences,
        report.guards,
        report.failed_guards,
        report.resets,
        report.ties
    );
    assert_eq!(report.differences, 0);
    assert_eq!(report.failed_guards, 0);
    assert_eq!(report.cases, 17);
    assert_eq!(report.resets, 11);
    assert_eq!(report.ties, 1);
}
