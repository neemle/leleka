//! Numeric whole-owner test only; never fabricates a model or prepared row.
use super::*;
use crate::model_binding::qwen4exp_input::QsaMatrixKind;
use leleka_cuda_driver::{Bf16ProjectionShape, Driver};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

fn bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
type Products = (Box<[f32]>, Box<[f32]>, Box<[f32]>);
#[allow(clippy::too_many_arguments)] // Literal original-first component input tuple.
fn original(
    context: &Context<'_>,
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    gate: &[f32],
    width: u32,
    matrix: &DeviceBuffer<'_>,
) -> Result<Products> {
    // Exact pre-existing retained producer FIRST, including original finite boundaries.
    let failed = Rc::new(Cell::new(false));
    let attended = attend_retained(context, query, keys, values, width, failed.clone())?;
    let a = attended.values.clone();
    let gated = gate_retained(context, attended, gate)?;
    let g = gated.values().to_vec().into_boxed_slice();
    let result =
        super::super::super::qsa_index::project_out_numeric(context, matrix, QsaMatrixKind::Bf16, &gated, &failed);
    let cleanup = gated.close();
    let out = result?;
    cleanup?;
    Ok((a, g, out))
}
fn project(buffers: &mut ScratchBuffers<'_>, matrix: &DeviceBuffer<'_>) -> Result<Box<[f32]>> {
    buffers.validate()?;
    validate_values(buffers.gated.as_deref().ok_or(Error::IdentityMismatch)?, Q)?;
    let (inputs, outputs) = buffers.roles.split_at_mut(4);
    super::super::super::qsa_index::project_scratch_out_numeric(
        buffers.context,
        matrix,
        inputs[3].as_ref().ok_or(Error::CudaExecution)?,
        outputs[0].as_mut().ok_or(Error::CudaExecution)?,
        QsaMatrixKind::Bf16,
    )
}

#[test]
#[ignore = "Root schedules only the changed five-role QSA storage component"]
fn original_first_five_role_qsa_scratch_repeat_finite_refusal_and_cleanup() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_QSA_ATTENTION_SCRATCH").as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(256 * 1024 * 1024).unwrap();
    let foreign = device.create_context(256 * 1024 * 1024).unwrap();
    let failed = Rc::new(Cell::new(false));
    let mut matrix_bytes = Vec::new();
    for row in 0usize..2560 {
        for column in 0usize..Q {
            let value = ((row + 3 * column) % 17) as f32 / 4096. - 8. / 4096.;
            matrix_bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    let matrix = upload_bytes(&context, &matrix_bytes).unwrap();
    let buffers = RefCell::new(ScratchBuffers::new(&context, failed.clone()).unwrap());
    let baseline_charge = context.allocated_bytes();
    let mut word_count = 0usize;
    let checks = catch_unwind(AssertUnwindSafe(|| {
        assert_eq!(SIZES.iter().sum::<usize>(), SCRATCH_BYTES);
        {
            let loan = buffers.borrow_mut();
            assert!(buffers.try_borrow_mut().is_err());
            drop(loan);
        }
        for (width, zero, changed) in [(1u32, false, false), (65, false, true), (65, true, false), (1, false, false)] {
            let query: Vec<f32> = (0..Q)
                .map(|i| {
                    if zero {
                        if i % 2 == 0 { -0. } else { 0. }
                    } else {
                        ((i + usize::from(changed)) % 17) as f32 / 64. - 8. / 64.
                    }
                })
                .collect();
            let gate: Vec<f32> = (0..Q)
                .map(|i| {
                    if zero {
                        if i % 2 == 0 { -0. } else { 0. }
                    } else {
                        ((i + usize::from(changed)) % 13) as f32 / 8. - 6. / 8.
                    }
                })
                .collect();
            let keys: Vec<u8> =
                (0..width as usize * 512).flat_map(|i| [0u16, 0x3400, 0xb800, 0x3a00][i % 4].to_le_bytes()).collect();
            let values: Vec<u8> = (0..width as usize * 512)
                .flat_map(|i| {
                    (if zero {
                        if i % 2 == 0 { 0x8000u16 } else { 0 }
                    } else {
                        [0x3c00u16, 0xbc00, 0x4000, 0xb800][(i + usize::from(changed)) % 4]
                    })
                    .to_le_bytes()
                })
                .collect();
            let old = original(&context, &query, &keys, &values, &gate, width, &matrix).unwrap();
            let k = upload_bytes(&context, &keys).unwrap();
            let v = upload_bytes(&context, &values).unwrap();
            let mut slot = buffers.borrow_mut();
            slot.reset();
            slot.attend_by(&query, |q, y| context.qsa_attend(q, &k, &v, y, width).map_err(attention_driver_error))
                .unwrap();
            bits(slot.attended.as_deref().unwrap(), &old.0);
            slot.gate(&gate).unwrap();
            bits(slot.gated.as_deref().unwrap(), &old.1);
            bits(&project(&mut slot, &matrix).unwrap(), &old.2);
            word_count += 2 * Q + 2560;
            slot.reset();
            for invalid in [f32::NAN, f32::INFINITY] {
                let mut bad_query = query.clone();
                bad_query[Q - 1] = invalid;
                assert!(matches!(
                    original(&context, &bad_query, &keys, &values, &gate, width, &matrix),
                    Err(Error::NonFinite)
                ));
                assert!(matches!(
                    slot.attend_by(&bad_query, |_, _| panic!("query must refuse before CUDA callback")),
                    Err(Error::NonFinite)
                ));
                slot.reset();
                // Inject an actual whole output owner, not a synthetic finite capability.
                let mut raw = vec![0u8; Q * 4];
                raw[(Q - 1) * 4..].copy_from_slice(&invalid.to_le_bytes());
                assert!(matches!(
                    slot.attend_by(&query, |_, y| y.copy_from(&raw).map_err(attention_driver_error)),
                    Err(Error::NonFinite)
                ));
                slot.reset();
                slot.attend_by(&query, |q, y| context.qsa_attend(q, &k, &v, y, width).map_err(attention_driver_error))
                    .unwrap();
                let mut bad_gate = gate.clone();
                bad_gate[Q - 1] = invalid;
                assert!(matches!(
                    original(&context, &query, &keys, &values, &bad_gate, width, &matrix),
                    Err(Error::NonFinite)
                ));
                assert!(matches!(slot.gate(&bad_gate), Err(Error::NonFinite)));
                slot.reset();
            }
            assert!(matches!(
                slot.attend_by(&query[..Q - 1], |_, _| panic!("extent must refuse first")),
                Err(Error::InvalidDimension)
            ));
            slot.reset();
            assert!(matches!(
                slot.attend_by(&query, |q, y| foreign.qsa_attend(q, &k, &v, y, width).map_err(attention_driver_error)),
                Err(Error::IdentityMismatch)
            ));
            slot.reset();
            slot.attend_by(&query, |q, y| context.qsa_attend(q, &k, &v, y, width).map_err(attention_driver_error))
                .unwrap();
            slot.gate(&gate).unwrap();
            bits(&project(&mut slot, &matrix).unwrap(), &old.2);
            word_count += 2560;
            assert!(!failed.get());
            slot.reset();
            drop(slot);
            release([k, v]).unwrap();
            assert_eq!(context.allocated_bytes(), baseline_charge);
        }
    }));
    let scratch_close = buffers.into_inner().close();
    let matrix_close = matrix.release();
    let sync = context.synchronize();
    let allocated = context.allocated_bytes();
    let foreign_close = foreign.close();
    let context_close = context.close();
    if let Err(primary) = checks {
        resume_unwind(primary);
    }
    assert!(
        scratch_close.is_ok() && matrix_close.is_ok() && sync.is_ok() && foreign_close.is_ok() && context_close.is_ok()
    );
    assert_eq!(allocated, 0);
    assert_eq!(word_count, 69_632);
    // Exact typed boundary refuses before any allocation or physical query.
    let tiny = device.create_context(SCRATCH_BYTES + 128 * 1024 * 1024 - 1).unwrap();
    let refusal = ScratchBuffers::new(&tiny, Rc::new(Cell::new(false)));
    let refused = matches!(refusal, Err(Error::InputAllocation));
    drop(refusal);
    let tiny_allocated = tiny.allocated_bytes();
    let tiny_close = tiny.close();
    assert!(refused);
    assert_eq!(tiny_allocated, 0);
    assert!(tiny_close.is_ok());
}
