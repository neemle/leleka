//! New retained attention transport proof; no model/provider capability fixture.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::{
    BindingIdentity, Cell, ChunkLayer, Context, DenseWeightCache, DeviceBuffer, Error, LayerId, ModelBinding,
    PromptDevices, ProvenRow, Q, QsaAttendBuffers, QsaAttended, QsaGated, QsaMatrixRole, QsaPrepared, QsaSelectedCache,
    QwenStepTxn, Rc, Result, SelectedKvBytes, Stage, TokenLayer, allocate, attend_retained, download, gate_retained,
    release, upload, upload_bytes,
};
use crate::model_binding::qwen4exp_input::QsaMatrixKind;
use leleka_cuda_driver::{Bf16ProjectionShape, Driver};

fn exact(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        assert!(left.is_finite() && right.is_finite());
        assert_eq!(left.to_bits(), right.to_bits(), "word{index}");
    }
}

fn out_weights() -> Vec<u8> {
    (0..2560)
        .flat_map(|row| {
            (0..6144).flat_map(move |column| {
                let value = ((row + 3 * column) % 17) as f32 / 4096. - 8. / 4096.;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}

fn half_kv(width: usize, zero: bool) -> (Vec<u8>, Vec<u8>) {
    // Original qsa.cu selected layout: ((cell*2+head)*256+dimension).
    const KEY: [u16; 6] = [0x0000, 0x3400, 0xb800, 0x3a00, 0xbc00, 0x3800];
    const VALUE: [u16; 6] = [0x3c00, 0xbc00, 0x4000, 0xb800, 0x3400, 0x4200];
    let keys = (0..width * 512).flat_map(|i| KEY[(i * 7 + i / 256) % 6].to_le_bytes()).collect();
    let values = (0..width * 512)
        .flat_map(|i| {
            let word = if zero { if i % 2 == 0 { 0x8000u16 } else { 0 } } else { VALUE[(i * 11 + i / 512) % 6] };
            word.to_le_bytes()
        })
        .collect();
    (keys, values)
}

type Legacy = (Box<[f32]>, Box<[f32]>, Box<[f32]>);
fn original_transfer_chain(
    context: &Context<'_>,
    query: &[f32],
    kv: SelectedKvBytes<'_>,
    gate: &[f32],
    matrix: &DeviceBuffer<'_>,
) -> Legacy {
    let SelectedKvBytes { keys, values, width } = kv;
    let q = upload(context, query).unwrap();
    let k = upload_bytes(context, keys).unwrap();
    let v = upload_bytes(context, values).unwrap();
    let mut y = allocate(context, Q).unwrap();
    context.qsa_attend(&q, leleka_cuda_driver::QsaPackedKv { key: &k, value: &v }, &mut y, width).unwrap();
    let attended = download(&y, Q).unwrap();
    release([q, k, v, y]).unwrap();
    let a = upload(context, &attended).unwrap();
    let g = upload(context, gate).unwrap();
    let mut y = allocate(context, Q).unwrap();
    context.qsa_gate_f32(&a, &g, &mut y).unwrap();
    let gated = download(&y, Q).unwrap();
    release([a, g, y]).unwrap();
    let a = upload(context, &gated).unwrap();
    let mut y = allocate(context, 2560).unwrap();
    context.bf16_f32(matrix, &a, &mut y, Bf16ProjectionShape { rows: 2560, columns: Q }).unwrap();
    let out = download(&y, 2560).unwrap();
    release([a, y]).unwrap();
    (attended, gated, out)
}

#[test]
#[ignore = "root schedules one changed QSA attended/gated/Out transport proof"]
fn retained_attention_gate_out_matches_legacy_transfers_and_cleans_refusals() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(176 * 1024 * 1024).unwrap();
    let failed = Rc::new(Cell::new(false));
    let weights = out_weights();
    let matrix = upload_bytes(&context, &weights).unwrap();
    for (width, zero) in [(1u32, false), (65, true)] {
        prove_pair(&context, &matrix, &failed, width, zero);
    }
    let mut unchanged = vec![0; weights.len()];
    matrix.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, weights);
    matrix.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);

    let inputs = RefusalInputs::new();
    prove_attend_refusals(&context, &failed, &inputs);
    let foreign = device.create_context(176 * 1024 * 1024).unwrap();
    prove_gate_refusals(&context, &foreign, &failed, &inputs);
    prove_out_refusals(&context, &foreign, &failed, &inputs);
    context.synchronize().unwrap();
    context.close().unwrap();
    foreign.close().unwrap();
    println!("QSA_RETAINED COMPLETE exact_words=29696 finite_cases=2 guard_refusals=17 allocated=0");
}

/// The retained attended, gated and Out words are bit for bit the legacy transfer chain's, with no leaked charge.
fn prove_pair(context: &Context<'_>, matrix: &DeviceBuffer<'_>, failed: &Rc<Cell<bool>>, width: u32, zero: bool) {
    let query: Vec<f32> = (0..Q)
        .map(|i| if zero { if i % 2 == 0 { -0. } else { 0. } } else { (i % 17) as f32 / 64. - 8. / 64. })
        .collect();
    let gate: Vec<f32> =
        (0..Q).map(|i| if zero { if i % 2 == 0 { -0. } else { 0. } } else { (i % 13) as f32 / 8. - 6. / 8. }).collect();
    let query_bits: Vec<u32> = query.iter().map(|v| v.to_bits()).collect();
    let gate_bits: Vec<u32> = gate.iter().map(|v| v.to_bits()).collect();
    let (keys, values) = half_kv(width as usize, zero);
    let kv = SelectedKvBytes { keys: &keys, values: &values, width };
    let legacy = original_transfer_chain(context, &query, kv, &gate, matrix);
    let charged = context.allocated_bytes();
    let attended = attend_retained(context, &query, kv, failed.clone()).unwrap();
    exact(&attended.values, &legacy.0);
    assert_eq!(context.allocated_bytes(), charged + Q * 4);
    let gated = gate_retained(context, attended, &gate).unwrap();
    exact(gated.values(), &legacy.1);
    assert_eq!(context.allocated_bytes(), charged + Q * 4);
    let mut actual_bytes = vec![0; Q * 4];
    gated.buffer(context).unwrap().copy_to(&mut actual_bytes).unwrap();
    assert_eq!(actual_bytes, legacy.1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let actual =
        super::super::qsa_index::project_out_numeric(context, matrix, QsaMatrixKind::Bf16, &gated, failed).unwrap();
    exact(&actual, &legacy.2);
    gated.close().unwrap();
    assert_eq!(context.allocated_bytes(), charged);
    assert_eq!(query.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), query_bits);
    assert_eq!(gate.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), gate_bits);
    println!("QSA_RETAINED PAIR width={width} zero={zero} exact_words=14848");
}

/// The retained attend of one selected cell; the refusal cases share this call shape.
fn attend_one_cell<'ctx>(
    context: &'ctx Context<'ctx>,
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    failed: &Rc<Cell<bool>>,
) -> Result<QsaAttended<'ctx>> {
    attend_retained(context, query, SelectedKvBytes { keys, values, width: 1 }, failed.clone())
}

/// The finite one-cell inputs the refusal cases start from.
struct RefusalInputs {
    query: Vec<f32>,
    gate: Vec<f32>,
    keys: Vec<u8>,
    values: Vec<u8>,
}
impl RefusalInputs {
    fn new() -> Self {
        let (keys, values) = half_kv(1, false);
        Self { query: vec![0.125; Q], gate: vec![0.25; Q], keys, values }
    }
}

fn prove_attend_refusals(context: &Context<'_>, failed: &Rc<Cell<bool>>, inputs: &RefusalInputs) {
    let RefusalInputs { query, keys, values, .. } = inputs;
    for width in [0, 2052] {
        assert_eq!(
            attend_retained(context, query, SelectedKvBytes { keys, values, width }, failed.clone()).err(),
            Some(Error::InvalidDimension)
        );
    }
    assert_eq!(attend_one_cell(context, &query[..Q - 1], keys, values, failed).err(), Some(Error::InvalidDimension));
    prove_finite_refusals(context, failed, inputs);
}

/// Non-finite and malformed operands are refused before or at the full readback.
fn prove_finite_refusals(context: &Context<'_>, failed: &Rc<Cell<bool>>, inputs: &RefusalInputs) {
    let RefusalInputs { query, keys, values, .. } = inputs;
    let mut bad_query = query.clone();
    bad_query[Q - 1] = f32::from_bits(0x7fc00001);
    assert_eq!(attend_one_cell(context, &bad_query, keys, values, failed).err(), Some(Error::NonFinite));
    assert_eq!(attend_one_cell(context, query, &keys[..1022], values, failed).err(), Some(Error::InvalidDimension));
    let mut bad_keys = keys.clone();
    bad_keys[1022..].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert_eq!(attend_one_cell(context, query, &bad_keys, values, failed).err(), Some(Error::NonFinite));
    let mut bad_values = values.clone();
    bad_values[1022..].copy_from_slice(&0x7e01u16.to_le_bytes());
    assert_eq!(attend_one_cell(context, query, keys, &bad_values, failed).err(), Some(Error::NonFinite));
    // All operands are finite, but the original F32 dot overflows. The actual
    // retained attention's full D2H rejects before a gate can mask the failure.
    let overflowing_keys = 0x7bffu16.to_le_bytes().repeat(512);
    assert_eq!(
        attend_one_cell(context, &vec![f32::MAX; Q], &overflowing_keys, values, failed).err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), 0);
    assert!(!failed.get());
}

fn prove_gate_refusals(context: &Context<'_>, foreign: &Context<'_>, failed: &Rc<Cell<bool>>, inputs: &RefusalInputs) {
    let RefusalInputs { query, gate, keys, values } = inputs;
    let mut bad_gate = gate.clone();
    bad_gate[Q - 1] = f32::NAN;
    for malformed in [&bad_gate[..], &gate[..Q - 1]] {
        let expected = if malformed.len() == Q { Error::NonFinite } else { Error::InvalidDimension };
        let attended = attend_one_cell(context, query, keys, values, failed).unwrap();
        assert_eq!(gate_retained(context, attended, malformed).err(), Some(expected));
        assert_eq!(context.allocated_bytes(), 0);
    }
    let attended = attend_one_cell(context, query, keys, values, failed).unwrap();
    assert_eq!(gate_retained(foreign, attended, gate).err(), Some(Error::IdentityMismatch));
    assert_eq!(context.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);
}

fn prove_out_refusals(context: &Context<'_>, foreign: &Context<'_>, failed: &Rc<Cell<bool>>, inputs: &RefusalInputs) {
    let RefusalInputs { query, gate, keys, values } = inputs;
    let attended = attend_one_cell(context, query, keys, values, failed).unwrap();
    let gated = gate_retained(context, attended, gate).unwrap();
    assert_eq!(gated.buffer(foreign).err(), Some(Error::IdentityMismatch));
    let malformed = upload_bytes(context, &[0; 2]).unwrap();
    let charged = context.allocated_bytes();
    assert_eq!(
        super::super::qsa_index::project_out_numeric(context, &malformed, QsaMatrixKind::Bf16, &gated, failed).err(),
        Some(Error::InvalidDimension)
    );
    assert_eq!(context.allocated_bytes(), charged);
    malformed.release().unwrap();
    let mut bad_weights = out_weights();
    let end = bad_weights.len();
    bad_weights[end - 2..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    let matrix = upload_bytes(context, &bad_weights).unwrap();
    let charged = context.allocated_bytes();
    assert_eq!(
        super::super::qsa_index::project_out_numeric(context, &matrix, QsaMatrixKind::Bf16, &gated, failed).err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
    prove_sticky_failure(context, failed, inputs, (gated, matrix), charged);
}

/// Explicit shared-policy flag, not injected device failure. No operation
/// may clear it; teardown still frees the actual successful owner and matrix.
fn prove_sticky_failure(
    context: &Context<'_>,
    failed: &Rc<Cell<bool>>,
    inputs: &RefusalInputs,
    (gated, matrix): (QsaGated<'_>, DeviceBuffer<'_>),
    charged: usize,
) {
    let RefusalInputs { query, keys, values, .. } = inputs;
    failed.set(true);
    assert_eq!(attend_one_cell(context, query, keys, values, failed).err(), Some(Error::CudaExecution));
    assert_eq!(gated.buffer(context).err(), Some(Error::CudaExecution));
    assert_eq!(
        super::super::qsa_index::project_out_numeric(context, &matrix, QsaMatrixKind::Bf16, &gated, failed).err(),
        Some(Error::CudaExecution)
    );
    assert_eq!(context.allocated_bytes(), charged);
    assert_eq!(gated.close(), Err(Error::CudaExecution));
    matrix.release().unwrap();
    assert!(failed.get());
    assert_eq!(context.allocated_bytes(), 0);
}
