//! New retained attention transport proof; no model/provider capability fixture.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::*;
use leleka_cuda_driver::{DenseFormat, Driver, ProjectionKind, ProjectionSpec};

fn exact(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        assert!(left.is_finite() && right.is_finite());
        assert_eq!(left.to_bits(), right.to_bits(), "word{index}");
    }
}

fn out_weights() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(16_711_680);
    for row in 0..2560 {
        for block in 0..192 {
            bytes.extend_from_slice(&0x1c00u16.to_le_bytes()); // exact F16 2^-8
            for lane in 0..32 {
                let column = block * 32 + lane;
                let code = ((row + 3 * column) % 11) as i8 - 5;
                bytes.push(code as u8);
            }
        }
    }
    assert_eq!(bytes.len(), 16_711_680);
    bytes
}

fn half_kv(width: usize, zero: bool) -> (Vec<u8>, Vec<u8>) {
    // Original dense qsa_decode_attn.cu layout: ((cell*2+head)*256+dimension).
    const KEY: [u16; 6] = [0x0000, 0x3400, 0xb800, 0x3a00, 0xbc00, 0x3800];
    const VALUE: [u16; 6] = [0x3c00, 0xbc00, 0x4000, 0xb800, 0x3400, 0x4200];
    let keys = (0..width * 512)
        .flat_map(|i| KEY[(i * 7 + i / 256) % 6].to_le_bytes())
        .collect();
    let values = (0..width * 512)
        .flat_map(|i| {
            let word = if zero {
                if i % 2 == 0 { 0x8000u16 } else { 0 }
            } else {
                VALUE[(i * 11 + i / 512) % 6]
            };
            word.to_le_bytes()
        })
        .collect();
    (keys, values)
}

type Legacy = (Box<[f32]>, Box<[f32]>, Box<[f32]>);
fn original_transfer_chain(
    context: &Context<'_>,
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    gate: &[f32],
    position: u32,
    matrix: &DeviceBuffer<'_>,
) -> Legacy {
    let q = upload(context, query).unwrap();
    let k = upload_bytes(context, keys).unwrap();
    let v = upload_bytes(context, values).unwrap();
    let mut y = allocate(context, Q).unwrap();
    context
        .mtp_dense_attend_f16(&q, &k, &v, &mut y, position)
        .unwrap();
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
    context
        .project_q8_1(
            matrix,
            &a,
            &mut y,
            ProjectionSpec {
                rows: 2560,
                columns: Q,
                kind: ProjectionKind::Dense(DenseFormat::Q8_0),
            },
        )
        .unwrap();
    let out = download(&y, 2560).unwrap();
    release([a, y]).unwrap();
    (attended, gated, out)
}

#[test]
#[ignore = "root schedules one changed MTP attended/gated/Out transport proof"]
fn retained_mtp_attention_gate_out_matches_legacy_transfers_and_cleans_refusals() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(160 * 1024 * 1024).unwrap();
    let failed = Rc::new(Cell::new(false));
    let weights = out_weights();
    let matrix = upload_bytes(&context, &weights).unwrap();
    for (position, zero) in [(0u32, false), (64, true)] {
        let shape = geometry(u64::from(position)).unwrap();
        let width = shape.width;
        let query: Vec<f32> = (0..Q)
            .map(|i| {
                if zero {
                    if i % 2 == 0 { -0. } else { 0. }
                } else {
                    (i % 17) as f32 / 64. - 8. / 64.
                }
            })
            .collect();
        let gate: Vec<f32> = (0..Q)
            .map(|i| {
                if zero {
                    if i % 2 == 0 { -0. } else { 0. }
                } else {
                    (i % 13) as f32 / 8. - 6. / 8.
                }
            })
            .collect();
        let query_bits: Vec<u32> = query.iter().map(|v| v.to_bits()).collect();
        let gate_bits: Vec<u32> = gate.iter().map(|v| v.to_bits()).collect();
        let (keys, values) = half_kv(width, zero);
        let legacy =
            original_transfer_chain(&context, &query, &keys, &values, &gate, position, &matrix);
        let charged = context.allocated_bytes();
        let attended =
            attend_retained(&context, &query, &keys, &values, &shape, failed.clone()).unwrap();
        exact(attended.values(), &legacy.0);
        assert_eq!(context.allocated_bytes(), charged + Q * 4);
        let gated = gate_retained(&context, attended, &gate).unwrap();
        exact(gated.values(), &legacy.1);
        assert_eq!(context.allocated_bytes(), charged + Q * 4);
        let mut actual_bytes = vec![0; Q * 4];
        gated
            .buffer(&context)
            .unwrap()
            .copy_to(&mut actual_bytes)
            .unwrap();
        assert_eq!(
            actual_bytes,
            legacy
                .1
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let actual =
            super::super::mtp::project_attention_out_numeric(&context, &matrix, &gated).unwrap();
        exact(&actual, &legacy.2);
        gated.close().unwrap();
        assert_eq!(context.allocated_bytes(), charged);
        assert_eq!(
            query.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            query_bits
        );
        assert_eq!(
            gate.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            gate_bits
        );
        println!("MTP_RETAINED PAIR width={width} zero={zero} exact_words=14848");
    }
    let mut unchanged = vec![0; weights.len()];
    matrix.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, weights);
    matrix.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);

    let query = vec![0.125; Q];
    let gate = vec![0.25; Q];
    let (keys, values) = half_kv(1, false);
    let shape = geometry(0).unwrap();
    assert_eq!(
        attend_retained(
            &context,
            &query[..Q - 1],
            &keys,
            &values,
            &shape,
            failed.clone()
        )
        .err(),
        Some(Error::InvalidDimension)
    );
    let mut bad_query = query.clone();
    bad_query[Q - 1] = f32::from_bits(0x7fc00001);
    assert_eq!(
        attend_retained(&context, &bad_query, &keys, &values, &shape, failed.clone()).err(),
        Some(Error::NonFinite)
    );
    assert_eq!(
        attend_retained(
            &context,
            &query,
            &keys[..1022],
            &values,
            &shape,
            failed.clone()
        )
        .err(),
        Some(Error::InvalidDimension)
    );
    let mut bad_keys = keys.clone();
    bad_keys[1022..].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert_eq!(
        attend_retained(&context, &query, &bad_keys, &values, &shape, failed.clone()).err(),
        Some(Error::NonFinite)
    );
    let mut bad_values = values.clone();
    bad_values[1022..].copy_from_slice(&0x7e01u16.to_le_bytes());
    assert_eq!(
        attend_retained(&context, &query, &keys, &bad_values, &shape, failed.clone()).err(),
        Some(Error::NonFinite)
    );
    // All operands are finite, but the original F32 dot overflows. The actual
    // retained attention's full D2H rejects before a gate can mask the failure.
    assert_eq!(
        attend_retained(
            &context,
            &vec![f32::MAX; Q],
            &0x7bffu16.to_le_bytes().repeat(512),
            &values,
            &shape,
            failed.clone()
        )
        .err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), 0);
    assert!(!failed.get());

    // Successful abandoned owners exercise the new Drop fallback. This is
    // ownership/abort evidence only, not an additional numeric oracle pair.
    let attended =
        attend_retained(&context, &query, &keys, &values, &shape, failed.clone()).unwrap();
    attended.close().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    let attended =
        attend_retained(&context, &query, &keys, &values, &shape, failed.clone()).unwrap();
    let abandoned = gate_retained(&context, attended, &gate).unwrap();
    assert_eq!(context.allocated_bytes(), Q * 4);
    drop(abandoned);
    assert_eq!(context.allocated_bytes(), 0);
    assert!(!failed.get());

    let foreign = device.create_context(160 * 1024 * 1024).unwrap();
    let mut bad_gate = gate.clone();
    bad_gate[Q - 1] = f32::NAN;
    for malformed in [&bad_gate[..], &gate[..Q - 1]] {
        let expected = if malformed.len() == Q {
            Error::NonFinite
        } else {
            Error::InvalidDimension
        };
        let attended =
            attend_retained(&context, &query, &keys, &values, &shape, failed.clone()).unwrap();
        assert_eq!(
            gate_retained(&context, attended, malformed).err(),
            Some(expected)
        );
        assert_eq!(context.allocated_bytes(), 0);
    }
    let attended =
        attend_retained(&context, &query, &keys, &values, &shape, failed.clone()).unwrap();
    assert_eq!(
        gate_retained(&foreign, attended, &gate).err(),
        Some(Error::IdentityMismatch)
    );
    assert_eq!(context.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);

    let attended =
        attend_retained(&context, &query, &keys, &values, &shape, failed.clone()).unwrap();
    let gated = gate_retained(&context, attended, &gate).unwrap();
    assert_eq!(gated.buffer(&foreign).err(), Some(Error::IdentityMismatch));
    let malformed = upload_bytes(&context, &[0; 2]).unwrap();
    let charged = context.allocated_bytes();
    assert_eq!(
        super::super::mtp::project_attention_out_numeric(&context, &malformed, &gated).err(),
        Some(Error::InvalidDimension)
    );
    assert_eq!(context.allocated_bytes(), charged);
    malformed.release().unwrap();
    let mut bad_weights = out_weights();
    let end = bad_weights.len();
    bad_weights[end - 34..end - 32].copy_from_slice(&0x7c00u16.to_le_bytes());
    let matrix = upload_bytes(&context, &bad_weights).unwrap();
    let charged = context.allocated_bytes();
    assert_eq!(
        super::super::mtp::project_attention_out_numeric(&context, &matrix, &gated).err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
    // Explicit shared-policy flag, not injected device failure. No operation
    // may clear it; teardown still frees the actual successful owner and matrix.
    failed.set(true);
    assert_eq!(
        attend_retained(&context, &query, &keys, &values, &shape, failed.clone()).err(),
        Some(Error::CudaExecution)
    );
    assert_eq!(gated.buffer(&context).err(), Some(Error::CudaExecution));
    assert_eq!(
        super::super::mtp::project_attention_out_numeric(&context, &matrix, &gated).err(),
        Some(Error::CudaExecution)
    );
    assert_eq!(context.allocated_bytes(), charged);
    assert_eq!(gated.close(), Err(Error::CudaExecution));
    matrix.release().unwrap();
    assert!(failed.get());
    assert_eq!(context.allocated_bytes(), 0);
    context.synchronize().unwrap();
    context.close().unwrap();
    foreign.close().unwrap();
    println!(
        "MTP_RETAINED COMPLETE exact_words=29696 finite_cases=2 guard_refusals=15 abort_cleanup_cases=2 allocated=0"
    );
}
