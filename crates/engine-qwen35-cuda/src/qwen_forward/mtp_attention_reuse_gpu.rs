//! New retained attention transport proof; no model/provider capability fixture.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::{
    Cell, Context, DenseGeometry, DenseKv, DeviceBuffer, Error, KvWindow, ModelBinding, MoeWeightCache,
    MtpAttentionRead, MtpFrame, MtpKind, MtpRole, MtpSession, Q, QwenSession, Rc, Result, RetainedAttended,
    RetainedGated, Stage, allocate, attend, attend_retained, download, gate_retained, geometry, release, upload,
    upload_bytes,
};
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
fn transfer_attend(context: &Context<'_>, query: &[f32], (keys, values): (&[u8], &[u8]), position: u32) -> Box<[f32]> {
    let q = upload(context, query).unwrap();
    let k = upload_bytes(context, keys).unwrap();
    let v = upload_bytes(context, values).unwrap();
    let mut y = allocate(context, Q).unwrap();
    context
        .mtp_dense_attend_f16(&q, leleka_cuda_driver::MtpDenseKv { keys: &k, values: &v }, &mut y, position)
        .unwrap();
    let attended = download(&y, Q).unwrap();
    release([q, k, v, y]).unwrap();
    attended
}
fn transfer_gate(context: &Context<'_>, attended: &[f32], gate: &[f32]) -> Box<[f32]> {
    let a = upload(context, attended).unwrap();
    let g = upload(context, gate).unwrap();
    let mut y = allocate(context, Q).unwrap();
    context.qsa_gate_f32(&a, &g, &mut y).unwrap();
    let gated = download(&y, Q).unwrap();
    release([a, g, y]).unwrap();
    gated
}
fn transfer_out(context: &Context<'_>, gated: &[f32], matrix: &DeviceBuffer<'_>) -> Box<[f32]> {
    let a = upload(context, gated).unwrap();
    let mut y = allocate(context, 2560).unwrap();
    let spec = ProjectionSpec { rows: 2560, columns: Q, kind: ProjectionKind::Dense(DenseFormat::Q8_0) };
    context.project_q8_1(matrix, &a, &mut y, spec).unwrap();
    let out = download(&y, 2560).unwrap();
    release([a, y]).unwrap();
    out
}
/// The query, half-precision KV bytes and position of one MTP dense attention pass.
#[derive(Clone, Copy)]
struct AttendInput<'a> {
    query: &'a [f32],
    keys: &'a [u8],
    values: &'a [u8],
    position: u32,
}
fn original_transfer_chain(
    context: &Context<'_>,
    attend: AttendInput<'_>,
    gate: &[f32],
    matrix: &DeviceBuffer<'_>,
) -> Legacy {
    let AttendInput { query, keys, values, position } = attend;
    let attended = transfer_attend(context, query, (keys, values), position);
    let gated = transfer_gate(context, &attended, gate);
    let out = transfer_out(context, &gated, matrix);
    (attended, gated, out)
}
#[test]
#[ignore = "root schedules one changed MTP attended/gated/Out transport proof"]
fn retained_mtp_attention_gate_out_matches_legacy_transfers_and_cleans_refusals() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(160 * 1024 * 1024).unwrap();
    let env = Env { context: &context, failed: Rc::new(Cell::new(false)) };
    env.pair_cases();
    let tiny = Tiny::new();
    env.attend_shape_refusals(&tiny);
    env.attend_overflow_refusal(&tiny);
    env.abandoned_owners(&tiny);
    let foreign = device.create_context(160 * 1024 * 1024).unwrap();
    env.gate_refusals(&tiny, &foreign);
    let (gated, matrix) = env.out_refusals(&tiny, &foreign);
    env.failed_policy(&tiny, gated, matrix);
    context.synchronize().unwrap();
    context.close().unwrap();
    foreign.close().unwrap();
    println!(
        "MTP_RETAINED COMPLETE exact_words=29696 finite_cases=2 guard_refusals=15 abort_cleanup_cases=2 allocated=0"
    );
}

#[path = "mtp_attention_reuse_gpu/phases.rs"]
mod phases;
use phases::{Env, Tiny};
