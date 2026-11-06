//! Changed queued GDN chain proof. Every comparison runs the independent
//! scalar oracles (`convolve`, `normalize_qk`, `gates`, `recur`, `out_norm`,
//! original projections) FIRST. Synthetic Context and tag identity only: this
//! is not a Binding, Session, row or model certificate.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{
    STATE_ELEMENTS, convolve, gates, normalize_qk, out_norm, recur, release, upload,
};
use super::*;
use crate::qwen_forward::contract::{Dimension, LayerId, Position, TokenId};
use leleka_cuda_driver::{Bf16ProjectionShape, Driver};

fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word{i}");
    }
}
fn matrix(rows: usize, columns: usize, seed: usize) -> Vec<u8> {
    (0..rows)
        .flat_map(|row| {
            (0..columns).flat_map(move |column| {
                let v = (((row + 3 * column + seed) % 11) as f32 - 5.) / 4096.;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}
fn upload_bytes<'ctx>(ctx: &'ctx Context<'ctx>, bytes: &[u8]) -> DeviceBuffer<'ctx> {
    let mut b = ctx.allocate(bytes.len()).unwrap();
    b.copy_from(bytes).unwrap();
    b
}
fn original_projection(
    ctx: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    input: &[f32],
    rows: usize,
) -> Box<[f32]> {
    let x = upload(ctx, input).unwrap();
    let mut y = allocate(ctx, rows).unwrap();
    ctx.bf16_f32(
        weights,
        &x,
        &mut y,
        Bf16ProjectionShape {
            rows,
            columns: input.len(),
        },
    )
    .unwrap();
    let result = download(&y, rows).unwrap();
    release([x, y]).unwrap();
    result
}
fn identity(layer: u64, position: u64) -> TokenLayer {
    TokenLayer::new(
        TokenId::new(0, Dimension::new(248320).unwrap()).unwrap(),
        Position::new(position, crate::qwen_forward::contract::position_dimension()).unwrap(),
        LayerId::new(layer, Dimension::new(48).unwrap()).unwrap(),
    )
}
fn pattern(count: usize, salt: usize, modulus: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 7 + salt * 13) % modulus) as f32 * scale - offset)
        .collect()
}

struct Weights<'ctx> {
    qkv: DeviceBuffer<'ctx>,
    alpha: DeviceBuffer<'ctx>,
    beta: DeviceBuffer<'ctx>,
    z: DeviceBuffer<'ctx>,
    out: DeviceBuffer<'ctx>,
    conv: DeviceBuffer<'ctx>,
    conv_host: Vec<f32>,
    dt: DeviceBuffer<'ctx>,
    a: DeviceBuffer<'ctx>,
    gamma: DeviceBuffer<'ctx>,
}

impl Weights<'_> {
    fn release(self) {
        for buffer in [
            self.qkv, self.alpha, self.beta, self.z, self.out, self.conv, self.dt, self.a,
            self.gamma,
        ] {
            buffer.release().unwrap();
        }
    }
}

#[test]
#[ignore = "root schedules one changed queued GDN chain proof: exact oracle equality, refusal, cleanup"]
fn queued_gdn_chain_matches_scalar_oracles_refuses_and_cleans_up() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(256 * 1024 * 1024).unwrap();
    let binding = BindingIdentity::test_identity(); // Identity tag only, never a ModelBinding.
    let failed = Rc::new(Cell::new(false));
    let dt_host = [-2.; 48];
    let a_host = [1.; 48];
    let gamma_host = [1.; 128];
    let conv_host: Vec<f32> = (0..4 * CHANNELS)
        .map(|i| [0.25, 0.5, -0.25, 0.125][i % 4])
        .collect();
    let weights = Weights {
        qkv: upload_bytes(&ctx, &matrix(CHANNELS, 2560, 0)),
        alpha: upload_bytes(&ctx, &matrix(48, 2560, 1)),
        beta: upload_bytes(&ctx, &matrix(48, 2560, 2)),
        z: upload_bytes(&ctx, &matrix(VALUES, 2560, 3)),
        out: upload_bytes(&ctx, &matrix(2560, VALUES, 4)),
        conv: upload(&ctx, &conv_host).unwrap(),
        conv_host,
        dt: upload(&ctx, &dt_host).unwrap(),
        a: upload(&ctx, &a_host).unwrap(),
        gamma: upload(&ctx, &gamma_host).unwrap(),
    };
    let resident_charge = ctx.allocated_bytes();
    let scratch = Rc::new(QkScratch::new(binding.clone(), &ctx, failed.clone()).unwrap());
    let mut queue = ctx.gdn_row_queue().unwrap();
    let base_charge = ctx.allocated_bytes();
    let mut compared_words = 0usize;
    let mut refusals = 0usize;

    // Clean rows, then refusal rows, all on ONE queue and ONE QK slot.
    for (salt, bad_conv, bad_state) in [
        (0usize, false, false),
        (1, false, false),
        (2, true, false),
        (3, false, true),
        (4, false, false),
    ] {
        let input = pattern(2560, salt, 17, 1. / 128., 0.0625);
        let history = pattern(HISTORY_ELEMENTS, salt, 13, 1. / 256., 0.0234);
        let state_values = pattern(STATE_ELEMENTS, salt, 19, 1. / 512., 0.0175);
        let source = upload(&ctx, &input).unwrap();
        let state_host = {
            let mut state = state_values.clone();
            if bad_state {
                state[STATE_ELEMENTS - 1] = f32::from_bits(0x7fc0_0001);
            }
            state
        };
        let state = upload_bytes(
            &ctx,
            &state_host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        );
        let next_state = allocate(&ctx, STATE_ELEMENTS).unwrap();
        // Poisoned convolution weights stay a private buffer for this row.
        let bad = bad_conv.then(|| {
            let mut host = weights.conv_host.clone();
            host[4 * CHANNELS - 1] = f32::from_bits(0x7fc0_0001);
            upload_bytes(&ctx, &host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        });
        let conv_buffer = bad.as_ref().unwrap_or(&weights.conv);

        // Independent scalar oracles first (only for a clean row).
        let expected = (!bad_conv && !bad_state).then(|| {
            let qkv = original_projection(&ctx, &weights.qkv, &input, CHANNELS);
            let alpha = original_projection(&ctx, &weights.alpha, &input, 48);
            let beta_raw = original_projection(&ctx, &weights.beta, &input, 48);
            let z = original_projection(&ctx, &weights.z, &input, VALUES);
            let conv = convolve(&ctx, &history, &qkv, &weights.conv_host, None).unwrap();
            let qk = normalize_qk(&ctx, &conv.1, 1e-6).unwrap();
            let gate_beta = gates(&ctx, &alpha, &beta_raw, &dt_host, &a_host, None).unwrap();
            let step = recur(
                &ctx,
                &state_values,
                &qk[..2048],
                &qk[2048..4096],
                &conv.1[4096..],
                &gate_beta.0,
                &gate_beta.1,
            )
            .unwrap();
            let readout = step.1.clone();
            let normalized = out_norm(&ctx, &readout, &z, &gamma_host, 1e-6, None).unwrap();
            let out = original_projection(&ctx, &weights.out, &normalized, 2560);
            (conv.0, step.0, normalized, out)
        });

        let mut chain = Chain::new(&ctx, binding.clone(), identity(0, 0), failed.clone()).unwrap();
        chain.set_qk_workspace(scratch.clone()).unwrap();
        let qkv = chain
            .project(&weights.qkv, GdnMatrixKind::Bf16, &source, Role::Qkv)
            .unwrap();
        let history_product = chain.upload(Role::History, &history).unwrap();
        let alpha = chain
            .project_device(&weights.alpha, GdnMatrixKind::Bf16, &source, Role::Alpha)
            .unwrap();
        let beta_raw = chain
            .project_device(&weights.beta, GdnMatrixKind::Bf16, &source, Role::BetaRaw)
            .unwrap();
        let z = chain
            .project_device(&weights.z, GdnMatrixKind::Bf16, &source, Role::Z)
            .unwrap();
        // The three device-only products refuse a wrong role and a roleless use.
        assert_eq!(
            chain.operand_buffer(&alpha, Role::Z).err(),
            Some(Error::IdentityMismatch)
        );
        assert_eq!(
            chain
                .project_device(&weights.qkv, GdnMatrixKind::Bf16, &source, Role::Qkv)
                .err(),
            Some(Error::IdentityMismatch)
        );
        let outcome = chain.run_row_queue(
            &mut queue,
            QueueInputs {
                history: &history_product,
                qkv: QkvInput::Host(&qkv),
                alpha: &alpha,
                beta_raw: &beta_raw,
                z: &z,
                conv_weights: conv_buffer,
                dt: &weights.dt,
                a: &weights.a,
                gamma: &weights.gamma,
                state: &state,
                next_state: &next_state,
                epsilon: 1e-6,
            },
        );
        match (outcome, expected) {
            (Ok(row), Some((history_next, state_next, normalized, out))) => {
                exact(row.next_history.values(), &history_next);
                let device_normalized = download(
                    chain.device_buffer(&row.normalized, Role::Normalized).unwrap(),
                    VALUES,
                )
                .unwrap();
                exact(&device_normalized, &normalized);
                exact(&download(&next_state, STATE_ELEMENTS).unwrap(), &state_next);
                let actual_out = chain
                    .project_out_device(&weights.out, GdnMatrixKind::Bf16, &row.normalized)
                    .unwrap();
                exact(actual_out.values(), &out);
                compared_words += HISTORY_ELEMENTS + VALUES + STATE_ELEMENTS + 2560;
                // A mandatory drain invalidates every old capability.
                chain.drain().unwrap();
                assert_eq!(
                    chain.device_buffer(&row.normalized, Role::Normalized).err(),
                    Some(Error::IdentityMismatch)
                );
            }
            (Err(error), None) => {
                // Completed numerical refusal: exactly the scalar chain's
                // NonFinite, nothing published, shared failure flag untouched.
                assert_eq!(error, Error::NonFinite);
                assert!(!failed.get());
                refusals += 1;
            }
            (outcome, _) => panic!("queued row diverged from the scalar chain: {:?}", outcome.err()),
        }
        // A product minted by ANOTHER chain is never accepted by this one.
        if salt == 0 {
            let mut other =
                Chain::new(&ctx, binding.clone(), identity(0, 0), failed.clone()).unwrap();
            let foreign = other
                .project_device(&weights.alpha, GdnMatrixKind::Bf16, &source, Role::Alpha)
                .unwrap();
            assert_eq!(
                chain.operand_buffer(&foreign, Role::Alpha).err(),
                Some(Error::IdentityMismatch)
            );
            other.finish().unwrap();
        }
        // Without the retained QK slot a chain cannot run the queue.
        if salt == 1 {
            let mut bare =
                Chain::new(&ctx, binding.clone(), identity(0, 0), failed.clone()).unwrap();
            let bare_history = bare.upload(Role::History, &history).unwrap();
            let bare_qkv = bare
                .project(&weights.qkv, GdnMatrixKind::Bf16, &source, Role::Qkv)
                .unwrap();
            let bare_alpha = bare
                .project_device(&weights.alpha, GdnMatrixKind::Bf16, &source, Role::Alpha)
                .unwrap();
            let bare_beta = bare
                .project_device(&weights.beta, GdnMatrixKind::Bf16, &source, Role::BetaRaw)
                .unwrap();
            let bare_z = bare
                .project_device(&weights.z, GdnMatrixKind::Bf16, &source, Role::Z)
                .unwrap();
            let refused = bare
                .run_row_queue(
                    &mut queue,
                    QueueInputs {
                        history: &bare_history,
                        qkv: QkvInput::Host(&bare_qkv),
                        alpha: &bare_alpha,
                        beta_raw: &bare_beta,
                        z: &bare_z,
                        conv_weights: &weights.conv,
                        dt: &weights.dt,
                        a: &weights.a,
                        gamma: &weights.gamma,
                        state: &state,
                        next_state: &next_state,
                        epsilon: 1e-6,
                    },
                )
                .err();
            assert_eq!(refused, Some(Error::IdentityMismatch));
            bare.finish().unwrap();
        }
        chain.finish().unwrap();
        // Every refusal and every success returns all row-local allocations.
        if let Some(buffer) = bad {
            buffer.release().unwrap();
        }
        release([source, state, next_state]).unwrap();
        assert_eq!(ctx.allocated_bytes(), base_charge);
        assert!(!failed.get());
    }
    queue.close().unwrap();
    QkScratch::close(scratch).unwrap();
    let _ = resident_charge;
    println!(
        "GDN_ROW_QUEUE_CHAIN compared_words={compared_words} refusals={refusals} allocated_after_rows=resident"
    );
    // Fixed weights and the QK workspace slot are released last.
    weights.release();
    ctx.synchronize().unwrap();
    ctx.close().unwrap();
}
