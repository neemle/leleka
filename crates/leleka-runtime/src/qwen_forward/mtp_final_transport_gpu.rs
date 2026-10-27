//! Independent original re-upload chain versus invocation-local final transport.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::*;
use crate::qwen_forward::qsa_index::{upload, upload_bytes};
use leleka_cuda_driver::Driver;

fn bf16(rows: usize, columns: usize, seed: usize) -> Vec<u8> {
    (0..rows)
        .flat_map(|r| {
            (0..columns).flat_map(move |c| {
                let x = ((r + 3 * c + seed) % 17) as f32 / 4096. - 8. / 4096.;
                ((x.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}
fn source(n: usize, modulus: usize, center: f32, divisor: f32, zero: bool) -> Vec<f32> {
    (0..n)
        .map(|i| {
            if zero {
                if i.is_multiple_of(2) { -0. } else { 0. }
            } else {
                ((i % modulus) as f32 - center) / divisor
            }
        })
        .collect()
}
fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word {i}");
    }
}
fn original(
    ctx: &Context<'_>,
    matrices: [&DeviceBuffer<'_>; 3],
    inputs: Inputs<'_>,
) -> Vec<Box<[f32]>> {
    // Qualified original kernels with the original host readback/re-upload at
    // every boundary. This never calls the candidate transport or host math.
    let streams = upload(ctx, inputs.streams).unwrap();
    let block = upload(ctx, inputs.block).unwrap();
    let inject = upload(ctx, inputs.inject).unwrap();
    let mut residual = ctx.allocate(40960).unwrap();
    ctx.gr_inject_residual_f32(&streams, &block, &inject, &mut residual)
        .unwrap();
    let mut trace = vec![download(&residual, 10240).unwrap()];
    for b in [residual, inject, block, streams] {
        b.release().unwrap();
    }
    let residual = upload(ctx, &trace[0]).unwrap();
    let mut normalized = ctx.allocate(40960).unwrap();
    ctx.gr_norm_f32(&residual, matrices[0], 1e-6, &mut normalized)
        .unwrap();
    trace.push(download(&normalized, 10240).unwrap());
    for b in [normalized, residual] {
        b.release().unwrap();
    }
    let normalized = upload(ctx, &trace[1]).unwrap();
    let mut down = ctx.allocate(1280).unwrap();
    ctx.bf16_f32(
        matrices[1],
        &normalized,
        &mut down,
        Bf16ProjectionShape {
            rows: 320,
            columns: 10240,
        },
    )
    .unwrap();
    trace.push(download(&down, 320).unwrap());
    for b in [down, normalized] {
        b.release().unwrap();
    }
    let down = upload(ctx, &trace[2]).unwrap();
    let mut activated = ctx.allocate(1280).unwrap();
    ctx.gr_down_silu_hc_f32(&down, &mut activated).unwrap();
    trace.push(download(&activated, 320).unwrap());
    for b in [activated, down] {
        b.release().unwrap();
    }
    let activated = upload(ctx, &trace[3]).unwrap();
    let mut gates = ctx.allocate(40960).unwrap();
    ctx.bf16_f32(
        matrices[2],
        &activated,
        &mut gates,
        Bf16ProjectionShape {
            rows: 10240,
            columns: 320,
        },
    )
    .unwrap();
    trace.push(download(&gates, 10240).unwrap());
    for b in [gates, activated] {
        b.release().unwrap();
    }
    let normalized = upload(ctx, &trace[1]).unwrap();
    let gates = upload(ctx, &trace[4]).unwrap();
    let mut products = ctx.allocate(40960).unwrap();
    let mut mixed = ctx.allocate(10240).unwrap();
    ctx.gr_gate_mean_final_unfused_f32(&normalized, &gates, &mut products, &mut mixed)
        .unwrap();
    trace.push(download(&products, 10240).unwrap());
    trace.push(download(&mixed, 2560).unwrap());
    for b in [mixed, products, gates, normalized] {
        b.release().unwrap();
    }
    trace
}
fn owned_residual(transport: &mut Transport<'_>) -> Finite {
    transport.upload(Role::Streams, &[0.125; 10240]).unwrap();
    transport.upload(Role::Block, &[0.25; 2560]).unwrap();
    transport.upload(Role::Inject, &[1.; 4]).unwrap();
    let ctx = transport.context;
    transport
        .produce(Role::Residual, |v, out| {
            ctx.gr_inject_residual_f32(
                at(v, Role::Streams)?,
                at(v, Role::Block)?,
                at(v, Role::Inject)?,
                out,
            )
            .map_err(driver_error)
        })
        .unwrap()
}

#[test]
#[ignore = "root schedules one new retained MTP final component proof"]
fn retained_final_matches_original_reuploads_and_fences_invocation_abort() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(160 * 1024 * 1024).unwrap();
    let gamma = vec![1.; 10240];
    let down_bytes = bf16(320, 10240, 0);
    let mut up_bytes = bf16(10240, 320, 1);
    let norm = upload(&ctx, &gamma).unwrap();
    let down = upload_bytes(&ctx, &down_bytes).unwrap();
    let mut up = upload_bytes(&ctx, &up_bytes).unwrap();
    let charged = ctx.allocated_bytes();
    assert_eq!(charged, 13_148_160);
    for zero in [false, true] {
        let streams = source(10240, 19, 9., 64., zero);
        let block = source(2560, 13, 6., 128., zero);
        let inject = [0.25, -0.5, 0.75, 1.];
        let snapshot: Vec<_> = streams
            .iter()
            .chain(&block)
            .chain(&inject)
            .map(|x| x.to_bits())
            .collect();
        let expected = original(
            &ctx,
            [&norm, &down, &up],
            Inputs {
                streams: &streams,
                block: &block,
                inject: &inject,
            },
        );
        assert_eq!(ctx.allocated_bytes(), charged);
        let failed = Rc::new(Cell::new(false));
        let (actual, trace) = compose_observed(
            &ctx,
            [&norm, &down, &up],
            &gamma,
            Inputs {
                streams: &streams,
                block: &block,
                inject: &inject,
            },
            failed.clone(),
        )
        .unwrap();
        assert_eq!(trace.len(), 7);
        let roles = [
            Role::Residual,
            Role::Normalized,
            Role::Down,
            Role::Activated,
            Role::Gates,
            Role::Products,
            Role::Mixed,
        ];
        for ((role, values), (wanted_role, wanted)) in trace.iter().zip(roles.iter().zip(&expected))
        {
            assert_eq!(role, wanted_role);
            exact(values, wanted);
        }
        exact(&actual.streams, &expected[0]);
        exact(&actual.mixed, &expected[6]);
        assert_eq!(
            streams
                .iter()
                .chain(&block)
                .chain(&inject)
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            snapshot
        );
        assert!(!failed.get());
        assert_eq!(ctx.allocated_bytes(), charged);
        println!("MTP_FINAL zero={zero} trace_words=44160 returned_words=12800 exact=true");
    }
    let streams = vec![0.125; 10240];
    let block = vec![0.25; 2560];
    let inject = [1.; 4];
    for short in 0..4 {
        let result = compose(
            &ctx,
            [&norm, &down, &up],
            if short == 3 { &gamma[..10239] } else { &gamma },
            Inputs {
                streams: if short == 0 {
                    &streams[..10239]
                } else {
                    &streams
                },
                block: if short == 1 { &block[..2559] } else { &block },
                inject: if short == 2 { &inject[..3] } else { &inject },
            },
            Rc::new(Cell::new(false)),
        );
        assert!(matches!(result, Err(Error::InvalidDimension)));
        assert_eq!(ctx.allocated_bytes(), charged);
    }
    for raw in [0x7fc00001, 0x7f800000, 0xff800000] {
        let mut malformed = streams.clone();
        malformed[10239] = f32::from_bits(raw);
        assert!(matches!(
            compose(
                &ctx,
                [&norm, &down, &up],
                &gamma,
                Inputs {
                    streams: &malformed,
                    block: &block,
                    inject: &inject
                },
                Rc::new(Cell::new(false))
            ),
            Err(Error::NonFinite)
        ));
        assert_eq!(ctx.allocated_bytes(), charged);
    }
    // Genuine late final-Up nonfinite producer, not an arbitrary ready tensor.
    let last = up_bytes.len() - 2;
    let saved: [u8; 2] = up_bytes[last..].try_into().unwrap();
    up_bytes[last..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    up.copy_from(&up_bytes).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            [&norm, &down, &up],
            &gamma,
            Inputs {
                streams: &streams,
                block: &block,
                inject: &inject
            },
            Rc::new(Cell::new(false))
        ),
        Err(Error::NonFinite)
    ));
    assert_eq!(ctx.allocated_bytes(), charged);
    up_bytes[last..].copy_from_slice(&saved);
    up.copy_from(&up_bytes).unwrap();
    let foreign = device.create_context(160 * 1024 * 1024).unwrap();
    let foreign_norm = upload(&foreign, &gamma).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            [&foreign_norm, &down, &up],
            &gamma,
            Inputs {
                streams: &streams,
                block: &block,
                inject: &inject
            },
            Rc::new(Cell::new(false))
        ),
        Err(Error::IdentityMismatch)
    ));
    assert_eq!(ctx.allocated_bytes(), charged);
    foreign_norm.release().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    let mut first = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
    let finite = owned_residual(&mut first);
    assert_eq!(
        first.validate(&finite, Role::Normalized),
        Err(Error::IdentityMismatch)
    );
    let second = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
    assert_eq!(
        second.validate(&finite, Role::Residual),
        Err(Error::IdentityMismatch)
    );
    second.finish(Ok(())).unwrap();
    assert_eq!(
        first.upload(Role::Residual, &[0.; 10240]),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(
        first.upload(Role::Streams, &streams),
        Err(Error::IdentityMismatch)
    );
    first.release(Role::Residual).unwrap();
    assert_eq!(
        first.validate(&finite, Role::Residual),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(
        first.finish::<()>(Err(Error::NonFinite)),
        Err(Error::NonFinite)
    );
    assert_eq!(ctx.allocated_bytes(), charged);
    // Drop with a real allocated input is a genuine abort cleanup; manual
    // sticky state tests policy only and never simulates a driver fault.
    {
        let mut t = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
        t.upload(Role::Streams, &streams).unwrap();
    }
    assert_eq!(ctx.allocated_bytes(), charged);
    let sticky = Rc::new(Cell::new(true));
    assert!(matches!(
        Transport::new(&ctx, sticky.clone()),
        Err(Error::CudaExecution)
    ));
    assert!(sticky.get());
    let tiny = device.create_context(FINAL_PEAK - 1).unwrap();
    assert!(matches!(
        Transport::new(&tiny, Rc::new(Cell::new(false))),
        Err(Error::InputAllocation)
    ));
    assert_eq!(tiny.allocated_bytes(), 0);
    tiny.close().unwrap();
    let mut copy = vec![0; down_bytes.len()];
    down.copy_to(&mut copy).unwrap();
    assert_eq!(copy, down_bytes);
    copy.resize(up_bytes.len(), 0);
    up.copy_to(&mut copy).unwrap();
    assert_eq!(copy, up_bytes);
    exact(&download(&norm, 10240).unwrap(), &gamma);
    for b in [up, down, norm] {
        b.release().unwrap();
    }
    assert_eq!(ctx.allocated_bytes(), 0);
    ctx.close().unwrap();
    println!(
        "MTP_FINAL total_exact_words=113920 guards=16 aborts=2 cleanup=0 sticky_policy_only=true"
    );
}
