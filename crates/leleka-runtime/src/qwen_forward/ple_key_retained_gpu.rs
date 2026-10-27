//! Whole Value and retained PLE versus the unchanged forty-tile baseline.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{ple_upload, ple_upload_f32};
use super::*;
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
struct Matrices<'ctx> {
    key: DeviceBuffer<'ctx>,
    value: DeviceBuffer<'ctx>,
    aux: [DeviceBuffer<'ctx>; 4],
}
impl<'ctx> Matrices<'ctx> {
    fn new(ctx: &'ctx Context<'_>) -> Self {
        Self {
            key: ple_upload(ctx, &bf16(10240, 2560, 2)).unwrap(),
            value: ple_upload(ctx, &value_bytes()).unwrap(),
            aux: [
                ple_upload_f32(ctx, &[1.; 10240]).unwrap(),
                ple_upload_f32(ctx, &[1.; 10240]).unwrap(),
                ple_upload_f32(ctx, &[1.; 10240]).unwrap(),
                ple_upload(ctx, &bf16(4, 10240, 4)).unwrap(),
            ],
        }
    }
    fn aux(&self) -> [&DeviceBuffer<'ctx>; 4] {
        [&self.aux[0], &self.aux[1], &self.aux[2], &self.aux[3]]
    }
    fn unchanged(&self) {
        let check = |buffer: &DeviceBuffer<'_>, expected: Vec<u8>| {
            let mut actual = vec![0; expected.len()];
            buffer.copy_to(&mut actual).unwrap();
            assert_eq!(actual, expected);
        };
        check(&self.key, bf16(10240, 2560, 2));
        check(&self.value, value_bytes());
        for norm in &self.aux[..3] {
            exact(&ple_download(norm, 10240).unwrap(), &[1.; 10240]);
        }
        check(&self.aux[3], bf16(4, 10240, 4));
    }
    fn close(self) {
        for b in self.aux {
            b.release().unwrap();
        }
        self.value.release().unwrap();
        self.key.release().unwrap();
    }
}
fn value_bytes() -> Vec<u8> {
    (0..40).flat_map(|tile| bf16(64, 2560, tile + 3)).collect()
}
fn run(ctx: &Context<'_>, count: usize, kernel: impl FnOnce(&mut DeviceBuffer<'_>)) -> Box<[f32]> {
    let mut out = ctx.allocate(count * 4).unwrap();
    kernel(&mut out);
    let values = ple_download(&out, count).unwrap();
    out.release().unwrap();
    values
}
fn original(
    ctx: &Context<'_>,
    matrices: &Matrices<'_>,
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
) -> Observations {
    // The original cached Key full projection and Value forty-tile serial-f64
    // kernels run first. Every later dependency is re-uploaded from its genuine
    // full readback, as in the previous production chain.
    let emb = ple_upload_f32(ctx, embedding).unwrap();
    let key = run(ctx, 10240, |out| {
        ctx.bf16_f32(
            &matrices.key,
            &emb,
            out,
            Bf16ProjectionShape {
                rows: 10240,
                columns: 2560,
            },
        )
        .unwrap()
    });
    let mut trace = vec![(Role::Key, key)];
    let mut value = Vec::with_capacity(2560);
    for tile in 0..40 {
        // One ephemeral literal legacy tile at a time. The new whole matrix
        // has exactly these bytes, checked after the candidate comparisons.
        let matrix = ple_upload(ctx, &bf16(64, 2560, tile + 3)).unwrap();
        let output = run(ctx, 64, |out| {
            ctx.ple_value_bf16_f32(&emb, &matrix, out).unwrap()
        });
        value.extend_from_slice(&output);
        matrix.release().unwrap();
    }
    trace.push((Role::Value, value.clone().into_boxed_slice()));
    emb.release().unwrap();
    let raw_key = ple_upload_f32(ctx, &trace[0].1).unwrap();
    let key = run(ctx, 10240, |out| {
        ctx.ple_grouped_norm_f32(&raw_key, &matrices.aux[0], out)
            .unwrap()
    });
    raw_key.release().unwrap();
    trace.push((Role::KeyNorm, key));
    let residual = ple_upload_f32(ctx, streams).unwrap();
    let query = run(ctx, 10240, |out| {
        ctx.ple_grouped_norm_f32(&residual, &matrices.aux[1], out)
            .unwrap()
    });
    residual.release().unwrap();
    trace.push((Role::QueryNorm, query));
    let key = ple_upload_f32(ctx, &trace[2].1).unwrap();
    let query = ple_upload_f32(ctx, &trace[3].1).unwrap();
    let gate = run(ctx, 4, |out| {
        ctx.ple_signed_gate_f32(&key, &query, out).unwrap()
    });
    for b in [query, key] {
        b.release().unwrap();
    }
    trace.push((Role::Gate, gate));
    let value = ple_upload_f32(ctx, &value).unwrap();
    let gate = ple_upload_f32(ctx, &trace[4].1).unwrap();
    let gated = run(ctx, 10240, |out| {
        ctx.ple_broadcast_f32(&value, &gate, out).unwrap()
    });
    for b in [gate, value] {
        b.release().unwrap();
    }
    trace.push((Role::Gated, gated));
    let gated = ple_upload_f32(ctx, &trace[5].1).unwrap();
    let normalized = run(ctx, 10240, |out| {
        ctx.ple_grouped_norm_f32(&gated, &matrices.aux[2], out)
            .unwrap()
    });
    gated.release().unwrap();
    trace.push((Role::Normalized, normalized));
    let prior = ple_upload_f32(ctx, history).unwrap();
    let normalized = ple_upload_f32(ctx, &trace[6].1).unwrap();
    let mut conv = ctx.allocate(40960).unwrap();
    let mut next = ctx.allocate(368640).unwrap();
    ctx.ple_conv_history_f32(&prior, &normalized, &matrices.aux[3], &mut conv, &mut next)
        .unwrap();
    trace.push((Role::Conv, ple_download(&conv, 10240).unwrap()));
    trace.push((Role::History, ple_download(&next, 92160).unwrap()));
    for b in [next, conv, normalized, prior] {
        b.release().unwrap();
    }
    let residual = ple_upload_f32(ctx, streams).unwrap();
    let gated = ple_upload_f32(ctx, &trace[5].1).unwrap();
    let conv = ple_upload_f32(ctx, &trace[7].1).unwrap();
    let result = run(ctx, 10240, |out| {
        ctx.ple_residual_f32(&residual, &gated, &conv, out).unwrap()
    });
    for b in [conv, gated, residual] {
        b.release().unwrap();
    }
    trace.push((Role::Streams, result));
    trace
}
fn owned_key(transport: &mut Transport<'_>, matrices: &Matrices<'_>) -> Finite {
    let input = transport.upload(&[0.125; 2560]).unwrap();
    let ctx = transport.context;
    transport
        .produce(Role::Key, |v, out| {
            ctx.bf16_f32(
                &matrices.key,
                at(v, input)?,
                out,
                Bf16ProjectionShape {
                    rows: 10240,
                    columns: 2560,
                },
            )
            .map_err(ple_driver_error)
        })
        .unwrap()
}

#[test]
#[ignore = "root schedules one new retained PLE Key component proof"]
fn retained_key_and_whole_value_match_original_40_tiles_and_fence_abort() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(256 * 1024 * 1024).unwrap();
    let mut matrices = Matrices::new(&ctx);
    let charged = ctx.allocated_bytes();
    assert_eq!(charged, 65_740_800);
    for zero in [false, true] {
        let embedding = source(2560, 17, 8., 64., zero);
        let streams = source(10240, 19, 9., 64., zero);
        let history = source(92160, 23, 11., 128., zero);
        let snapshot: Vec<_> = embedding
            .iter()
            .chain(&streams)
            .chain(&history)
            .map(|x| x.to_bits())
            .collect();
        let expected = original(&ctx, &matrices, &embedding, &streams, &history);
        assert_eq!(ctx.allocated_bytes(), charged);
        let failed = Rc::new(Cell::new(false));
        let (actual, trace) = compose_observed(
            &ctx,
            &matrices.key,
            &matrices.value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            failed.clone(),
        )
        .unwrap();
        assert_eq!(trace.len(), 10);
        assert_eq!(trace.iter().map(|(_, v)| v.len()).sum::<usize>(), 166404);
        for ((role, values), (wanted_role, wanted)) in trace.iter().zip(&expected) {
            assert_eq!(role, wanted_role);
            exact(values, wanted);
        }
        exact(&actual.streams, &expected[9].1);
        exact(&actual.history, &expected[8].1);
        assert_eq!(
            embedding
                .iter()
                .chain(&streams)
                .chain(&history)
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            snapshot
        );
        assert!(!failed.get());
        assert_eq!(ctx.allocated_bytes(), charged);
        println!(
            "PLE_KEY_RETAINED zero={zero} trace_words=166404 returned_words=102400 exact=true"
        );
    }
    let embedding = vec![0.125; 2560];
    let streams = vec![0.125; 10240];
    let history = vec![0.125; 92160];
    for short in 0..3 {
        assert!(matches!(
            compose(
                &ctx,
                &matrices.key,
                &matrices.value,
                matrices.aux(),
                if short == 0 {
                    &embedding[..2559]
                } else {
                    &embedding
                },
                if short == 1 {
                    &streams[..10239]
                } else {
                    &streams
                },
                if short == 2 {
                    &history[..92159]
                } else {
                    &history
                },
                Rc::new(Cell::new(false))
            ),
            Err(Error::InvalidDimension)
        ));
        assert_eq!(ctx.allocated_bytes(), charged);
    }
    for raw in [0x7fc00001, 0x7f800000, 0xff800000] {
        let mut malformed = history.clone();
        malformed[92159] = f32::from_bits(raw);
        assert!(matches!(
            compose(
                &ctx,
                &matrices.key,
                &matrices.value,
                matrices.aux(),
                &embedding,
                &streams,
                &malformed,
                Rc::new(Cell::new(false))
            ),
            Err(Error::NonFinite)
        ));
        assert_eq!(ctx.allocated_bytes(), charged);
    }
    let short_value = ctx.allocate(13_107_198).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &short_value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::InvalidDimension)
    ));
    short_value.release().unwrap();
    let wrong = ctx.allocate(4).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &wrong,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::InvalidDimension)
    ));
    assert!(matches!(
        compose(
            &ctx,
            &wrong,
            &matrices.value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::InvalidDimension)
    ));
    let aux = matrices.aux();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &matrices.value,
            [&wrong, aux[1], aux[2], aux[3]],
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::InvalidDimension)
    ));
    wrong.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), charged);
    let foreign = device.create_context(256 * 1024 * 1024).unwrap();
    let foreign_norm = ple_upload_f32(&foreign, &[1.; 10240]).unwrap();
    let aux = matrices.aux();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &matrices.value,
            [&foreign_norm, aux[1], aux[2], aux[3]],
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::IdentityMismatch)
    ));
    assert_eq!(ctx.allocated_bytes(), charged);
    foreign_norm.release().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    // Last row of the actual whole Value matrix: raw kernel may return NaN,
    // but its complete finite readback must prevent all downstream publication.
    let mut value_raw = value_bytes();
    let tail = value_raw.len() - 2;
    let saved_value: [u8; 2] = value_raw[tail..].try_into().unwrap();
    value_raw[tail..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    matrices.value.copy_from(&value_raw).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &matrices.value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::NonFinite)
    ));
    assert_eq!(ctx.allocated_bytes(), charged);
    value_raw[tail..].copy_from_slice(&saved_value);
    matrices.value.copy_from(&value_raw).unwrap();
    // Late real Conv weights produce NaN after Key/Value/norm/gate have passed.
    let mut conv_bytes = bf16(4, 10240, 4);
    let last = conv_bytes.len() - 2;
    let saved: [u8; 2] = conv_bytes[last..].try_into().unwrap();
    conv_bytes[last..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    matrices.aux[3].copy_from(&conv_bytes).unwrap();
    assert!(matches!(
        compose(
            &ctx,
            &matrices.key,
            &matrices.value,
            matrices.aux(),
            &embedding,
            &streams,
            &history,
            Rc::new(Cell::new(false))
        ),
        Err(Error::NonFinite)
    ));
    assert_eq!(ctx.allocated_bytes(), charged);
    conv_bytes[last..].copy_from_slice(&saved);
    matrices.aux[3].copy_from(&conv_bytes).unwrap();
    let mut first = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
    let finite = owned_key(&mut first, &matrices);
    assert_eq!(
        first.validate(&finite, Role::KeyNorm),
        Err(Error::IdentityMismatch)
    );
    let second = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
    assert_eq!(
        second.validate(&finite, Role::Key),
        Err(Error::IdentityMismatch)
    );
    second.finish(Ok(())).unwrap();
    let bad = first.allocate(4).unwrap();
    assert!(matches!(
        first.certify(bad, Role::Key),
        Err(Error::InvalidDimension)
    ));
    assert!(matches!(
        first.certify(usize::MAX, Role::Value),
        Err(Error::IdentityMismatch)
    ));
    first.release(finite.index).unwrap();
    assert_eq!(
        first.validate(&finite, Role::Key),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(
        first.finish::<()>(Err(Error::NonFinite)),
        Err(Error::NonFinite)
    );
    assert_eq!(ctx.allocated_bytes(), charged);
    {
        let mut t = Transport::new(&ctx, Rc::new(Cell::new(false))).unwrap();
        t.upload(&embedding).unwrap();
    }
    assert_eq!(ctx.allocated_bytes(), charged);
    let sticky = Rc::new(Cell::new(true));
    assert!(matches!(
        Transport::new(&ctx, sticky.clone()),
        Err(Error::CudaExecution)
    ));
    assert!(sticky.get());
    let tiny = device
        .create_context(super::super::PLE_DEVICE_PEAK - 1)
        .unwrap();
    assert!(matches!(
        Transport::new(&tiny, Rc::new(Cell::new(false))),
        Err(Error::InputAllocation)
    ));
    assert_eq!(tiny.allocated_bytes(), 0);
    tiny.close().unwrap();
    matrices.unchanged();
    matrices.close();
    assert_eq!(ctx.allocated_bytes(), 0);
    ctx.close().unwrap();
    println!(
        "PLE_KEY_RETAINED total_exact_words=537608 guards=20 aborts=2 cleanup=0 sticky_policy_only=true"
    );
}
