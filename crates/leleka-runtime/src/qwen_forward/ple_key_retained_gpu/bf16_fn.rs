//! Moved out of the parent module by STRA-338: fn bf16, fn source, fn exact, impl Matrices, fn value_bytes, fn run ....

#[allow(unused_imports)]
use super::*;


pub(super) fn bf16(rows: usize, columns: usize, seed: usize) -> Vec<u8> {
    (0..rows)
        .flat_map(|r| {
            (0..columns).flat_map(move |c| {
                let x = ((r + 3 * c + seed) % 17) as f32 / 4096. - 8. / 4096.;
                ((x.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}
pub(super) fn source(n: usize, modulus: usize, center: f32, divisor: f32, zero: bool) -> Vec<f32> {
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
pub(super) fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word {i}");
    }
}
impl<'ctx> Matrices<'ctx> {
    pub(super) fn new(ctx: &'ctx Context<'_>) -> Self {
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
    pub(super) fn aux(&self) -> [&DeviceBuffer<'ctx>; 4] {
        [&self.aux[0], &self.aux[1], &self.aux[2], &self.aux[3]]
    }
    pub(super) fn unchanged(&self) {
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
    pub(super) fn close(self) {
        for b in self.aux {
            b.release().unwrap();
        }
        self.value.release().unwrap();
        self.key.release().unwrap();
    }
}
pub(super) fn value_bytes() -> Vec<u8> {
    (0..40).flat_map(|tile| bf16(64, 2560, tile + 3)).collect()
}
pub(super) fn run(ctx: &Context<'_>, count: usize, kernel: impl FnOnce(&mut DeviceBuffer<'_>)) -> Box<[f32]> {
    let mut out = ctx.allocate(count * 4).unwrap();
    kernel(&mut out);
    let values = ple_download(&out, count).unwrap();
    out.release().unwrap();
    values
}
pub(super) fn original(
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
pub(super) fn owned_key(transport: &mut Transport<'_>, matrices: &Matrices<'_>) -> Finite {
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
