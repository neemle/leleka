//! Shared-tail GPU test fixtures: deterministic activations, routed packet, scalar weights and packed payloads
//! with finite scales, plus device read-back and the old-path projection call used as the oracle.

use super::{
    Context, DenseFormat, DeviceBuffer, ProjectionKind, ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape, Result,
    SharedDownKind, SharedExpertWeights, SharedGuKind,
};

pub(super) fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
pub(super) fn f32_bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}
pub(super) fn finite(bytes: &[u8]) -> bool {
    bytes.as_chunks::<4>().1.is_empty() && bytes.as_chunks::<4>().0.iter().all(|b| f32::from_le_bytes(*b).is_finite())
}
pub(super) fn input(row: usize) -> Vec<u8> {
    f32_bytes((0..2560usize).map(|i| match row {
        0 => ((i % 31) as f32 - 15.0) / 32.0,
        1 => ((i % 19) as f32 - 9.0) / 16.0 + (i % 3) as f32 / 128.0,
        _ => match i % 7 {
            0 => -0.0,
            1 => 0.0,
            2 => 0.000_244_140_63,
            3 => -0.000_244_140_63,
            4 => 2.0,
            5 => -2.0,
            _ => 0.5,
        },
    }))
}
pub(super) fn packet() -> Vec<u8> {
    // Cancellation pairs and small addends exercise the original slot-ordered
    // DOUBLE sum; expected values come only from moe_combine_f64 below.
    f32_bytes((0..25_600usize).map(|i| {
        let column = i % 2560;
        match i / 2560 {
            0 => 8192.0 + (column % 7) as f32,
            1 => -8192.0 - (column % 7) as f32,
            2 => -0.0,
            _ => ((column % 17) as f32 - 8.0) / 128.0,
        }
    }))
}
pub(super) fn scalar_weights() -> Vec<u8> {
    (0..2560usize)
        .flat_map(|i| {
            match i % 5 {
                0 => 0x8000u16,
                1 => 0x0000u16,
                2 => 0x3a00u16,
                _ => 0xba00u16,
            }
            .to_le_bytes()
        })
        .collect()
}
pub(super) fn gu_payload(kind: SharedGuKind, role: usize) -> Vec<u8> {
    let block = match kind {
        SharedGuKind::Q4K => 144,
        SharedGuKind::Q5K => 176,
        SharedGuKind::Q6K => 210,
        SharedGuKind::Iq4Xs => 136,
    };
    let mut bytes = vec![0; kind.weight_bytes()];
    for (n, b) in bytes.chunks_mut(block).enumerate() {
        // All scale fields are finite FP16; code bytes are unconstrained.
        for (j, item) in b.iter_mut().enumerate() {
            *item = ((n * 13 + j * 29 + role * 47) % 256) as u8;
        }
        finite_scales(kind, b);
    }
    bytes
}
/// Make the scale fields of one block finite FP16.
fn finite_scales(kind: SharedGuKind, b: &mut [u8]) {
    let put = |b: &mut [u8], offset: usize, value: u16| {
        b[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    };
    match kind {
        SharedGuKind::Q4K | SharedGuKind::Q5K => {
            put(b, 0, 0x1000);
            put(b, 2, 0x0800);
            for item in &mut b[4..16] {
                *item &= 0x1f;
            }
        }
        SharedGuKind::Q6K => {
            for (j, item) in b[192..208].iter_mut().enumerate() {
                *item = if j % 2 == 0 { 3 } else { (-2i8) as u8 };
            }
            put(b, 208, 0x1000);
        }
        SharedGuKind::Iq4Xs => put(b, 0, 0x1000),
    }
}
pub(super) fn down_payload(kind: SharedDownKind) -> Vec<u8> {
    let block = match kind {
        SharedDownKind::Q8_0 => 34,
        SharedDownKind::Iq4Nl => 18,
    };
    let mut bytes = vec![0; kind.weight_bytes()];
    for (n, b) in bytes.chunks_mut(block).enumerate() {
        b[0..2].copy_from_slice(&0x1000u16.to_le_bytes());
        for (j, v) in b[2..].iter_mut().enumerate() {
            *v = match kind {
                SharedDownKind::Q8_0 => (((n + j * 7) % 15) as i8 - 7) as u8,
                SharedDownKind::Iq4Nl => ((n * 11 + j * 31) % 256) as u8,
            };
        }
    }
    bytes
}
pub(super) fn weights<'a, 'c>(
    inputs: &'a [DeviceBuffer<'c>; 6],
    gu: SharedGuKind,
    down: SharedDownKind,
) -> SharedExpertWeights<'a, 'c> {
    SharedExpertWeights {
        gate: &inputs[1],
        up: &inputs[2],
        down: &inputs[3],
        scalar: &inputs[4],
        gu_kind: [gu; 2],
        down_kind: down,
    }
}
pub(super) fn original_projection(
    context: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    gu: SharedGuKind,
) -> Result<()> {
    match gu {
        SharedGuKind::Q5K => {
            context.q5_k_q8_1(weights, activation, output, Q5KProjectionShape { rows: 640, columns: 2560 })
        }
        SharedGuKind::Q6K => {
            context.q6_k_q8_1(weights, activation, output, Q6KProjectionShape { rows: 640, columns: 2560 })
        }
        _ => context.project_q8_1(
            weights,
            activation,
            output,
            ProjectionSpec {
                kind: ProjectionKind::Dense(if gu == SharedGuKind::Q4K {
                    DenseFormat::Q4_K
                } else {
                    DenseFormat::IQ4_XS
                }),
                rows: 640,
                columns: 2560,
            },
        ),
    }
}
