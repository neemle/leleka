//! Upload helpers and numeric run of the NC4 grouped gate/up GPU proof: builds deterministic weights and inputs,
//! computes every scalar product first, then compares the four-column grouped products including the T5 tail.

use super::{
    Comparison, Context, DeviceBuffer, DownColumns, ProjectionKind, ProjectionSpec, Result, RoutedFormat,
    RoutedGateUpQ8,
};

pub(super) fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    buffer.copy_from(bytes)?;
    Ok(buffer)
}
pub(super) fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.bytes];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
pub(super) fn gu_weights(format: RoutedFormat, salt: usize) -> Vec<u8> {
    let width = match format {
        RoutedFormat::IQ3_S => 110,
        RoutedFormat::IQ4_XS => 136,
        _ => unreachable!(),
    };
    let mut raw = vec![0; 640 * 10 * width];
    for (row, bytes) in raw.chunks_exact_mut(10 * width).enumerate() {
        for (block, bytes) in bytes.chunks_exact_mut(width).enumerate() {
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + index * 37 + salt) & 255) as u8;
            }
            bytes[..2].copy_from_slice(&0x1400u16.to_le_bytes()); // 2^-10
        }
    }
    raw
}
pub(super) fn down_weights(format: RoutedFormat) -> Vec<u8> {
    let blocks = if format == RoutedFormat::IQ4_NL { 20 } else { 10 };
    let mut bytes = Vec::with_capacity(2560 * blocks * 18);
    for row in 0..2560 {
        for block in 0..blocks {
            bytes.extend_from_slice(&0x1400u16.to_le_bytes());
            for index in 0..16 {
                bytes.push(((row * 17 + block * 23 + index * 41) & 255) as u8);
            }
        }
    }
    bytes
}
pub(super) fn input(column: usize, zero: bool) -> Vec<u8> {
    (0usize..2560)
        .flat_map(|index| {
            let value = if zero {
                f32::from_bits(if (index + column).is_multiple_of(2) { 0x80000000 } else { 0 })
            } else {
                ((index * 13 + column * 7) % 43) as f32 / 16.0 - 1.25 + column as f32 / 256.0
            };
            value.to_le_bytes()
        })
        .collect()
}
/// The uploaded raw weights shared by every corpus of one gate/up format.
struct GuRig<'a> {
    format: RoutedFormat,
    gate_bytes: Vec<u8>,
    up_bytes: Vec<u8>,
    gate_weights: DeviceBuffer<'a>,
    up_weights: DeviceBuffer<'a>,
    down_raw: [Vec<u8>; 2],
    down_buffers: [DeviceBuffer<'a>; 2],
}

impl<'a> GuRig<'a> {
    fn new(context: &'a Context<'_>, format: RoutedFormat) -> Result<Self> {
        let gate_bytes = gu_weights(format, 11);
        let up_bytes = gu_weights(format, 79);
        let gate_weights = upload(context, &gate_bytes)?;
        let up_weights = upload(context, &up_bytes)?;
        let down_raw = [down_weights(RoutedFormat::IQ4_NL), down_weights(RoutedFormat::Q2_0)];
        let down_buffers = [upload(context, &down_raw[0])?, upload(context, &down_raw[1])?];
        Ok(Self { format, gate_bytes, up_bytes, gate_weights, up_weights, down_raw, down_buffers })
    }

    fn finish(self, checks: &mut Vec<Comparison>) -> Result<()> {
        checks.push(Comparison {
            name: "Gate weights unchanged".into(),
            expected: self.gate_bytes,
            actual: read(&self.gate_weights)?,
        });
        checks.push(Comparison {
            name: "Up weights unchanged".into(),
            expected: self.up_bytes,
            actual: read(&self.up_weights)?,
        });
        for (matrix, raw) in self.down_buffers.into_iter().zip(self.down_raw) {
            checks.push(Comparison { name: "Down weights unchanged".into(), expected: raw, actual: read(&matrix)? });
            matrix.release()?;
        }
        self.up_weights.release()?;
        self.gate_weights.release()?;
        Ok(())
    }
}

const DOWN_FORMATS: [RoutedFormat; 2] = [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0];

/// The scalar reference buffers of one corpus.
struct ScalarBuffers<'a> {
    gate: DeviceBuffer<'a>,
    up: DeviceBuffer<'a>,
    hidden: DeviceBuffer<'a>,
    down: DeviceBuffer<'a>,
}

impl<'a> ScalarBuffers<'a> {
    fn new(context: &'a Context<'_>) -> Result<Self> {
        let gate = context.allocate(2560)?;
        let up = context.allocate(2560)?;
        let hidden = context.allocate(2560)?;
        let down = context.allocate(10240)?;
        Ok(Self { gate, up, hidden, down })
    }

    fn release(self) -> Result<()> {
        self.down.release()?;
        self.hidden.release()?;
        self.up.release()?;
        self.gate.release()
    }

    fn column(
        &mut self,
        context: &Context<'_>,
        rig: &GuRig<'_>,
        owner: &RoutedGateUpQ8<'_>,
        expected: &mut [Vec<u8>; 5],
    ) -> Result<()> {
        let format = rig.format;
        context.project_routed_gate_up_prepared(&rig.gate_weights, owner, &mut self.gate, format)?;
        context.project_routed_gate_up_prepared(&rig.up_weights, owner, &mut self.up, format)?;
        expected[0].extend_from_slice(&read(&self.gate)?);
        expected[1].extend_from_slice(&read(&self.up)?);
        context.moe_swiglu_f32(&self.gate, &self.up, &mut self.hidden)?;
        expected[2].extend_from_slice(&read(&self.hidden)?);
        self.down_columns(context, rig, expected)
    }

    fn down_columns(&mut self, context: &Context<'_>, rig: &GuRig<'_>, expected: &mut [Vec<u8>; 5]) -> Result<()> {
        for (index, down_format) in DOWN_FORMATS.into_iter().enumerate() {
            context.project_q8_1(
                &rig.down_buffers[index],
                &self.hidden,
                &mut self.down,
                ProjectionSpec { kind: ProjectionKind::Routed(down_format), rows: 2560, columns: 640 },
            )?;
            expected[index + 3].extend_from_slice(&read(&self.down)?);
        }
        Ok(())
    }
}

/// ALL original scalar operations for this complete corpus FIRST.
fn scalar_products(context: &Context<'_>, rig: &GuRig<'_>, prepared: &[RoutedGateUpQ8<'_>]) -> Result<[Vec<u8>; 5]> {
    let mut scalar = ScalarBuffers::new(context)?;
    let mut expected: [Vec<u8>; 5] = std::array::from_fn(|_| Vec::new());
    for owner in prepared {
        scalar.column(context, rig, owner, &mut expected)?;
    }
    scalar.release()?;
    Ok(expected)
}

/// The grouped output buffers of one corpus.
struct Grouped<'a> {
    total: usize,
    zero: bool,
    gate: DeviceBuffer<'a>,
    up: DeviceBuffer<'a>,
    hidden: DeviceBuffer<'a>,
    down: DeviceBuffer<'a>,
}

/// What the repeat run compares against: the prepared inputs and their sources, the first gate product and the
/// transient charge.
struct RepeatBaseline<'a> {
    refs: &'a [&'a RoutedGateUpQ8<'a>],
    inputs: &'a [DeviceBuffer<'a>],
    first: &'a [u8],
    charge: usize,
}

impl<'a> Grouped<'a> {
    fn new(context: &'a Context<'_>, total: usize, zero: bool) -> Result<Self> {
        let gate = upload(context, &vec![0xa5; total * 2560])?;
        let up = upload(context, &vec![0xa5; total * 2560])?;
        let hidden = upload(context, &vec![0xa5; total * 2560])?;
        let down = upload(context, &vec![0xa5; total * 10240])?;
        Ok(Self { total, zero, gate, up, hidden, down })
    }

    fn products(
        &mut self,
        context: &Context<'_>,
        rig: &GuRig<'_>,
        refs: &[&RoutedGateUpQ8<'_>],
    ) -> Result<[Vec<u8>; 5]> {
        let mut actual: [Vec<u8>; 5] = std::array::from_fn(|_| Vec::new());
        context.project_routed_gate_up_columns(&rig.gate_weights, refs, &mut self.gate, rig.format)?;
        context.project_routed_gate_up_columns(&rig.up_weights, refs, &mut self.up, rig.format)?;
        actual[0] = read(&self.gate)?;
        actual[1] = read(&self.up)?;
        context.moe_swiglu_columns(&self.gate, &self.up, &mut self.hidden, self.total)?;
        actual[2] = read(&self.hidden)?;
        for (index, down_format) in DOWN_FORMATS.into_iter().enumerate() {
            let weights = &rig.down_buffers[index];
            context.project_routed_down_columns(
                weights,
                &self.hidden,
                &mut self.down,
                DownColumns { total: self.total, format: down_format },
            )?;
            actual[index + 3] = read(&self.down)?;
        }
        Ok(actual)
    }

    /// Repeat with fully overwritten sentinel outputs and same owners, then release.
    fn verify_and_release(
        mut self,
        context: &Context<'_>,
        rig: &GuRig<'_>,
        repeat: RepeatBaseline<'_>,
        checks: &mut Vec<Comparison>,
    ) -> Result<()> {
        let RepeatBaseline { refs, inputs, first, charge } = repeat;
        self.gate.copy_from(&vec![0x5a; self.total * 2560])?;
        context.project_routed_gate_up_columns(&rig.gate_weights, refs, &mut self.gate, rig.format)?;
        checks.push(Comparison {
            name: format!("repeat {:?} T{} zero={}", rig.format, self.total, self.zero),
            expected: first.to_vec(),
            actual: read(&self.gate)?,
        });
        checks.push(Comparison {
            name: "transient charge".into(),
            expected: charge.to_le_bytes().to_vec(),
            actual: context.allocated_bytes().to_le_bytes().to_vec(),
        });
        input_unchanged(inputs, self.zero, checks)?;
        self.down.release()?;
        self.hidden.release()?;
        self.up.release()?;
        self.gate.release()
    }
}

/// Device input/weight owners are immutable across all launches.
fn input_unchanged(inputs: &[DeviceBuffer<'_>], zero: bool, checks: &mut Vec<Comparison>) -> Result<()> {
    for (column, source) in inputs.iter().enumerate() {
        checks.push(Comparison {
            name: "input unchanged".into(),
            expected: input(column, zero),
            actual: read(source)?,
        });
    }
    Ok(())
}

fn close_owners(prepared: Vec<RoutedGateUpQ8<'_>>) -> Result<()> {
    for owner in prepared {
        owner.close()?;
    }
    Ok(())
}

fn release_inputs(inputs: Vec<DeviceBuffer<'_>>) -> Result<()> {
    for source in inputs {
        source.release()?;
    }
    Ok(())
}

fn corpus_case(
    context: &Context<'_>,
    rig: &GuRig<'_>,
    (total, zero): (usize, bool),
    checks: &mut Vec<Comparison>,
) -> Result<()> {
    let inputs: Vec<_> = (0..total).map(|column| upload(context, &input(column, zero))).collect::<Result<_>>()?;
    let prepared: Vec<_> =
        inputs.iter().map(|input| context.prepare_routed_gate_up_q8(input)).collect::<Result<_>>()?;
    let refs: Vec<_> = prepared.iter().collect();
    let expected = scalar_products(context, rig, &prepared)?;
    let mut grouped = Grouped::new(context, total, zero)?;
    let charge = context.allocated_bytes();
    let actual = grouped.products(context, rig, &refs)?;
    grouped.verify_and_release(
        context,
        rig,
        RepeatBaseline { refs: &refs, inputs: &inputs, first: &actual[0], charge },
        checks,
    )?;
    drop(refs);
    close_owners(prepared)?;
    release_inputs(inputs)?;
    for (index, (expected, actual)) in expected.into_iter().zip(actual).enumerate() {
        let name = format!("product{index} {:?} T{total} zero={zero}", rig.format);
        checks.push(Comparison { name, expected, actual });
    }
    Ok(())
}

pub(super) fn numeric(context: &Context<'_>, checks: &mut Vec<Comparison>) -> Result<()> {
    for format in [RoutedFormat::IQ3_S, RoutedFormat::IQ4_XS] {
        let rig = GuRig::new(context, format)?;
        for total in [1usize, 2, 3, 4, 5, 63, 64] {
            for zero in [false, true] {
                corpus_case(context, &rig, (total, zero), checks)?;
            }
        }
        rig.finish(checks)?;
    }
    Ok(())
}
