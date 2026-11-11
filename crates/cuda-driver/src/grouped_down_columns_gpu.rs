//! New geometry only: qualified scalar operations FIRST, then grouped transport.
use super::*;

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn weights(format: RoutedFormat) -> Vec<u8> {
    // Independent original packed layouts: IQ4_NL32/18B, Q2_0 64/18B.
    let blocks = match format {
        RoutedFormat::IQ4_NL => 20,
        RoutedFormat::Q2_0 => 10,
        _ => unreachable!(),
    };
    let mut result = Vec::with_capacity(2560 * blocks * 18);
    for row in 0..2560 {
        for block in 0..blocks {
            result.extend_from_slice(&0x1c00_u16.to_le_bytes()); // d=2^-8.
            for index in 0..16 {
                result.push(((row * 17 + block * 29 + index * 31) & 255) as u8);
            }
        }
    }
    assert_eq!(result.len(), if blocks == 20 { 921600 } else { 460800 });
    result
}

fn corpus(total: usize, zero: bool) -> (Vec<u8>, Vec<u8>) {
    let mut gate = Vec::with_capacity(total * 640);
    let mut up = Vec::with_capacity(total * 640);
    for column in 0..total {
        for row in 0..640 {
            let (g, u) = if zero {
                (
                    f32::from_bits(if (column + row).is_multiple_of(2) { 0 } else { 0x80000000 }),
                    f32::from_bits(if (column + 2 * row).is_multiple_of(2) { 0x80000000 } else { 0 }),
                )
            } else if row == 0 {
                (-100.0, 1.0) // Valid finite sigmoid saturation, not malformed input.
            } else {
                (((row * 7 + column * 11) % 31) as f32 / 8.0 - 2.0, ((row * 13 + column * 3) % 29) as f32 / 16.0 - 0.75)
            };
            gate.push(g);
            up.push(u);
        }
    }
    (bytes(&gate), bytes(&up))
}

fn scalar_hidden_reference(context: &Context<'_>, gate_bytes: &[u8], up_bytes: &[u8]) -> Vec<u8> {
    let mut scalar_gate = context.allocate(2560).unwrap();
    let mut scalar_up = context.allocate(2560).unwrap();
    let mut scalar_hidden = context.allocate(2560).unwrap();
    let mut expected_hidden = Vec::with_capacity(gate_bytes.len());
    // No grouped launch precedes any scalar reference for this corpus.
    for (g, u) in gate_bytes.chunks(2560).zip(up_bytes.chunks(2560)) {
        scalar_gate.copy_from(g).unwrap();
        scalar_up.copy_from(u).unwrap();
        context.moe_swiglu_f32(&scalar_gate, &scalar_up, &mut scalar_hidden).unwrap();
        let mut observed = vec![0; 2560];
        scalar_hidden.copy_to(&mut observed).unwrap();
        expected_hidden.extend_from_slice(&observed);
    }
    scalar_gate.release().unwrap();
    scalar_up.release().unwrap();
    scalar_hidden.release().unwrap();
    expected_hidden
}

fn scalar_down_reference(context: &Context<'_>, hidden: &[u8], format: RoutedFormat, literal: &[u8]) -> Vec<u8> {
    let mut scalar_hidden = context.allocate(2560).unwrap();
    let mut scalar_output = context.allocate(10240).unwrap();
    let spec = ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 2560, columns: 640 };
    let shape = projection_shape(spec).unwrap();
    assert_eq!(shape.weight_bytes, literal.len());
    assert_eq!(shape.scratch_bytes, 720);
    let mut matrix = context.allocate(literal.len()).unwrap();
    matrix.copy_from(literal).unwrap();
    let mut expected = Vec::with_capacity(hidden.len() / 2560 * 10240);
    for h in hidden.chunks(2560) {
        scalar_hidden.copy_from(h).unwrap();
        context.project_q8_1(&matrix, &scalar_hidden, &mut scalar_output, spec).unwrap();
        let mut observed = vec![0; 10240];
        scalar_output.copy_to(&mut observed).unwrap();
        expected.extend_from_slice(&observed);
    }
    matrix.release().unwrap();
    scalar_output.release().unwrap();
    scalar_hidden.release().unwrap();
    expected
}

fn grouped_hidden<'c>(
    context: &'c Context<'_>,
    gate_bytes: &[u8],
    up_bytes: &[u8],
    total: usize,
) -> (DeviceBuffer<'c>, Vec<u8>) {
    let mut gate = context.allocate(gate_bytes.len()).unwrap();
    let mut up = context.allocate(up_bytes.len()).unwrap();
    let mut hidden = context.allocate(gate_bytes.len()).unwrap();
    gate.copy_from(gate_bytes).unwrap();
    up.copy_from(up_bytes).unwrap();
    context.moe_swiglu_columns(&gate, &up, &mut hidden, total).unwrap();
    let mut observed_hidden = vec![0; gate_bytes.len()];
    hidden.copy_to(&mut observed_hidden).unwrap();
    let mut gate_after = vec![0; gate_bytes.len()];
    let mut up_after = vec![0; up_bytes.len()];
    gate.copy_to(&mut gate_after).unwrap();
    up.copy_to(&mut up_after).unwrap();
    assert_eq!(gate_bytes, gate_after);
    assert_eq!(up_bytes, up_after);
    gate.release().unwrap();
    up.release().unwrap();
    (hidden, observed_hidden)
}

fn grouped_down(
    context: &Context<'_>,
    literal: &[u8],
    hidden: &DeviceBuffer<'_>,
    total: usize,
    format: RoutedFormat,
) -> Vec<u8> {
    let mut matrix = context.allocate(literal.len()).unwrap();
    let mut output = context.allocate(total * 10240).unwrap();
    let mut column = context.allocate(10240).unwrap();
    matrix.copy_from(literal).unwrap();
    let charge = context.allocated_bytes();
    context.project_routed_down_columns(&matrix, hidden, &mut output, DownColumns { total, format }).unwrap();
    assert_eq!(context.allocated_bytes(), charge);
    let mut observed = vec![0; total * 10240];
    output.copy_to(&mut observed).unwrap();
    for index in [0, total / 2, total - 1] {
        context.copy_routed_down_column(&output, total, index, &mut column).unwrap();
        let mut copied = vec![0; 10240];
        column.copy_to(&mut copied).unwrap();
        assert_eq!(copied, observed[index * 10240..(index + 1) * 10240]);
    }
    let mut matrix_after = vec![0; literal.len()];
    matrix.copy_to(&mut matrix_after).unwrap();
    assert_eq!(literal, matrix_after);
    column.release().unwrap();
    output.release().unwrap();
    matrix.release().unwrap();
    observed
}

type HiddenPair = (usize, bool, Vec<u8>, Vec<u8>);
type DownPair = (usize, bool, RoutedFormat, Vec<u8>, Vec<u8>);

fn compare_corpus(context: &Context<'_>, total: usize, zero: bool) -> (HiddenPair, Vec<DownPair>) {
    let (gate_bytes, up_bytes) = corpus(total, zero);
    let expected_hidden = scalar_hidden_reference(context, &gate_bytes, &up_bytes);
    let mut references = Vec::new();
    for format in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0] {
        let literal = weights(format);
        let expected = scalar_down_reference(context, &expected_hidden, format, &literal);
        references.push((format, literal, expected));
    }
    let (hidden, observed_hidden) = grouped_hidden(context, &gate_bytes, &up_bytes, total);
    let mut down = Vec::new();
    for (format, literal, expected) in references {
        let observed = grouped_down(context, &literal, &hidden, total, format);
        down.push((total, zero, format, expected, observed));
    }
    let mut hidden_after = vec![0; gate_bytes.len()];
    hidden.copy_to(&mut hidden_after).unwrap();
    assert_eq!(observed_hidden, hidden_after);
    hidden.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    ((total, zero, expected_hidden, observed_hidden), down)
}

/// Real source/status cleanup, not injected device faults or forged owners.
struct Refusals<'c> {
    literal: Vec<u8>,
    valid: Vec<u8>,
    sentinel: Vec<u8>,
    matrix: DeviceBuffer<'c>,
    input: DeviceBuffer<'c>,
    output: DeviceBuffer<'c>,
    column: DeviceBuffer<'c>,
    hidden: DeviceBuffer<'c>,
    up: DeviceBuffer<'c>,
}

impl<'c> Refusals<'c> {
    fn new(context: &'c Context<'_>) -> Self {
        let literal = weights(RoutedFormat::IQ4_NL);
        let mut matrix = context.allocate(literal.len()).unwrap();
        let mut input = context.allocate(2560).unwrap();
        let mut output = context.allocate(10240).unwrap();
        let column = context.allocate(10240).unwrap();
        let hidden = context.allocate(2560).unwrap();
        let mut up = context.allocate(2560).unwrap();
        matrix.copy_from(&literal).unwrap();
        let valid = vec![0; 2560];
        input.copy_from(&valid).unwrap();
        up.copy_from(&valid).unwrap();
        let sentinel = vec![0xa5; 10240];
        output.copy_from(&sentinel).unwrap();
        Self { literal, valid, sentinel, matrix, input, output, column, hidden, up }
    }

    fn down(&mut self, context: &Context<'_>, total: usize, format: RoutedFormat) -> Result<()> {
        context.project_routed_down_columns(&self.matrix, &self.input, &mut self.output, DownColumns { total, format })
    }

    fn refuse_shapes(&mut self, device: &Device<'_>, context: &Context<'_>) {
        for total in [0, 65] {
            let swiglu = context.moe_swiglu_columns(&self.input, &self.up, &mut self.hidden, total);
            assert_eq!(swiglu, Err(Error::InvalidProjectionShape));
            assert_eq!(self.down(context, total, RoutedFormat::IQ4_NL), Err(Error::InvalidProjectionShape));
        }
        assert_eq!(self.down(context, 1, RoutedFormat::IQ3_S), Err(Error::UnsupportedProjection));
        assert_eq!(
            context.copy_routed_down_column(&self.output, 1, 1, &mut self.column),
            Err(Error::InvalidProjectionShape)
        );
        let short = context.allocate(2556).unwrap();
        assert_eq!(
            context.project_routed_down_columns(
                &self.matrix,
                &short,
                &mut self.output,
                DownColumns { total: 1, format: RoutedFormat::IQ4_NL }
            ),
            Err(Error::InvalidProjectionShape)
        );
        short.release().unwrap();
        self.refuse_foreign(device, context);
    }

    fn refuse_foreign(&mut self, device: &Device<'_>, context: &Context<'_>) {
        let foreign = device.create_context(4096).unwrap();
        let foreign_input = foreign.allocate(2560).unwrap();
        assert_eq!(
            context.project_routed_down_columns(
                &self.matrix,
                &foreign_input,
                &mut self.output,
                DownColumns { total: 1, format: RoutedFormat::IQ4_NL }
            ),
            Err(Error::ContextMismatch)
        );
        foreign_input.release().unwrap();
        assert_eq!(foreign.allocated_bytes(), 0);
        foreign.close().unwrap();
    }

    fn refuse_malformed_activation(&mut self, context: &Context<'_>) {
        let charge = context.allocated_bytes();
        for bad in [0x7fc00001_u32, 0x7f800000, 0xff800000] {
            let mut malformed = self.valid.clone();
            malformed[2556..].copy_from_slice(&bad.to_le_bytes());
            self.input.copy_from(&malformed).unwrap();
            assert_eq!(self.down(context, 1, RoutedFormat::IQ4_NL), Err(Error::InvalidQ8Activation));
            assert_eq!(context.allocated_bytes(), charge);
            let mut after = vec![0; 2560];
            self.input.copy_to(&mut after).unwrap();
            assert_eq!(after, malformed);
        }
        let mut after = vec![0; 10240];
        self.output.copy_to(&mut after).unwrap();
        assert_eq!(after, self.sentinel);
    }

    fn nonfinite_hidden_and_down(&mut self, context: &Context<'_>) {
        self.input.copy_from(&self.valid).unwrap();
        self.down(context, 1, RoutedFormat::IQ4_NL).unwrap();
        let mut malformed_gate = self.valid.clone();
        malformed_gate[2556..].copy_from_slice(&0x7fc00001_u32.to_le_bytes());
        self.input.copy_from(&malformed_gate).unwrap();
        context.moe_swiglu_columns(&self.input, &self.up, &mut self.hidden, 1).unwrap();
        let mut malformed_hidden = vec![0; 2560];
        self.hidden.copy_to(&mut malformed_hidden).unwrap();
        assert!(!f32::from_le_bytes(malformed_hidden[2556..].try_into().unwrap()).is_finite());
        // Driver math may return Ok+NaN; the finite consumer must refuse that result.
        let mut malformed_weights = self.literal.clone();
        malformed_weights[2559 * 360..2559 * 360 + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        self.matrix.copy_from(&malformed_weights).unwrap();
        self.input.copy_from(&self.valid).unwrap();
        self.down(context, 1, RoutedFormat::IQ4_NL).unwrap();
        let mut malformed_down = vec![0; 10240];
        self.output.copy_to(&mut malformed_down).unwrap();
        assert!(!f32::from_le_bytes(malformed_down[10236..].try_into().unwrap()).is_finite());
    }

    fn release(self) {
        self.up.release().unwrap();
        self.hidden.release().unwrap();
        self.column.release().unwrap();
        self.output.release().unwrap();
        self.input.release().unwrap();
        self.matrix.release().unwrap();
    }
}

/// Scratch/status budget failure occurs before quantizer or output mutation.
fn budget_failure(device: &Device<'_>, rig: &Refusals<'_>) {
    let budget = rig.literal.len() + 2560 + 10240 + 723;
    let small = device.create_context(budget).unwrap();
    let mut w = small.allocate(rig.literal.len()).unwrap();
    let mut h = small.allocate(2560).unwrap();
    let mut o = small.allocate(10240).unwrap();
    w.copy_from(&rig.literal).unwrap();
    h.copy_from(&rig.valid).unwrap();
    o.copy_from(&rig.sentinel).unwrap();
    let charge = small.allocated_bytes();
    assert_eq!(
        small.project_routed_down_columns(&w, &h, &mut o, DownColumns { total: 1, format: RoutedFormat::IQ4_NL }),
        Err(Error::BudgetExceeded)
    );
    assert_eq!(small.allocated_bytes(), charge);
    let mut after = vec![0; 10240];
    o.copy_to(&mut after).unwrap();
    assert_eq!(after, rig.sentinel);
    o.release().unwrap();
    h.release().unwrap();
    w.release().unwrap();
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
}

fn count_exact_words(pairs: Vec<(String, Vec<u8>, Vec<u8>)>) -> usize {
    let mut words = 0;
    for (label, wanted, got) in pairs {
        for (index, (a, b)) in wanted.as_chunks::<4>().0.iter().zip(got.as_chunks::<4>().0).enumerate() {
            assert_eq!(a, b, "{label} word={index}");
            assert!(f32::from_le_bytes(*b).is_finite());
            words += 1;
        }
    }
    words
}

fn compare_all(context: &Context<'_>) -> (Vec<HiddenPair>, Vec<DownPair>) {
    let mut hidden_pairs = Vec::new();
    let mut down_pairs = Vec::new();
    for total in [4_usize, 16, 64] {
        for zero in [false, true] {
            let (hidden, down) = compare_corpus(context, total, zero);
            hidden_pairs.push(hidden);
            down_pairs.extend(down);
        }
    }
    (hidden_pairs, down_pairs)
}

fn run_refusals(device: &Device<'_>, context: &Context<'_>) {
    let mut rig = Refusals::new(context);
    rig.refuse_shapes(device, context);
    rig.refuse_malformed_activation(context);
    rig.nonfinite_hidden_and_down(context);
    budget_failure(device, &rig);
    rig.release();
}

#[test]
#[ignore = "root schedules one new grouped SwiGLU/Down20/42 geometry comparison, no model"]
fn scalar_first_grouped_swiglu_down_columns_exact_and_closed_guards() {
    assert!(std::env::var("LELEKA_STRA169_RUN_GROUPED_DOWN").is_ok_and(|value| value == "yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(16 * 1024 * 1024).unwrap();
    let (hidden_pairs, down_pairs) = compare_all(&context);
    run_refusals(&device, &context);
    context.synchronize().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
    let hidden_words = count_exact_words(
        hidden_pairs.into_iter().map(|(t, z, w, g)| (format!("hidden T={t} zero={z}"), w, g)).collect(),
    );
    let down_words = count_exact_words(
        down_pairs.into_iter().map(|(t, z, f, w, g)| (format!("Down {f:?} T={t} zero={z}"), w, g)).collect(),
    );
    assert_eq!(hidden_words, 107520);
    assert_eq!(down_words, 860160);
    println!("STRA169_GROUPED_DOWN_PROOF hidden_words={hidden_words} down_words={down_words} exact=true allocated=0");
}
