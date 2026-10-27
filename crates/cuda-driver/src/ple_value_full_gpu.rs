//! New whole Value geometry versus the independently frozen original40 tiles.
use super::*;
const EMBEDDING: usize = 10_240;
const WEIGHTS: usize = 13_107_200;
const OUTPUT: usize = 10_240;
fn upload<'ctx>(ctx: &'ctx Context<'ctx>, bytes: &[u8]) -> DeviceBuffer<'ctx> {
    let mut buffer = ctx.allocate(bytes.len()).unwrap();
    buffer.copy_from(bytes).unwrap();
    buffer
}
fn read(buffer: &DeviceBuffer<'_>) -> Vec<u8> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes).unwrap();
    bytes
}
fn tile_bytes(tile: usize) -> Vec<u8> {
    (0..64)
        .flat_map(|row| {
            (0..2560).flat_map(move |column| {
                let x = ((row + 3 * column + tile + 3) % 17) as f32 / 4096. - 8. / 4096.;
                ((x.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}
fn embedding(zero: bool) -> Vec<u8> {
    (0usize..2560)
        .flat_map(|i| {
            let x = if zero {
                if i.is_multiple_of(2) { -0.0f32 } else { 0. }
            } else {
                ((i % 17) as f32 - 8.) / 64.
            };
            x.to_le_bytes()
        })
        .collect()
}
fn exact(actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0)
        .enumerate()
    {
        assert!(f32::from_le_bytes(*a).is_finite() && f32::from_le_bytes(*b).is_finite());
        assert_eq!(a, b, "word {i}");
    }
}
fn original(ctx: &Context<'_>, input: &DeviceBuffer<'_>) -> Vec<u8> {
    let mut values = Vec::with_capacity(OUTPUT);
    let mut out = ctx.allocate(256).unwrap();
    for tile in 0..40 {
        let matrix = upload(ctx, &tile_bytes(tile));
        ctx.ple_value_bf16_f32(input, &matrix, &mut out).unwrap();
        let bytes = read(&out);
        assert!(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|word| f32::from_le_bytes(*word).is_finite())
        );
        values.extend_from_slice(&bytes);
        matrix.release().unwrap();
    }
    out.release().unwrap();
    values
}

#[test]
#[ignore = "root schedules first exact wholeValue candidate gate before serving admission"]
fn whole_value_matches_original_40_tiles_and_refuses_closed_shapes() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(64 * 1024 * 1024).unwrap();
    let mut packed: Vec<u8> = (0..40).flat_map(tile_bytes).collect();
    assert_eq!(packed.len(), WEIGHTS);
    let mut weights = upload(&ctx, &packed);
    let mut input = upload(&ctx, &embedding(false));
    let sentinel = 0xdeadbeefu32.to_le_bytes().repeat(2560);
    let mut out = upload(&ctx, &sentinel);
    let charged = ctx.allocated_bytes();
    assert_eq!(charged, WEIGHTS + EMBEDDING + OUTPUT);
    let mut ordinary = Vec::new();
    for zero in [false, true] {
        let bytes = embedding(zero);
        input.copy_from(&bytes).unwrap();
        let expected = original(&ctx, &input); // Qualified old40 kernels FIRST.
        assert_eq!(ctx.allocated_bytes(), charged);
        out.copy_from(&sentinel).unwrap();
        ctx.ple_value_full_bf16_f32(&input, &weights, &mut out)
            .unwrap();
        exact(&read(&out), &expected);
        assert_eq!(read(&input), bytes);
        assert_eq!(read(&weights), packed);
        assert_eq!(ctx.allocated_bytes(), charged);
        if !zero {
            ordinary = expected;
        }
        println!("PLE_VALUE_FULL zero={zero} exact_words=2560 original_tiles=40 candidate_grid=40");
    }
    // Native numeric failure is a NaN output, not a fictitious launch refusal.
    input.copy_from(&embedding(false)).unwrap();
    let last = packed.len() - 2;
    let saved: [u8; 2] = packed[last..].try_into().unwrap();
    packed[last..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    weights.copy_from(&packed).unwrap();
    ctx.ple_value_full_bf16_f32(&input, &weights, &mut out)
        .unwrap();
    let malformed = read(&out);
    exact(&malformed[..OUTPUT - 4], &ordinary[..OUTPUT - 4]);
    assert!(f32::from_le_bytes(malformed[OUTPUT - 4..].try_into().unwrap()).is_nan());
    assert!(
        malformed
            .as_chunks::<4>()
            .0
            .iter()
            .any(|word| !f32::from_le_bytes(*word).is_finite())
    );
    assert_eq!(ctx.allocated_bytes(), charged);
    packed[last..].copy_from_slice(&saved);
    weights.copy_from(&packed).unwrap();
    for case in 0..3 {
        let bytes = [EMBEDDING - 4, WEIGHTS - 2, OUTPUT - 4][case];
        let mut short = upload(&ctx, &vec![0x27; bytes]);
        out.copy_from(&sentinel).unwrap();
        let charge = ctx.allocated_bytes();
        let before = read(&short);
        let result = match case {
            0 => ctx.ple_value_full_bf16_f32(&short, &weights, &mut out),
            1 => ctx.ple_value_full_bf16_f32(&input, &short, &mut out),
            2 => ctx.ple_value_full_bf16_f32(&input, &weights, &mut short),
            _ => unreachable!(),
        };
        assert_eq!(result, Err(Error::InvalidQwenShape));
        assert_eq!(read(&out), sentinel);
        assert_eq!(read(&short), before);
        assert_eq!(ctx.allocated_bytes(), charge);
        short.release().unwrap();
    }
    let foreign = device.create_context(64 * 1024 * 1024).unwrap();
    let mut foreign_out = upload(&foreign, &sentinel);
    let foreign_input = upload(&foreign, &embedding(false));
    out.copy_from(&sentinel).unwrap();
    assert_eq!(
        ctx.ple_value_full_bf16_f32(&foreign_input, &weights, &mut out),
        Err(Error::ContextMismatch)
    );
    assert_eq!(
        ctx.ple_value_full_bf16_f32(&input, &weights, &mut foreign_out),
        Err(Error::ContextMismatch)
    );
    assert_eq!(read(&out), sentinel);
    assert_eq!(read(&foreign_out), sentinel);
    assert_eq!(ctx.allocated_bytes(), charged);
    foreign_input.release().unwrap();
    foreign_out.release().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    // This operation uses already charged buffers and zero device scratch.
    // The actual allocator enforces precharge; no fake kernel budget mutation.
    let tiny = device.create_context(WEIGHTS + EMBEDDING - 1).unwrap();
    let only_weight = tiny.allocate(WEIGHTS).unwrap();
    assert!(matches!(
        tiny.allocate(EMBEDDING),
        Err(Error::BudgetExceeded)
    ));
    assert_eq!(tiny.allocated_bytes(), WEIGHTS);
    only_weight.release().unwrap();
    assert_eq!(tiny.allocated_bytes(), 0);
    tiny.close().unwrap();
    assert_eq!(read(&weights), packed);
    assert_eq!(read(&input), embedding(false));
    for buffer in [out, input, weights] {
        buffer.release().unwrap();
    }
    assert_eq!(ctx.allocated_bytes(), 0);
    ctx.close().unwrap();
    println!(
        "PLE_VALUE_FULL finite_exact_words=5120 negative_unchanged_words=2559 guards=6 raw_last_row_nan=true cleanup=0"
    );
}
