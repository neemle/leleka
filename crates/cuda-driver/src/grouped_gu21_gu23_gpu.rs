//! Source-only component proof: every original scalar product precedes adapters.
//! Genuine CUDA owners only; this is not a ModelBinding/row publication proof.
use super::*;

fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    buffer.copy_from(bytes)?;
    Ok(buffer)
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.bytes];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
fn gu_weights(format: RoutedFormat, salt: usize) -> Vec<u8> {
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
fn down_weights(format: RoutedFormat) -> Vec<u8> {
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
fn input(column: usize, zero: bool) -> Vec<u8> {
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
struct Comparison {
    name: String,
    expected: Vec<u8>,
    actual: Vec<u8>,
}
/// Every comparison matches; returns the number of finite product words.
fn exact_finite_words(products: Vec<Comparison>) -> usize {
    let mut words = 0;
    for product in products {
        assert_eq!(product.actual, product.expected, "{}", product.name);
        if product.name.starts_with("product") || product.name.starts_with("repeat") {
            for word in product.actual.as_chunks::<4>().0 {
                assert!(f32::from_le_bytes(*word).is_finite(), "{}", product.name);
                words += 1;
            }
        }
    }
    words
}

#[test]
#[ignore = "root-only new native GU21/23 column adapters, no model or speed proof"]
fn original_first_gu21_gu23_full_products_refusals_reset_and_cleanup() {
    assert!(std::env::var("LELEKA_STRA172_RUN_GROUPED_GU21_GU23").is_ok_and(|value| value == "yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(32 * 1024 * 1024).unwrap();
    let mut products = Vec::new();
    let mut refusals = Vec::new();
    let work = numeric(&context, &mut products).and_then(|()| guards(&context, &device, &mut refusals));
    let allocated = context.allocated_bytes();
    let closed = context.close();
    assert_eq!(work, Ok(()));
    assert_eq!(allocated, 0);
    assert_eq!(closed, Ok(()));
    for check in &refusals {
        assert!(*check, "prewrite/numeric/reset guard failed");
    }
    let words = exact_finite_words(products);
    assert_eq!(words, 4_208_640);
    assert_eq!(refusals.len(), 44);
    println!(
        "STRA172_GROUPED_GU21_GU23 exact_words={words} guards={} \
         formats=21,23 down=20,42 T=1,2,3,4,63,64 allocated=0 no_model=true",
        refusals.len()
    );
}

#[path = "grouped_gu21_gu23_gpu/grouped_numeric_run.rs"]
mod grouped_numeric_run;
#[allow(unused_imports)]
use grouped_numeric_run::numeric;
#[path = "grouped_gu21_gu23_gpu/guards_fn.rs"]
mod guards_fn;
#[allow(unused_imports)]
use guards_fn::guards;
