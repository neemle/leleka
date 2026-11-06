use super::{InputBindingError, InputResult};
use leleka_quant_core as quant;

pub(super) fn row_bytes(kind: u32, values: usize) -> InputResult<usize> {
    let (elements, bytes) = match kind {
        0 => (1, 4),
        1 | 30 => (1, 2),
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        18 => (256, 98),
        20 => (32, 18),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        42 => (64, 18),
        _ => return Err(InputBindingError::UnsupportedKind),
    };
    if values == 0 || !values.is_multiple_of(elements) {
        return Err(InputBindingError::Geometry);
    }
    (values / elements)
        .checked_mul(bytes)
        .ok_or(InputBindingError::Geometry)
}
pub(super) fn row(kind: u32, bytes: &[u8], values: usize) -> InputResult<Box<[f32]>> {
    if bytes.len() != row_bytes(kind, values)? {
        return Err(InputBindingError::Geometry);
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(values)
        .map_err(|_| InputBindingError::Allocation)?;
    output.resize(values, 0.0);
    match kind {
        0 | 1 | 30 => scalar(kind, bytes, &mut output),
        _ => packed(kind, bytes, &mut output)?,
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err(InputBindingError::NonFinite);
    }
    Ok(output.into_boxed_slice())
}
fn scalar(kind: u32, bytes: &[u8], output: &mut [f32]) {
    if kind == 0 {
        for (value, encoded) in output.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*encoded);
        }
    } else {
        for (value, encoded) in output.iter_mut().zip(bytes.as_chunks::<2>().0) {
            let bits = u16::from_le_bytes(*encoded);
            *value = if kind == 1 {
                quant::f16_bits_to_f32(bits)
            } else {
                f32::from_bits(u32::from(bits) << 16)
            };
        }
    }
}
fn packed(kind: u32, bytes: &[u8], output: &mut [f32]) -> InputResult<()> {
    let decode = match kind {
        8 => quant::q8_0::decode_into,
        12 => quant::q4_k::decode_into,
        13 => quant::q5_k::decode_into,
        14 => quant::q6_k::decode_into,
        18 => quant::iq3_xxs::decode_into,
        20 => quant::iq4_nl::decode_into,
        21 => quant::iq3_s::decode_into,
        22 => quant::iq2_s::decode_into,
        23 => quant::iq4_xs::decode_into,
        42 => quant::q2_0::decode_into,
        _ => return Err(InputBindingError::UnsupportedKind),
    };
    decode(bytes, output).map_err(|_| InputBindingError::Geometry)
}

#[cfg(test)]
use crate::model_binding::input_reference as reference;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn iq4_nl_five_block_rows_match_independent_head_order_bits() {
        for case in reference::DECODE_CASES {
            let actual = row(20, &case.encoded, 160).unwrap();
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                case.expected_words,
                "{}",
                case.name
            );
        }
    }
    #[test]
    fn scalar_binary_formats_preserve_exact_finite_bits() {
        for (kind, bytes) in [(1, 0xbc00u16), (30, 0xbf80u16)] {
            assert_eq!(
                row(kind, &bytes.to_le_bytes(), 1).unwrap()[0].to_bits(),
                (-1.0f32).to_bits()
            );
        }
        let input = [-0.0f32, 1.5];
        let bytes: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            row(0, &bytes, 2)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            input.map(f32::to_bits)
        );
    }
    #[test]
    fn invalid_sizes_kinds_and_nonfinite_payloads_are_not_published() {
        assert_eq!(
            row_bytes(999, 2560),
            Err(InputBindingError::UnsupportedKind)
        );
        for values in [0, 159, 161, usize::MAX] {
            assert!(row_bytes(20, values).is_err());
        }
        assert_eq!(row(20, &[0; 89], 160), Err(InputBindingError::Geometry));
        assert_eq!(
            row(0, &f32::NAN.to_le_bytes(), 1),
            Err(InputBindingError::NonFinite)
        );
        let mut iq = [0; 90];
        iq[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert_eq!(row(20, &iq, 160), Err(InputBindingError::NonFinite));
    }
}

#[cfg(test)]
mod descriptor_tests {
    use super::*;
    #[test]
    fn every_admitted_descriptor_has_exact_bounded_embedding_storage() {
        for (kind, expected) in [
            (0, 10240),
            (1, 5120),
            (30, 5120),
            (8, 2720),
            (12, 1440),
            (13, 1760),
            (14, 2100),
            (18, 980),
            (20, 1440),
            (21, 1100),
            (22, 820),
            (23, 1360),
            (42, 720),
        ] {
            assert_eq!(row_bytes(kind, 2560), Ok(expected));
            let decoded = row(kind, &vec![0; expected], 2560).unwrap();
            assert_eq!(decoded.len(), 2560);
            assert!(decoded.iter().all(|v| v.is_finite()));
        }
    }
}
