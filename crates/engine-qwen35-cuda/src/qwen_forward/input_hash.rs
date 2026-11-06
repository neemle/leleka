use super::super::contract::{Error, Result};
use crate::model_binding::qwen4exp_input::{InputConstants, PLE_ROWS, VOCABULARY};

pub(super) fn rows(
    token: u32,
    predecessors: [i32; 2],
    constants: &InputConstants,
) -> Result<[u64; 16]> {
    if token >= VOCABULARY
        || predecessors
            .iter()
            .any(|&v| v < -1 || v >= VOCABULARY as i32)
    {
        return Err(Error::InvalidToken);
    }
    let context = context(token, predecessors, constants.eos());
    let mut output = [0; 16];
    for (head, row) in output.iter_mut().enumerate() {
        let count = if head < 8 { 2 } else { 3 };
        let hash = mixed(&context[..count], constants.multipliers());
        *row = (hash % constants.vocabularies()[head])
            .checked_add(constants.offsets()[head])
            .ok_or(Error::Overflow)?;
        if *row >= PLE_ROWS {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(output)
}
fn context(token: u32, predecessors: [i32; 2], eos: u32) -> [u64; 3] {
    let mut context = [u64::from(token), 0, 0];
    let mut cut = false;
    for (index, &prior) in predecessors.iter().rev().enumerate() {
        cut |= prior == -1 || prior == eos as i32;
        context[index + 1] = if cut { u64::from(eos) } else { prior as u64 };
    }
    context
}
fn mixed(context: &[u64], multipliers: &[u64; 3]) -> u64 {
    context
        .iter()
        .zip(multipliers)
        .fold(0, |hash, (&token, &multiplier)| {
            hash ^ token.wrapping_mul(multiplier)
        })
}

#[cfg(test)]
use crate::model_binding::input_reference as reference;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_all_heads_use_original_predecessor_order_and_eos_rules() {
        let constants = InputConstants::test_fixture();
        for case in reference::HASH_CASES {
            let actual = rows(case.token, case.prev, &constants).unwrap();
            assert_eq!(actual, case.rows.map(u64::from), "{}", case.name);
        }
    }
    #[test]
    fn wrapping_recurrence_does_not_widen_token_domain() {
        let constants = InputConstants::test_fixture();
        for (count, expected) in [
            (2, reference::RAW_WRAP_MIXED[0]),
            (3, reference::RAW_WRAP_MIXED[1]),
        ] {
            assert_eq!(
                mixed(
                    &reference::RAW_WRAP_CONTEXT[..count],
                    constants.multipliers()
                ),
                expected
            );
        }
        for (token, prior) in [
            (248320, [0, 0]),
            (u32::MAX, [-1, -1]),
            (0, [-2, 1]),
            (0, [1, 248320]),
        ] {
            assert_eq!(rows(token, prior, &constants), Err(Error::InvalidToken));
        }
    }
}
