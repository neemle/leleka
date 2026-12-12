//! The accepted-prefix decision of a verification window: the count, the extra host charge of the journaled states
//! and the pure greedy rule (a row is accepted while its token equals the previous head and is not EOS).

use super::{
    Error, PrefixState, Result, TokenId, VerifiedTargetPrefix, attention_pointer_bytes, rolling_state_bytes,
};
use leleka_cuda_driver::Dims;

impl VerifiedTargetPrefix {
    pub(in crate::qwen_forward) fn count(&self) -> usize {
        self.count
    }
}

// Existing admission already charges one rolling state. Journal references
// retain T-1 additional genuine states, PLE histories and QSA pointer vectors.
pub(super) fn verification_extra_charge(dims: Dims, tokens: usize, end: u64, serving_cells: u64) -> Result<usize> {
    if !(1..=4).contains(&tokens) || end > serving_cells {
        return Err(Error::InvalidDimension);
    }
    let extra = tokens - 1;
    let qsa = usize::try_from(end)
        .map_err(|_| Error::Overflow)?
        .checked_mul(attention_pointer_bytes(dims))
        .ok_or(Error::Overflow)?;
    let state = rolling_state_bytes(dims).checked_add(qsa).ok_or(Error::Overflow)?;
    extra
        .checked_mul(state)
        .and_then(|n| n.checked_add(tokens * std::mem::size_of::<PrefixState>()))
        .ok_or(Error::Overflow)
}

// Pure decision only; the caller must separately authenticate every actual
// row/state/head and current source before this can mint a prefix capability.
pub(super) fn greedy_prefix(
    seed: TokenId,
    eos: Option<TokenId>,
    tokens: &[TokenId],
    heads: &[TokenId],
) -> Result<(usize, TokenId)> {
    if !(1..=4).contains(&tokens.len()) || tokens.len() != heads.len() || Some(seed) == eos {
        return Err(Error::IdentityMismatch);
    }
    let mut expected = seed;
    let mut count = 0;
    for (&token, &head) in tokens.iter().zip(heads) {
        if token != expected || Some(expected) == eos {
            break;
        }
        count += 1;
        expected = head;
    }
    if count == 0 {
        return Err(Error::IdentityMismatch);
    }
    Ok((count, expected))
}
