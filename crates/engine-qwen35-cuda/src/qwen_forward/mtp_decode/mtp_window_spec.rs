//! Request and result types of one verified MTP window: depth, remaining tokens and EOS of the spec, the window
//! error, and the verified tokens with the draft step count. Also holds the conservative host charge of the draft K/V
//! prefill of a prompt.

use super::{Dimension, Error, MtpVerifiedWindow, MtpWindowError, MtpWindowSpec, Result, TargetStepProduct, TokenId};

impl MtpWindowSpec {
    pub(crate) fn new(depth: usize, remaining: usize, eos: Option<TokenId>) -> Result<Self> {
        if !(1..=4).contains(&depth) {
            return Err(Error::InvalidDimension);
        }
        if let Some(token) = eos
            && token != TokenId::new(u64::from(token.get()), Dimension::new(248320)?)?
        {
            return Err(Error::InvalidToken);
        }
        Ok(Self { depth, remaining, eos })
    }
}
impl From<Error> for MtpWindowError {
    fn from(error: Error) -> Self {
        Self::Forward(error)
    }
}
impl MtpVerifiedWindow {
    pub(crate) fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }
    /// Actual work count only; no speed or quality estimate is inferred.
    pub(crate) fn draft_steps(&self) -> usize {
        self.draft_steps
    }
    pub(crate) fn into_parts(self) -> (Vec<TokenId>, TargetStepProduct, bool) {
        (self.tokens, self.latest, self.eos)
    }
}

// Conservative charge separate from the transaction's existing 98MiB MTP
// temporaries: actual 64MiB payload, cell/allocator metadata, three bounded
// pointer vectors, and conversion Vec + immutable actual whole-prompt Box.
pub(super) fn kv_prefill_host_charge(prompt_len: usize) -> Result<usize> {
    if !(2..=crate::qwen_forward::contract::serving_cells() as usize).contains(&prompt_len) {
        return Err(Error::InvalidDimension);
    }
    (64usize * 1024 * 1024)
        .checked_add(32768 * (128 + 3 * std::mem::size_of::<std::rc::Rc<()>>()))
        .and_then(|n| n.checked_add(prompt_len.checked_mul(2 * std::mem::size_of::<TokenId>())?))
        .ok_or(Error::Overflow)
}
