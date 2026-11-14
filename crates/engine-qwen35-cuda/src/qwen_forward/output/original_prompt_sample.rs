//! OriginalPromptSample: the authentic head result of the prompt's final row (greedy next token or the known
//! conditioning token) tied to one pending final phase, checked again before MTP uses it; and
//! FiniteLogits::validate_for.

use super::{
    BindingIdentity, Error, FiniteLogits, LogitValues, ModelBinding, OriginalPromptSample, Position, Result, TokenId,
    VOCABULARY, greedy, selected_token,
};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl OriginalPromptSample {
    pub(in crate::qwen_forward) fn greedy(
        binding: &ModelBinding,
        completed: &super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        logits: FiniteLogits,
    ) -> Result<Self> {
        txn.validate_final(completed)?;
        logits.validate_for(&binding.identity(), completed.token(), completed.position())?;
        let next = greedy(logits)?;
        txn.validate_final(completed)?;
        if txn.known_prompt_next()?.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(Self {
            binding: binding.identity(),
            phase: txn.phase(),
            token: completed.token(),
            position: completed.position(),
            next,
            conditioning: false,
        })
    }
    pub(in crate::qwen_forward) fn conditioning(
        binding: &ModelBinding,
        completed: &super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
    ) -> Result<Self> {
        txn.validate_final(completed)?;
        let next = txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
        completed.validate_conditioning(next)?;
        Ok(Self {
            binding: binding.identity(),
            phase: txn.phase(),
            token: completed.token(),
            position: completed.position(),
            next,
            conditioning: true,
        })
    }
    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &ModelBinding,
        completed: &super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
    ) -> Result<()> {
        txn.validate_final(completed)?;
        if !self.matches_final(binding, completed, txn) {
            return Err(Error::IdentityMismatch);
        }
        self.check_known_next(completed, txn)
    }
    fn matches_final(
        &self,
        binding: &ModelBinding,
        completed: &super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
    ) -> bool {
        self.binding.matches(&binding.identity())
            && self.phase.same(&txn.phase())
            && self.token == completed.token()
            && self.position == completed.position()
    }
    fn check_known_next(
        &self,
        completed: &super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
    ) -> Result<()> {
        if self.conditioning {
            if txn.known_prompt_next() != Ok(Some(self.next)) {
                return Err(Error::IdentityMismatch);
            }
            completed.validate_conditioning(self.next)?;
        } else if txn.known_prompt_next()?.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn next(&self) -> TokenId {
        self.next
    }
    pub(in crate::qwen_forward) fn emitted(&self) -> Option<TokenId> {
        if self.conditioning { None } else { Some(self.next) }
    }
}

impl FiniteLogits {
    /// Confirm that this opaque, completed result belongs to the exact
    /// bound token step before the session accepts it as a completed forward.
    pub(in super::super) fn validate_for(
        &self,
        binding: &BindingIdentity,
        token: TokenId,
        position: Position,
    ) -> Result<()> {
        if !self.binding.matches(binding) || self.token != token || self.position != position {
            return Err(Error::IdentityMismatch);
        }
        match &self.values {
            LogitValues::Full(values) if values.len() != VOCABULARY => {
                return Err(Error::InvalidDimension);
            }
            LogitValues::Compact(selection) => {
                selected_token(selection)?;
            }
            LogitValues::Full(_) | LogitValues::Selected(_) => {}
        }
        Ok(())
    }
}
