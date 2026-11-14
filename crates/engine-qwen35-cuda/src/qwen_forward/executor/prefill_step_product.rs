//! `mtp_source` of a finished step: the validated product (token, position, ten residual streams, origin) an MTP
//! draft starts from, for a known-next prefill step and for a full target step. A stale origin or a non-finite stream
//! is refused.

use super::{
    Error, ForwardPhase, ModelBinding, Position, PrefillStepProduct, QwenSession, Result, TargetStepOrigin,
    TargetStepProduct, TokenId,
};

impl PrefillStepProduct {
    pub(in super::super) fn mtp_source<'a>(
        &'a self,
        binding: &ModelBinding,
        session: &QwenSession<'_>,
    ) -> Result<(TokenId, Position, &'a [f32], TargetStepOrigin)> {
        self.origin.validate(session)?;
        if !self.binding.matches(&binding.identity())
            || self.streams.len() != 10240
            || self.streams.iter().any(|value| !value.is_finite())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((self.token, self.position, &self.streams, self.origin.clone()))
    }
}
impl TargetStepProduct {
    /// Observation only: validates the actual current committed product first.
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_prefix_residual(&self, binding: &ModelBinding, session: &QwenSession<'_>) -> Result<Box<[u32]>> {
        let (_, _, values, _) = self.mtp_source(binding, session)?;
        Ok(values.iter().map(|value| value.to_bits()).collect())
    }

    pub(in super::super) fn mtp_source<'a>(
        &'a self,
        binding: &ModelBinding,
        session: &QwenSession<'_>,
    ) -> Result<(TokenId, Position, &'a [f32], TargetStepOrigin)> {
        self.origin.validate(session)?;
        if !self.binding.matches(&binding.identity())
            || self.streams.len() != 10240
            || self.streams.iter().any(|v| !v.is_finite())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((self.token, self.position, &self.streams, self.origin.clone()))
    }

    pub(crate) fn predicted(&self, session: &QwenSession<'_>) -> Result<TokenId> {
        self.origin.validate(session)?;
        Ok(self.predicted)
    }
    pub(in super::super) fn position(&self, session: &QwenSession<'_>) -> Result<Position> {
        self.origin.validate(session)?;
        Ok(self.position)
    }
    pub(in super::super) fn streams(
        &self,
        binding: &ModelBinding,
        token: TokenId,
        position: Position,
        session: &QwenSession<'_>,
    ) -> Result<&[f32]> {
        self.origin.validate(session)?;
        if !self.binding.matches(&binding.identity()) || self.token != token || self.position != position {
            return Err(Error::IdentityMismatch);
        }
        Ok(&self.streams)
    }
}

/// Stderr failures cannot replace the original stage error or alter rollback.
pub(super) fn diagnose<T>(phase: ForwardPhase, layer: u32, pos: Position, result: Result<T>) -> Result<T> {
    result.inspect_err(|error| {
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-native phase={phase:?} layer={layer} position={} error={error:?}",
            pos.get(),
        );
    })
}
