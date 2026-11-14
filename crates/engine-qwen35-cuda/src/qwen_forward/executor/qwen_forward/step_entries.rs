//! The forward-step entry points of QwenForward: greedy, KAR, MTP target and MTP prefill steps.

use super::{
    Error, KarPleCache, ModelBinding, OutputStage, Position, PrefillStepProduct, QwenForward, QwenSession, Result,
    StepCaches, StepPurpose, StepRequest, TargetStepProduct, TokenId,
};

impl QwenForward {
    pub(crate) fn step(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
    ) -> Result<TokenId> {
        Self::step_inner(StepRequest { binding, token, position: pos }, session, None, None)
    }

    /// Complete-forward entry retains the loaded output head across tokens.
    /// Unsupported stages abort the same transaction without state publication.
    pub(crate) fn step_with_output(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
    ) -> Result<TokenId> {
        Self::step_inner(StepRequest { binding, token, position: pos }, session, Some(output), None)
    }

    /// Explicit loaded KAR provider. Cache lifetime is borrowed from the
    /// caller's stable owner-thread Context; it is never self-referential.
    pub(crate) fn step_with_kar_ple_output(
        request: StepRequest<'_>,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        cache: &mut KarPleCache<'_>,
    ) -> Result<TokenId> {
        Self::step_inner(request, session, Some(output), Some(cache))
    }

    pub(in super::super) fn step_inner(
        request: StepRequest<'_>,
        session: &mut QwenSession<'_>,
        output: Option<&OutputStage<'_, '_>>,
        kar_cache: Option<&mut KarPleCache<'_>>,
    ) -> Result<TokenId> {
        let caches = StepCaches { kar: kar_cache, moe: None, dense: None };
        Self::step_core(request, session, output, caches, StepPurpose::Greedy)
            .and_then(|(predicted, _)| predicted.ok_or(Error::IdentityMismatch))
    }

    /// Retain the pre-output four-stream residual only for explicit MTP use.
    /// Native/KAR callers above keep their original allocation and math path.
    pub(crate) fn step_for_mtp(
        request: StepRequest<'_>,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
    ) -> Result<TargetStepProduct> {
        let caches = StepCaches { kar: kar_cache, moe: None, dense: None };
        Self::step_for_mtp_cached(request, session, output, caches)
    }

    /// A complete greedy step through the supplied weight caches.
    pub(crate) fn step_cached(
        request: StepRequest<'_>,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        caches: StepCaches<'_, '_, '_, '_>,
    ) -> Result<TokenId> {
        Self::step_core(request, session, Some(output), caches, StepPurpose::Greedy)
            .and_then(|(token, _)| token.ok_or(Error::IdentityMismatch))
    }

    /// A complete step through the supplied weight caches that retains the MTP target product.
    pub(crate) fn step_for_mtp_cached(
        request: StepRequest<'_>,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        caches: StepCaches<'_, '_, '_, '_>,
    ) -> Result<TargetStepProduct> {
        let (predicted, streams) = Self::step_core(request, session, Some(output), caches, StepPurpose::MtpTarget)?;
        target_product(request, session, predicted, streams)
    }

    /// A known-next prefill step through the supplied weight caches that retains the MTP prefill product.
    pub(crate) fn prefill_for_mtp_cached(
        request: StepRequest<'_>,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        caches: StepCaches<'_, '_, '_, '_>,
    ) -> Result<PrefillStepProduct> {
        let (predicted, streams) = Self::step_core(request, session, Some(output), caches, StepPurpose::MtpPrefill)?;
        if predicted.is_some() {
            return Err(Error::IdentityMismatch);
        }
        prefill_product(request, session, streams)
    }
}

fn target_product(
    request: StepRequest<'_>,
    session: &QwenSession<'_>,
    predicted: Option<TokenId>,
    streams: Option<Box<[f32]>>,
) -> Result<TargetStepProduct> {
    Ok(TargetStepProduct {
        binding: request.binding.identity(),
        token: request.token,
        position: request.position,
        predicted: predicted.ok_or(Error::IdentityMismatch)?,
        streams: streams.ok_or(Error::IdentityMismatch)?,
        origin: session.target_origin()?,
    })
}

fn prefill_product(
    request: StepRequest<'_>,
    session: &QwenSession<'_>,
    streams: Option<Box<[f32]>>,
) -> Result<PrefillStepProduct> {
    Ok(PrefillStepProduct {
        binding: request.binding.identity(),
        token: request.token,
        position: request.position,
        streams: streams.ok_or(Error::IdentityMismatch)?,
        origin: session.target_origin()?,
    })
}
