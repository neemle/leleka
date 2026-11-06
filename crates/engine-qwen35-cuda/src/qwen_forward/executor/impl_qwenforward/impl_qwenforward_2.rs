//! Moved out of the parent module by STRA-338: impl QwenForward.

#[allow(unused_imports)]
use super::*;

impl QwenForward {
    pub(crate) fn step(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
    ) -> Result<TokenId> {
        Self::step_inner(binding, token, pos, session, None, None)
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
        Self::step_inner(binding, token, pos, session, Some(output), None)
    }

    /// Explicit loaded KAR provider. Cache lifetime is borrowed from the
    /// caller's stable owner-thread Context; it is never self-referential.
    pub(crate) fn step_with_kar_ple_output(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        cache: &mut KarPleCache<'_>,
    ) -> Result<TokenId> {
        Self::step_inner(binding, token, pos, session, Some(output), Some(cache))
    }

    pub(in super::super) fn step_inner(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: Option<&OutputStage<'_, '_>>,
        kar_cache: Option<&mut KarPleCache<'_>>,
    ) -> Result<TokenId> {
        Self::step_core(binding, token, pos, session, output, kar_cache, None, None, false, false)
            .and_then(|(predicted, _)| predicted.ok_or(Error::IdentityMismatch))
    }

    /// Retain the pre-output four-stream residual only for explicit MTP use.
    /// Native/KAR callers above keep their original allocation and math path.
    pub(crate) fn step_for_mtp(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
    ) -> Result<TargetStepProduct> {
        Self::step_for_mtp_cached(binding, token, pos, session, output, kar_cache, None, None)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
    ) -> Result<TokenId> {
        Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            Some(moe_cache),
            Some(dense_cache),
            false,
            false,
        )
        .and_then(|(token, _)| token.ok_or(Error::IdentityMismatch))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_for_mtp_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: Option<&mut MoeWeightCache<'_>>,
        dense_cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<TargetStepProduct> {
        let (predicted, streams) = Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            moe_cache,
            dense_cache,
            true,
            false,
        )?;
        target_product(binding, token, pos, session, predicted, streams)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_for_mtp_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
    ) -> Result<PrefillStepProduct> {
        let (predicted, streams) = Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            Some(moe_cache),
            Some(dense_cache),
            true,
            true,
        )?;
        if predicted.is_some() {
            return Err(Error::IdentityMismatch);
        }
        prefill_product(binding, token, pos, session, streams)
    }
}

fn target_product(
    binding: &ModelBinding,
    token: TokenId,
    pos: Position,
    session: &QwenSession<'_>,
    predicted: Option<TokenId>,
    streams: Option<Box<[f32]>>,
) -> Result<TargetStepProduct> {
    Ok(TargetStepProduct {
        binding: binding.identity(),
        token,
        position: pos,
        predicted: predicted.ok_or(Error::IdentityMismatch)?,
        streams: streams.ok_or(Error::IdentityMismatch)?,
        origin: session.target_origin()?,
    })
}

fn prefill_product(
    binding: &ModelBinding,
    token: TokenId,
    pos: Position,
    session: &QwenSession<'_>,
    streams: Option<Box<[f32]>>,
) -> Result<PrefillStepProduct> {
    Ok(PrefillStepProduct {
        binding: binding.identity(),
        token,
        position: pos,
        streams: streams.ok_or(Error::IdentityMismatch)?,
        origin: session.target_origin()?,
    })
}
