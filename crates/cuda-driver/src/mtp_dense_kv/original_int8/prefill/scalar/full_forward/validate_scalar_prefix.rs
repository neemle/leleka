//! Shared helpers of the draft step builders: validation of the scalar prefix owner, the command-push helper, and the
//! switches that select the sm120 daily or chain attention assets and the fixed kernel entries.

use super::{
    Error, F, FA, FullCommand, LaunchShape, OriginalGpuStream, OriginalMtpScalarPrefill, Result, SCALAR_FLAGS, checked,
    symbols,
};

// The drafter transfers the EXISTING scalar capture stream into its lifetime
// owner. Prefix planning uses the same physical resources without requiring a
// second stream; standalone scalar producer validation remains byte-exact.
pub(super) fn validate_scalar_prefix(s: &OriginalMtpScalarPrefill<'_>) -> Result<()> {
    if s.failed || s.context.is_poisoned() || s.modules.iter().any(Option::is_none) || s.has_pending {
        return Err(Error::ContextPoisoned);
    }
    if s.stream.as_ref().is_some_and(OriginalGpuStream::is_failed) {
        return Err(Error::ContextPoisoned);
    }
    for (b, n) in [
        (&s.scratch, s.layout.bytes),
        (&s.records, s.prompt_cap * 29 * 4),
        (&s.status, (s.prompt_cap.div_ceil(s.max_t) + 1) * SCALAR_FLAGS * 4),
    ] {
        checked(s.context, b.as_ref().ok_or(Error::ContextPoisoned)?, n)?;
    }
    Ok(())
}
/// Appends the launch of kernel `index` of module `asset` with `shape` and `args` to the command list `v`.
pub(super) fn push(
    v: &mut Vec<FullCommand>,
    asset: usize,
    index: usize,
    shape: LaunchShape,
    args: Vec<F>,
) -> Result<()> {
    v.try_reserve(1).map_err(|_| Error::HostAllocation)?;
    v.push(FullCommand { asset, index, shape, args: FA::new(args)? });
    Ok(())
}
/// `LELEKA_SM120_ATTN_DAILY_MTP=1` (opt-in, default off, untested on the real model): the MTP draft step's attention
/// chunk and merge are upstream's `attn_chunk_kernel_pre75` / `attn_merge_v2_kernel` (sm120_attn_daily.cu,
/// byte-identical to the Original's by the probe) instead of the Original's chunk kernel and
/// `chain_qsa_decode_merge_n`. sm_120 only.
pub(super) fn daily_mtp() -> bool {
    let absent = crate::arch_ptx::active_kernel_set().absent;
    !absent.contains(&leleka_model_profile::SpecialisedKernel::AttnDaily) && crate::settings::SM120_ATTN_DAILY_MTP.get()
}
/// `LELEKA_CHAIN` selects a group that launches from the chain module inside the MTP draft program.
pub(super) fn chain_mtp_assets() -> bool {
    let f = crate::original_verify::chain::flags();
    f.mtp || f.head
}
pub(super) fn fixed_entry(asset: usize, name: &str) -> Result<usize> {
    symbols::ASSETS
        .get(asset)
        .and_then(|(_, e)| e.iter().position(|n| n.to_bytes() == name.as_bytes()))
        .ok_or(Error::UnsupportedQwenOperation)
}
pub(super) fn mmvf_block(n: usize) -> u32 {
    let mut best = 32;
    let mut it = n.div_ceil(64);
    for b in (64..=256).step_by(32) {
        let v = n.div_ceil(2 * b);
        if v < it {
            it = v;
            best = b;
        }
    }
    best as u32
}
