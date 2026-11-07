//! Moved out of the parent module by STRA-338: impl Drop_for_OriginalMtpDrafter, impl OriginalMtpFullPolicy, impl
//! OriginalMtpFullPolicy, impl OriginalMtpFullPolicy, impl OriginalMtpDrafter, impl OriginalMtpDrafter.

#[allow(unused_imports)]
use super::*;

impl Drop for OriginalMtpDrafter<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl OriginalMtpFullPolicy {
    pub(super) fn for_capture(&self, j: usize, coupled: bool) -> Self {
        let k = &self.kv;
        Self {
            native_router: self.native_router,
            legacy_router_mode: self.legacy_router_mode,
            native_shared_scalar: self.native_shared_scalar,
            native_combine: self.native_combine,
            old_grouped_s2: self.old_grouped_s2,
            native_final_gr: self.native_final_gr,
            fp32_final_gr: self.fp32_final_gr,
            gr: self.gr,
            kv: DraftKvPolicy {
                disabled: k.disabled,
                hybrid: k.hybrid,
                rotated: k.rotated,
                q4: k.q4,
                alternate_f16: k.alternate_f16,
                mode: k.mode,
                rope_table_enabled: k.rope_table_enabled,
                multimodal_positions: k.multimodal_positions,
                theta_scale: k.theta_scale,
                freq_scale: k.freq_scale,
                corr_low: k.corr_low,
                corr_high: k.corr_high,
                ext_factor: k.ext_factor,
                mscale: k.mscale,
            },
            coupled_j: if coupled { Some(j as u8) } else { None },
        }
    }
}

impl OriginalMtpFullPolicy {
    pub(super) fn capture_key(&self) -> [u32; 23] {
        let k = &self.kv;
        [
            self.native_router as u32,
            self.legacy_router_mode as u32,
            self.native_shared_scalar as u32,
            self.native_combine as u32,
            self.old_grouped_s2 as u32,
            self.native_final_gr as u32,
            self.fp32_final_gr as u32,
            gr_variant_code(self.gr),
            k.disabled as u32,
            k.alternate_f16 as u32,
            k.rotated as u32,
            k.q4 as u32,
            k.hybrid as u32,
            k.mode as u32,
            k.theta_scale.to_bits(),
            k.freq_scale.to_bits(),
            k.corr_low.to_bits(),
            k.corr_high.to_bits(),
            k.ext_factor.to_bits(),
            k.mscale.to_bits(),
            k.rope_table_enabled as u32,
            k.multimodal_positions as u32,
            0,
        ]
    }
}

impl OriginalMtpFullPolicy {
    pub(in super::super) fn validate_selected(&self) -> Result<()> {
        let k = &self.kv;
        if self.legacy_router_mode > 2 || kv_unsupported(k) {
            return Err(Error::UnsupportedQwenOperation);
        }
        if [k.theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.mscale].iter().any(|v| !v.is_finite())
            || k.theta_scale <= 0.0
            || k.freq_scale <= 0.0
            || k.mscale <= 0.0
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
}
/// A draft KV policy the literal Original path does not run: any disabled, hybrid, rotated, q4, f16-alternate,
/// non-zero-mode, rope-table or multimodal-position variant.
fn kv_unsupported(k: &DraftKvPolicy) -> bool {
    k.disabled
        || k.hybrid
        || k.rotated
        || k.q4
        || k.alternate_f16
        || k.mode != 0
        || k.rope_table_enabled
        || k.multimodal_positions
}
fn gr_variant_code(gr: OriginalMtpGrVariant) -> u32 {
    match gr {
        OriginalMtpGrVariant::Plain => 0,
        OriginalMtpGrVariant::Split => 1,
        OriginalMtpGrVariant::Staged => 2,
    }
}

impl<'ctx> OriginalMtpDrafter<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_inner(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        a: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
        first_rows: Option<usize>,
        direct_window: bool,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.launch_inner(
            ring,
            prior,
            window,
            selection,
            a,
            max_drafts,
            min_p,
            policy,
            coupled,
            first_rows,
            direct_window,
            None,
        )?;
        self.finish_inner(ring, prior, policy)
    }
    /// `draft_from_verifier` in two halves, so the host can work while the first draft graph runs (generate.cpp:
    /// the draft follows the commit on one stream and the host waits only for its tokens). `after` is the
    /// verifier's pending commit event: the draft stream waits it on the device. Nothing else may use the drafter,
    /// the ring or the prior until `finish_from_verifier`; a launched draft is always finished or released
    /// (`release_verifier_bindings`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_from_verifier(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        a: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
        after: Option<&mut OriginalGpuEvent<'ctx>>,
    ) -> Result<()> {
        self.launch_inner(ring, prior, window, selection, a, max_drafts, min_p, policy, coupled, None, true, after)
    }
    /// The read-back half of `launch_from_verifier`: the same completed draft `draft_from_verifier` returns.
    pub fn finish_from_verifier(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.finish_inner(ring, prior, policy)
    }
    /// A draft is enqueued and not yet finished.
    pub fn draft_in_flight(&self) -> bool {
        self.in_flight.is_some()
    }
    /// Explicit actual SessionState/Verifier coupling. Root must supply the real
    /// completed window and matching genuine head selection from the same txn.
    /// Initial draft_first remains the separate Original repeat-row path.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_from_verifier(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        a: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.draft_inner(ring, prior, window, selection, a, max_drafts, min_p, policy, coupled, None, true)
    }
}

impl<'ctx> OriginalMtpDrafter<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub fn draft_first_from_verifier(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        rows: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.draft_inner(ring, prior, window, selection, 0, max_drafts, min_p, policy, coupled, Some(rows), true)
    }
}
