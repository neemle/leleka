//! Whole `MtpDrafter::load` + `bind` ownership port for the selected Original path.
//! The constructor follows the source acquisition order: immutable MTP roles
//! (RT directory bank or the pinned pack), native output head, optional
//! `draft_vocab.bin` head gather, one shared scalar/full physical layout, then
//! the sole draft-session ring, and finally the loaded `OriginalMtpActor` that
//! links `idle/device/kv_restore/set_*/draft*` to those owners.  It performs no
//! launch and does not manufacture a verifier receipt; the serving adapter
//! supplies those at a later boundary.

use super::{
    contract::{Error, Result, Stage},
    executor::original_prompt::embedding::OriginalPromptEmbedding,
    moe_weight_cache::{MoeWeightCache, MtpHeadSources, RetainedOriginalMtpWeights},
    output_native::{OriginalMtpNativeHead, OriginalNativeOutput},
    session::{QwenSession, original_prompt::draft::OriginalDraftSession},
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
use leleka_cuda_driver::{
    Context, MtpOriginalInt8, OriginalMtpActor, OriginalMtpCapture, OriginalMtpDraftHead, OriginalMtpDrafter,
    OriginalMtpKvStartup, OriginalMtpLoadFailure, OriginalMtpLoadMeter, OriginalMtpLoadPlan, OriginalMtpPlanError,
    OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix,
};
use std::{path::Path, rc::Rc};

mod draft_operands;
pub(in crate::qwen_forward) use draft_operands::{DraftAttachmentTables, DraftAttachmentTarget, RtMtpLoad};

/// Everything `MtpDrafter::load(rt_dir, g, ss, max_t, err, window)` receives
/// besides geometry (which comes from the binding) and the RT directory.
#[derive(Clone, Copy, Debug)]
pub(in crate::qwen_forward) struct OriginalMtpRequest {
    pub(in crate::qwen_forward) max_t: usize,
    /// Prompt chunk capacity of the scalar-prefill records.
    pub(in crate::qwen_forward) prompt_capacity: usize,
    /// `coupled_draft_env()`: a preference, resolved against the real subset
    /// width into the actual layout by the load plan.
    pub(in crate::qwen_forward) coupled: bool,
    /// `load(..., window)`; Original default 32768.
    pub(in crate::qwen_forward) window: i64,
    pub(in crate::qwen_forward) kv: OriginalMtpKvStartup,
}

/// A load refusal: the fixed runtime error plus, when the driver produced one,
/// the Original `mtp: ...` text the caller may print as `strata generate: ...`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) struct OriginalMtpLoadError {
    pub(in crate::qwen_forward) error: Error,
    pub(in crate::qwen_forward) message: Option<String>,
}

/// Model-affine full MTP graphs, their immutable role bank and the loaded
/// actor.  The canonical `OriginalDraftSession` receives the one ring created
/// by the same driver shared-layout allocation; it is deliberately kept outside
/// this owner so the genuine prompt/verification transaction remains its sole
/// mutator.
pub(in crate::qwen_forward) struct OriginalMtpFullOwner<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    actor: Option<OriginalMtpActor<'ctx>>,
    max_t: usize,
    failed: bool,
}

/// What the source-ordered preparation of a load hands to the later assembly steps.
struct PreparedLoad<'ctx> {
    meter: OriginalMtpLoadMeter,
    head: OriginalMtpNativeHead<'ctx>,
    plan: OriginalMtpLoadPlan,
    draft_head: Option<OriginalMtpDraftHead<'ctx>>,
    coupled_layout: bool,
}
/// The drafter, the KV ring and the shared full-forward weights an actor adopts.
type AdoptParts<'ctx> = (OriginalMtpDrafter<'ctx>, MtpOriginalInt8<'ctx>, Rc<OriginalMtpRetainedFullWeights<'ctx>>);

/// The only construction output accepted by the runtime.  The graph owner and
/// draft session are born from the identical original physical layout; callers
/// cannot join an arbitrary standalone MTP ring to the full-forward graphs.
pub(in crate::qwen_forward) struct OriginalMtpFullAssembly<'ctx> {
    pub(in crate::qwen_forward) draft: OriginalDraftSession<'ctx>,
    pub(in crate::qwen_forward) owner: OriginalMtpFullOwner<'ctx>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_refusals_map_to_fixed_errors_and_keep_the_original_text() {
        let cases = [
            (OriginalMtpPlanError::MaxTOutOfRange, Error::InvalidDimension, "mtp: max_t out of range"),
            (OriginalMtpPlanError::Geometry, Error::InvalidDimension, "mtp: invalid geometry"),
            (OriginalMtpPlanError::Overflow, Error::Overflow, "mtp: resource size overflow"),
            (
                OriginalMtpPlanError::RingMode,
                Error::InvalidDimension,
                "mtp: the draft K/V ring does not match the planned KV mode",
            ),
            (
                OriginalMtpPlanError::ClosedProfile("draft attention window"),
                Error::Unsupported(Stage::Session),
                "mtp: unsupported draft attention window for the retained Original owners",
            ),
        ];
        for (plan, error, text) in cases {
            let mapped = plan_error(plan);
            assert_eq!(mapped.error, error);
            assert_eq!(mapped.message.as_deref(), Some(text));
        }
        // a runtime-only error carries no driver text
        assert_eq!(
            OriginalMtpLoadError::from(Error::IdentityMismatch),
            OriginalMtpLoadError { error: Error::IdentityMismatch, message: None }
        );
    }

    #[test]
    fn default_request_is_the_original_window_over_the_int8_ring() {
        let request = OriginalMtpRequest::ring_int8(4, 512, true, 20480);
        assert_eq!((request.max_t, request.prompt_capacity, request.coupled), (4, 512, true));
        assert_eq!(request.window, 32768);
        assert_eq!(request.kv, OriginalMtpKvStartup::ring_int8(20480));
        assert!(
            request.kv.int8 && !request.kv.q4 && !request.kv.hybrid && !request.kv.ring_off && !request.kv.main_off
        );
    }
}

mod impl_originalmtprequest;
#[allow(unused_imports)]
use impl_originalmtprequest::capture_of;
#[allow(unused_imports)]
use impl_originalmtprequest::plan_error;
mod impl_originalmtpfullowner;
mod impl_originalmtpfullowner_2;
#[allow(unused_imports)]
use impl_originalmtpfullowner_2::driver_error;
