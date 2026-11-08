//! Two temporary, source-bound whole expert triplets. No cache-hit or row proof.
//! Root alone supplies the scheduler/current-transaction checks and registration.
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, ModelBinding, MoeExpertBlock, MoeMatrixRole, MoeRoutedSourceScope, MoeWeightDescriptor,
};
use crate::qwen_forward::contract::{Error, Result, Stage};
use crate::qwen_forward::qsa_index::{binding_error, driver_error};
use leleka_cuda_driver::{Context, DeviceBuffer, OwnedCopyPoll, PendingOwnedCopy};
use std::cell::Cell;

const SLOTS: usize = 2;
const ROLES: [MoeMatrixRole; 3] = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
const CLOSED_MAXIMUM: [usize; 3] = [870_400, 870_400, 921_600];
const RESERVE: usize = 128 * 1024 * 1024;
const HOST_LIMIT: usize = 16 * 1024 * 1024;
type Buffers<'ctx> = [Option<DeviceBuffer<'ctx>>; 3];

#[allow(clippy::large_enum_variant)] // Exactly two inline owners; avoid a new heap allocation during staging.
enum Slot<'ctx> {
    Idle { layer: Option<u32>, buffers: Buffers<'ctx> },
    Pending { keys: [MoeWeightDescriptor; 3], copy: PendingOwnedCopy<'ctx>, host_bytes: usize },
    Completed { keys: [MoeWeightDescriptor; 3], buffers: Buffers<'ctx> },
    // Only inside a synchronous exclusive callback; no public readiness bit.
    InUse,
}

/// Which completed slot of the ephemeral owner is loaned and which member of the routed source it must equal,
/// under which model binding.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct TripletLoanRequest<'binding> {
    pub(in crate::qwen_forward) binding: &'binding ModelBinding,
    pub(in crate::qwen_forward) member: usize,
    pub(in crate::qwen_forward) slot: usize,
}

pub(in crate::qwen_forward) struct EphemeralRoutedOwner<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    maximum: [usize; 3],
    slots: [Slot<'ctx>; SLOTS],
    failed: bool,
    mapped: Option<MappedStage<'ctx>>,
    #[cfg(test)]
    completed_loans: u64,
}

#[cfg(test)]
mod cancel_policy_tests {
    use super::*;

    #[test]
    fn only_an_observed_executor_cancel_on_a_healthy_owner_keeps_it_alive() {
        let cancel = Error::Unsupported(Stage::Executor);
        assert!(healthy_cancel(&cancel, true, false, false));
        assert!(!healthy_cancel(&cancel, false, false, false), "the code alone never qualifies");
        assert!(!healthy_cancel(&cancel, true, true, false), "already failed");
        assert!(!healthy_cancel(&cancel, true, false, true), "poisoned Context is never cleared");
        for other in [
            Error::CudaExecution,
            Error::IdentityMismatch,
            Error::NonFinite,
            Error::InputAllocation,
            Error::Overflow,
            Error::Unsupported(Stage::Binding),
            Error::Unsupported(Stage::MoeExpert),
        ] {
            assert!(!healthy_cancel(&other, true, false, false), "observed but not the cancel code: {other:?}");
            assert!(!healthy_cancel(&other, false, false, false), "{other:?}");
        }
    }

    #[test]
    fn the_flag_is_set_only_by_a_true_answer_of_the_real_closure() {
        let observed = Cell::new(false);
        let mut answers = [false, false, true, false].into_iter();
        let mut real = || answers.next().unwrap();
        let mut wrapped = observe_cancel(&observed, &mut real);
        assert!(!wrapped());
        assert!(!wrapped());
        assert!(!observed.get(), "false answers never set it");
        assert!(wrapped());
        assert!(observed.get());
        assert!(!wrapped(), "the wrapper forwards answers unchanged");
        assert!(observed.get(), "once seen it stays set for this loan");
        let fresh = Cell::new(false);
        let mut quiet = || false;
        let mut wrapped = observe_cancel(&fresh, &mut quiet);
        assert!(!wrapped());
        assert!(!fresh.get(), "a new loan starts without an observation");
    }
}

/// Actual native single-plan16 or explicitly split-plan8 staging. A size or
/// verification token count never invents an Original split-plan witness.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) enum MappedStageShape {
    Single16,
    #[allow(dead_code)]
    Split8,
}
use leleka_cuda_driver::{MappedExpertBank, MappedExpertCopyScratch, PendingMappedExpertCopy};
use std::rc::Rc;
type CopyScratch<'ctx> = Option<MappedExpertCopyScratch<'ctx>>;
enum MappedSlot<'ctx> {
    Idle { buffers: Buffers<'ctx>, scratch: CopyScratch<'ctx> },
    Pending { keys: [MoeWeightDescriptor; 3], copy: PendingMappedExpertCopy<'ctx> },
    Completed { keys: [MoeWeightDescriptor; 3], buffers: Buffers<'ctx>, scratch: CopyScratch<'ctx> },
    InUse,
}
struct MappedStage<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    maximum: [usize; 3],
    bank: Option<Rc<MappedExpertBank<'ctx>>>,
    slots: Vec<MappedSlot<'ctx>>,
}

#[path = "cache_ephemeral_routed/healthy_cancel_fn.rs"]
mod healthy_cancel_fn;
#[allow(unused_imports)]
use healthy_cancel_fn::close_buffers;
#[allow(unused_imports)]
use healthy_cancel_fn::close_slot;
#[allow(unused_imports)]
use healthy_cancel_fn::combine;
#[allow(unused_imports)]
use healthy_cancel_fn::empty_slot;
#[allow(unused_imports)]
use healthy_cancel_fn::healthy_cancel;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use healthy_cancel_fn::observe_cancel;
#[path = "cache_ephemeral_routed/impl_drop_for_ephemeralroutedowner.rs"]
mod impl_drop_for_ephemeralroutedowner;
#[path = "cache_ephemeral_routed/impl_ephemeralroutedowner.rs"]
mod impl_ephemeralroutedowner;
