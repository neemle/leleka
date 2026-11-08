//! Moved out of the parent module by STRA-338: impl OriginalMtpScalarPrefill.

#[allow(unused_imports)]
use super::*;

#[path = "impl_originalmtpscalarprefill/call_admission.rs"]
mod call_admission;
#[path = "impl_originalmtpscalarprefill/group_capture.rs"]
mod group_capture;
#[path = "impl_originalmtpscalarprefill/group_loop.rs"]
mod group_loop;
#[path = "impl_originalmtpscalarprefill/impl_originalmtpscalarprefill_2.rs"]
mod impl_originalmtpscalarprefill_2;
#[path = "impl_originalmtpscalarprefill/impl_originalmtpscalarprefill_3.rs"]
mod impl_originalmtpscalarprefill_3;
#[path = "impl_originalmtpscalarprefill/impl_originalmtpscalarprefill_5.rs"]
mod impl_originalmtpscalarprefill_5;
#[path = "impl_originalmtpscalarprefill/kernel_commands.rs"]
mod kernel_commands;
#[path = "impl_originalmtpscalarprefill/record_operands.rs"]
mod record_operands;
#[allow(unused_imports)]
use record_operands::{
    Cap, ExternalOwners, GrRows, GroupIo, GroupSpan, PagePublication, ScalarCall, ScalarGroupSources, ScalarOperands,
    ScalarStaged,
};
