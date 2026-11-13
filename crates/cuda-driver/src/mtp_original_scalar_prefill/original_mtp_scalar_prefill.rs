//! Groups the submodules `call_admission`, `group_capture`, `group_loop` and 5 more.
//! Split out of `scalar` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "original_mtp_scalar_prefill/call_admission.rs"]
mod call_admission;
#[path = "original_mtp_scalar_prefill/group_capture.rs"]
mod group_capture;
#[path = "original_mtp_scalar_prefill/group_loop.rs"]
mod group_loop;
#[path = "original_mtp_scalar_prefill/kernel_commands.rs"]
mod kernel_commands;
#[path = "original_mtp_scalar_prefill/original_mtp_scalar_prefill_admit_new.rs"]
mod original_mtp_scalar_prefill_admit_new;
#[path = "original_mtp_scalar_prefill/original_mtp_scalar_prefill_close.rs"]
mod original_mtp_scalar_prefill_close;
#[path = "original_mtp_scalar_prefill/original_mtp_scalar_prefill_record_gr.rs"]
mod original_mtp_scalar_prefill_record_gr;
#[path = "original_mtp_scalar_prefill/record_operands.rs"]
mod record_operands;
#[allow(unused_imports)]
use record_operands::{
    Cap, ExternalOwners, GrRows, GroupIo, GroupSpan, PagePublication, ScalarCall, ScalarGroupSources, ScalarOperands,
    ScalarStaged,
};
