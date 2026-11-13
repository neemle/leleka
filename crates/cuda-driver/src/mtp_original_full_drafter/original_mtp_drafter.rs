//! Moved out of the parent module by STRA-338: impl OriginalMtpDrafter.

#[allow(unused_imports)]
use super::*;

#[path = "original_mtp_drafter/original_mtp_drafter_chain_gate.rs"]
mod original_mtp_drafter_chain_gate;
#[path = "original_mtp_drafter/original_mtp_drafter_finish_chain.rs"]
mod original_mtp_drafter_finish_chain;
#[path = "original_mtp_drafter/original_mtp_drafter_pipelined_chain.rs"]
mod original_mtp_drafter_pipelined_chain;
#[path = "original_mtp_drafter/original_mtp_drafter_keep_bank.rs"]
mod original_mtp_drafter_keep_bank;
#[path = "original_mtp_drafter/original_mtp_drafter_launch_rounds.rs"]
mod original_mtp_drafter_launch_rounds;
#[path = "original_mtp_drafter/original_mtp_drafter_new_draft.rs"]
mod original_mtp_drafter_new_draft;
