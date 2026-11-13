//! Groups the submodules `mtp_original_int8_attend_split_k`, `mtp_original_int8_kv_only_replay`, `mtp_original_int8_...
//! Split out of `original_int8` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "mtp_original_int8_methods/mtp_original_int8_attend_split_k.rs"]
mod mtp_original_int8_attend_split_k;
#[path = "mtp_original_int8_methods/mtp_original_int8_kv_only_replay.rs"]
mod mtp_original_int8_kv_only_replay;
#[path = "mtp_original_int8_methods/mtp_original_int8_restore.rs"]
mod mtp_original_int8_restore;
#[path = "mtp_original_int8_methods/mtp_original_int8_ring_bring_up.rs"]
mod mtp_original_int8_ring_bring_up;
#[path = "mtp_original_int8_methods/mtp_original_int8_validate_execute.rs"]
mod mtp_original_int8_validate_execute;
