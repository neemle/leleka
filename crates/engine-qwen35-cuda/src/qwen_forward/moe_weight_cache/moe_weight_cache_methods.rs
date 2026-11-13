//! Groups the submodules `moe_cache_close_owners`, `moe_cache_compose_shared_and_mtp`, `moe_cache_lru_updates` and 7...
//! Split out of `moe_weight_cache` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "moe_weight_cache_methods/moe_cache_close_owners.rs"]
mod moe_cache_close_owners;
#[path = "moe_weight_cache_methods/moe_cache_compose_shared_and_mtp.rs"]
mod moe_cache_compose_shared_and_mtp;
#[path = "moe_weight_cache_methods/moe_cache_lru_updates.rs"]
mod moe_cache_lru_updates;
#[path = "moe_weight_cache_methods/moe_cache_main_entry_routed_source.rs"]
mod moe_cache_main_entry_routed_source;
#[path = "moe_weight_cache_methods/moe_cache_matrix_and_mtp_lookup.rs"]
mod moe_cache_matrix_and_mtp_lookup;
#[path = "moe_weight_cache_methods/moe_cache_mmq_chunk_admission.rs"]
mod moe_cache_mmq_chunk_admission;
#[path = "moe_weight_cache_methods/moe_cache_mmq_constructors.rs"]
mod moe_cache_mmq_constructors;
#[path = "moe_weight_cache_methods/moe_cache_shared_tail_constructors.rs"]
mod moe_cache_shared_tail_constructors;
#[path = "moe_weight_cache_methods/moe_cache_triplet_plan_upload.rs"]
mod moe_cache_triplet_plan_upload;
#[path = "moe_weight_cache_methods/moe_cache_validate_prepare_step.rs"]
mod moe_cache_validate_prepare_step;
