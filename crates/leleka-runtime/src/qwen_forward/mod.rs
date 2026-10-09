//! Physical Qwen stage registry. Declaring a stage does not implement it.
//! The shared contract and explicit incomplete shells arrive in phase B.

pub(crate) mod contract;
pub(crate) mod executor;
pub(crate) mod gdn;
pub(crate) mod gr;
pub(crate) mod input;
pub(crate) mod kar_ple_cache;
pub(crate) mod moe_expert;
pub(crate) mod moe_route;
pub(crate) mod output;
pub(crate) mod qsa_attention;
pub(crate) mod qsa_index;
pub(crate) mod session;
