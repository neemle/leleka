//! Binding of the pinned model files to the engine: the KAR expert source and its levels, the Qwen4Exp input
//! binding (weights read from the verified artifact) and the KAR PLE source.

pub(crate) mod expert_weights;
pub(crate) mod kar_expert_source;
pub(crate) mod kar_levels;
pub(crate) mod kar_ple_source;
pub(crate) mod weight_binding;

#[cfg(test)]
#[path = "../../tests/stra161_reference.rs"]
pub(crate) mod input_reference;
