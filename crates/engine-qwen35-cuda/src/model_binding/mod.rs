//! Binding of the pinned model files to the engine: the KAR expert source and its levels, the Qwen4Exp input
//! binding (weights read from the verified artifact) and the KAR PLE source.

pub(crate) mod kar_expert_source;
pub(crate) mod kar_levels;
pub(crate) mod qwen4exp_input;
pub(crate) mod qwen4exp_kar_ple;

#[cfg(test)]
#[path = "../../tests/stra161_reference.rs"]
pub(crate) mod input_reference;
