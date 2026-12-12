//! How large the routed-expert bank of a model is, read from the header of its shard 0: what the host RAM plan
//! reserves for the bank before a single model byte is loaded.

use crate::gguf::{self, TensorInfo};
use std::{collections::HashMap, path::Path};

/// The routed-expert tensors of one trunk block.
const EXPERT_TENSORS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

/// Bytes of the expert bank a load takes from the shard 0 at `shard0`: the gate, up and down routed-expert tensors of
/// its `trunk_layers` trunk blocks (a file may hold more blocks than the bank does). `None`: the header cannot be read
/// or a tensor of a trunk block is missing; the load refuses such a file on its own.
pub fn routed_expert_bytes(shard0: &Path, trunk_layers: u32) -> Option<u64> {
    let index = gguf::tensor_index(shard0).ok()?;
    trunk_expert_bytes(&index.tensors, trunk_layers)
}

fn trunk_expert_bytes(tensors: &[TensorInfo], trunk_layers: u32) -> Option<u64> {
    let sizes: HashMap<&str, u64> = tensors.iter().map(|tensor| (tensor.name.as_str(), tensor.bytes)).collect();
    (0..trunk_layers)
        .flat_map(|layer| EXPERT_TENSORS.map(|tensor| format!("blk.{layer}.{tensor}")))
        .try_fold(0u64, |sum, name| sum.checked_add(*sizes.get(name.as_str())?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, bytes: u64) -> TensorInfo {
        TensorInfo { name: name.to_owned(), dimensions: Vec::new(), kind: 0, offset: 0, bytes }
    }

    fn block(layer: u32, each: u64) -> Vec<TensorInfo> {
        EXPERT_TENSORS.iter().map(|name| tensor(&format!("blk.{layer}.{name}"), each)).collect()
    }

    #[test]
    fn the_bank_is_the_expert_tensors_of_the_trunk_blocks_only() {
        let mut tensors: Vec<TensorInfo> =
            [(0, 10), (1, 100), (2, 1000)].into_iter().flat_map(|(layer, each)| block(layer, each)).collect();
        tensors.push(tensor("blk.0.ffn_gate_inp.weight", 7));
        tensors.push(tensor("token_embd.weight", 9));
        assert_eq!(trunk_expert_bytes(&tensors, 2), Some(330));
    }

    #[test]
    fn a_missing_trunk_tensor_gives_no_figure() {
        assert_eq!(trunk_expert_bytes(&block(0, 10), 2), None);
    }

    #[test]
    fn an_unreadable_header_gives_no_figure() {
        assert_eq!(routed_expert_bytes(Path::new("no-such-shard.gguf"), 40), None);
    }
}
