//! Planning the archive records of every tensor of a sharded GGUF source, with the hashes of split parts.

use std::{collections::HashSet, fs::File, path::Path};

use sha2::{Digest, Sha256};

use super::{Layout, PLE_TENSOR_NAME, PartIdentity, layout_with_limit};
use crate::{derived_mixed, gguf, gguf_f32_stream};

/// The walk over the shards: the records planned so far and what the next tensor must be.
pub(super) struct Planner<'a> {
    identity: &'a derived_mixed::ShardedIdentity,
    max_part_elements: u64,
    ple_part_elements: Option<u64>,
    result: Vec<Vec<PartIdentity>>,
    names: HashSet<String>,
    number: usize,
    saw_ple: bool,
}

/// The hashes a split tensor's parts add up to.
struct ParentHashes {
    source: Sha256,
    f32: Sha256,
}

impl ParentHashes {
    fn new() -> Self {
        Self {
            source: Sha256::new(),
            f32: Sha256::new(),
        }
    }

    fn matches(self, original: &derived_mixed::TensorIdentity) -> bool {
        self.source.finalize().as_slice() == original.source_sha256
            && self.f32.finalize().as_slice() == original.f32_sha256
    }
}

impl<'a> Planner<'a> {
    pub(super) fn new(
        identity: &'a derived_mixed::ShardedIdentity,
        max_part_elements: u64,
        ple_part_elements: Option<u64>,
    ) -> Self {
        Self {
            identity,
            max_part_elements,
            ple_part_elements,
            result: Vec::with_capacity(identity.tensors.len()),
            names: HashSet::new(),
            number: 0,
            saw_ple: false,
        }
    }

    pub(super) fn plan_shard(
        &mut self,
        source_dir: &Path,
        shard: &derived_mixed::ShardIdentity,
    ) -> Result<(), String> {
        let path = source_dir.join(&shard.name);
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        if index.tensors.len() != shard.tensor_count {
            return Err("GGUF shard changed during KAR part planning".into());
        }
        let mut source = File::open(&path).map_err(|error| error.to_string())?;
        for tensor in &index.tensors {
            self.plan_tensor(&index, tensor, &mut source)?;
        }
        Ok(())
    }

    /// The records of every tensor were planned and the policy found what it asked for.
    pub(super) fn finish(self) -> Result<Vec<Vec<PartIdentity>>, String> {
        if self.number != self.identity.tensors.len() {
            return Err("GGUF tensor count differs from virtual source".into());
        }
        if self.ple_part_elements.is_some() && !self.saw_ple {
            return Err("PLE partition policy requires per_layer_token_embd.weight".into());
        }
        Ok(self.result)
    }

    fn plan_tensor(
        &mut self,
        index: &gguf::TensorIndex,
        tensor: &gguf::TensorInfo,
        source: &mut File,
    ) -> Result<(), String> {
        let identity = self.identity;
        let original = identity
            .tensors
            .get(self.number)
            .ok_or("GGUF tensor count differs from virtual source")?;
        if original.name != tensor.name || original.source_kind != tensor.kind {
            return Err("GGUF tensor differs from virtual source".into());
        }
        let layouts = self.tensor_layouts(tensor, original.derived_offset)?;
        let parts = self.plan_parts(index, tensor, layouts, source)?;
        self.result.push(parts);
        self.number += 1;
        Ok(())
    }

    /// The identities of one tensor's parts; split tensors are re-read and their hashes must add up.
    /// The tensor's identity in the virtual source is the one `plan_tensor` already matched at `self.number`.
    fn plan_parts(
        &mut self,
        index: &gguf::TensorIndex,
        tensor: &gguf::TensorInfo,
        layouts: Vec<Layout>,
        source: &mut File,
    ) -> Result<Vec<PartIdentity>, String> {
        let original = &self.identity.tensors[self.number];
        let split = layouts.len() > 1;
        let mut parent = ParentHashes::new();
        let mut parts = Vec::with_capacity(layouts.len());
        for part in layouts {
            if !self.names.insert(part.name.clone()) {
                return Err(format!("duplicate KAR part name: {}", part.name));
            }
            let hashes = if split {
                part_hashes(source, index, tensor, &part, &mut parent)?
            } else {
                (original.source_sha256, original.f32_sha256)
            };
            parts.push(part_identity(tensor, part, hashes));
        }
        if split && !parent.matches(original) {
            return Err(format!(
                "{}: KAR part hashes differ from source",
                tensor.name
            ));
        }
        Ok(parts)
    }

    /// The layouts under the part limit that applies to this tensor (the PLE tensor may have its own).
    fn tensor_layouts(
        &mut self,
        tensor: &gguf::TensorInfo,
        derived_offset: u64,
    ) -> Result<Vec<Layout>, String> {
        let part_limit = if tensor.name == PLE_TENSOR_NAME {
            self.saw_ple = true;
            self.ple_part_elements.unwrap_or(self.max_part_elements)
        } else {
            self.max_part_elements
        };
        let layouts = layout_with_limit(tensor, derived_offset, part_limit)?;
        if tensor.name == PLE_TENSOR_NAME && self.ple_part_elements.is_some() && layouts.len() < 2 {
            return Err("PLE part limit must split the PLE tensor".into());
        }
        Ok(layouts)
    }
}

/// Re-read one part of a split tensor: its source and F32 hashes, also fed into the parent's.
fn part_hashes(
    source: &mut File,
    index: &gguf::TensorIndex,
    tensor: &gguf::TensorInfo,
    part: &Layout,
    parent: &mut ParentHashes,
) -> Result<([u8; 32], [u8; 32]), String> {
    let absolute = part_offset(index, tensor, part)?;
    let mut source_hash = Sha256::new();
    let mut f32_hash = Sha256::new();
    let count = gguf_f32_stream::visit(
        source,
        absolute,
        tensor.kind,
        part.source_bytes,
        |raw, f32_bytes| {
            source_hash.update(raw);
            f32_hash.update(f32_bytes);
            parent.source.update(raw);
            parent.f32.update(f32_bytes);
            Ok(())
        },
    )?;
    if count != part.derived_bytes {
        return Err("GGUF part derived byte count mismatch".into());
    }
    Ok((source_hash.finalize().into(), f32_hash.finalize().into()))
}

fn part_offset(
    index: &gguf::TensorIndex,
    tensor: &gguf::TensorInfo,
    part: &Layout,
) -> Result<u64, String> {
    index
        .summary
        .data_start
        .checked_add(tensor.offset)
        .and_then(|n| n.checked_add(part.source_byte_offset))
        .ok_or_else(|| "GGUF part offset overflow".into())
}

fn part_identity(
    tensor: &gguf::TensorInfo,
    part: Layout,
    hashes: ([u8; 32], [u8; 32]),
) -> PartIdentity {
    PartIdentity {
        name: part.name,
        parent_name: tensor.name.clone(),
        parent_dimensions: tensor.dimensions.clone(),
        dimensions: part.dimensions,
        source_kind: tensor.kind,
        source_byte_offset: part.source_byte_offset,
        source_bytes: part.source_bytes,
        source_sha256: hashes.0,
        derived_offset: part.derived_offset,
        derived_bytes: part.derived_bytes,
        f32_sha256: hashes.1,
    }
}
