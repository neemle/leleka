//! Tensor inventory and bytes-per-token budget of a mixture-of-experts decoder model.
//!
//! Decode speed on a memory-bound CPU is set by how many bytes one generated token must read. This
//! module classifies the tensors of a llama.cpp-style GGUF (names such as `blk.N.ffn_up_exps.weight`),
//! and computes, from the real tensor types and sizes in the file, which bytes one token touches:
//! every attention, router and norm tensor in full, only `expert_used_count / expert_count` of each
//! expert tensor, one row of the token embedding, and the output head in full.
//!
//! The classification is by tensor name and is checked against the shapes; anything it cannot place
//! is reported as `Other` and counted in full (the conservative direction), never silently dropped.

use crate::{Gguf, TensorInfo, TensorType};
use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Group {
    Experts,
    Attention,
    Router,
    Embedding,
    Output,
    Norm,
    Other,
}

impl Group {
    pub const ALL: [Group; 7] = [
        Group::Experts,
        Group::Attention,
        Group::Router,
        Group::Embedding,
        Group::Output,
        Group::Norm,
        Group::Other,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Experts => "experts",
            Self::Attention => "attention",
            Self::Router => "router",
            Self::Embedding => "embedding",
            Self::Output => "output",
            Self::Norm => "norm",
            Self::Other => "other",
        }
    }
}

/// Place a tensor in a group from its llama.cpp-style name.
pub fn classify(name: &str) -> Group {
    if name.contains("_exps") {
        Group::Experts
    } else if name.starts_with("token_embd") {
        Group::Embedding
    } else if name.starts_with("output_norm")
        || name.contains("attn_norm")
        || name.contains("ffn_norm")
        || name.contains("post_attention_norm")
    {
        Group::Norm
    } else if name.starts_with("output") {
        Group::Output
    } else if name.contains("ffn_gate_inp") {
        Group::Router
    } else if name.contains("attn_") {
        Group::Attention
    } else {
        Group::Other
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroupTotals {
    pub tensors: u64,
    /// Bytes of the tensors on disk and in memory when resident.
    pub resident_bytes: u64,
    /// Bytes one decoded token must read from these tensors.
    pub per_token_bytes: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inventory {
    pub architecture: String,
    pub block_count: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub groups: BTreeMap<Group, GroupTotals>,
    /// Resident bytes by tensor type, to show which formats the kernels must read.
    pub bytes_by_type: BTreeMap<TensorType, u64>,
    pub resident_bytes: u64,
    pub per_token_bytes: f64,
    /// Things the reader could not verify or had to assume; empty when the model is fully understood.
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InventoryError {
    MissingArchitecture,
}

impl std::fmt::Display for InventoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingArchitecture => f.write_str("general.architecture is missing"),
        }
    }
}

impl std::error::Error for InventoryError {}

impl Inventory {
    pub fn build(gguf: &Gguf) -> Result<Self, InventoryError> {
        let architecture = gguf
            .get_str("general.architecture")
            .ok_or(InventoryError::MissingArchitecture)?
            .to_owned();
        let block_count = gguf.get_u64(&format!("{architecture}.block_count"));
        let expert_count = gguf.get_u64(&format!("{architecture}.expert_count"));
        let expert_used_count = gguf.get_u64(&format!("{architecture}.expert_used_count"));
        let mut notes = Vec::new();

        let (mut groups, bytes_by_type) = totals_by_group(gguf, expert_count, expert_used_count, &mut notes);
        note_head_and_experts(gguf, &architecture, expert_count, &mut groups, &mut notes);
        let resident_bytes = groups.values().map(|g| g.resident_bytes).sum();
        let per_token_bytes = groups.values().map(|g| g.per_token_bytes).sum();
        Ok(Self {
            architecture,
            block_count,
            expert_count,
            expert_used_count,
            groups,
            bytes_by_type,
            resident_bytes,
            per_token_bytes,
            notes,
        })
    }

    /// Decode speed ceiling in tokens per second if every per-token byte streams at `gb_per_second`.
    pub fn ceiling_tokens_per_second(&self, gb_per_second: f64) -> f64 {
        gb_per_second * 1e9 / self.per_token_bytes
    }

    /// The object head: identity, counts and totals; leaves `"groups":{` open.
    fn write_json_head(&self, s: &mut String) {
        let opt = |v: Option<u64>| v.map_or("null".to_string(), |x| x.to_string());
        let _ = write!(
            s,
            concat!(
                "{{\"architecture\":{},\"block_count\":{},\"expert_count\":{},",
                "\"expert_used_count\":{},\"resident_bytes\":{},\"per_token_bytes\":{:.0},",
                "\"groups\":{{"
            ),
            json_str(&self.architecture),
            opt(self.block_count),
            opt(self.expert_count),
            opt(self.expert_used_count),
            self.resident_bytes,
            self.per_token_bytes
        );
    }

    /// The per-group totals, in the fixed group order.
    fn write_json_groups(&self, s: &mut String) {
        for (i, group) in Group::ALL.iter().enumerate() {
            let g = self.groups.get(group).cloned().unwrap_or_default();
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "\"{}\":{{\"tensors\":{},\"resident_bytes\":{},\"per_token_bytes\":{:.0}}}",
                group.name(),
                g.tensors,
                g.resident_bytes,
                g.per_token_bytes
            );
        }
    }

    /// Machine-readable report (JSON), written by hand to keep the crate dependency free.
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        self.write_json_head(&mut s);
        self.write_json_groups(&mut s);
        s.push_str("},\"bytes_by_type\":{");
        for (i, (t, b)) in self.bytes_by_type.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "\"{}\":{}", t.name(), b);
        }
        s.push_str("},\"notes\":[");
        for (i, n) in self.notes.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&json_str(n));
        }
        s.push_str("]}");
        s
    }
}

type GroupMap = BTreeMap<Group, GroupTotals>;

/// Every tensor's resident and per-token bytes, summed per group and per tensor type.
fn totals_by_group(
    gguf: &Gguf,
    expert_count: Option<u64>,
    expert_used_count: Option<u64>,
    notes: &mut Vec<String>,
) -> (GroupMap, BTreeMap<TensorType, u64>) {
    let mut groups: GroupMap = BTreeMap::new();
    let mut bytes_by_type: BTreeMap<TensorType, u64> = BTreeMap::new();
    for t in &gguf.tensors {
        let group = classify(&t.name);
        let per_token = per_token_bytes(t, group, expert_count, expert_used_count, notes);
        let g = groups.entry(group).or_default();
        g.tensors += 1;
        g.resident_bytes += t.bytes;
        g.per_token_bytes += per_token;
        *bytes_by_type.entry(t.tensor_type).or_default() += t.bytes;
    }
    (groups, bytes_by_type)
}

/// The corrections after the per-tensor sums: a tied output head, and experts counted in full.
fn note_head_and_experts(
    gguf: &Gguf,
    architecture: &str,
    expert_count: Option<u64>,
    groups: &mut GroupMap,
    notes: &mut Vec<String>,
) {
    let has_output_head = gguf.tensors.iter().any(|t| t.name == "output.weight");
    if !has_output_head {
        count_tied_output_head(gguf, groups, notes);
    }
    if expert_count.is_none() && groups.contains_key(&Group::Experts) {
        notes.push(format!(
            "{architecture}.expert_count is missing: expert tensors are counted in full"
        ));
    }
}

/// Tied embeddings: the token embedding doubles as the output head and is read in full.
fn count_tied_output_head(gguf: &Gguf, groups: &mut GroupMap, notes: &mut Vec<String>) {
    let embedding = gguf.tensors.iter().find(|t| classify(&t.name) == Group::Embedding);
    if let Some(embedding) = embedding {
        let row = row_bytes(embedding);
        let g = groups.entry(Group::Output).or_default();
        g.per_token_bytes += embedding.bytes as f64 - row;
        notes.push(
            "no output.weight: the token embedding is used as the output head and is counted in full".into(),
        );
    }
}

fn json_str(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Bytes of one row of a 2-D tensor (the row selected by a token id in an embedding table).
fn row_bytes(t: &TensorInfo) -> f64 {
    let rows = t.dims.get(1).copied().unwrap_or(1).max(1);
    t.bytes as f64 / rows as f64
}

fn per_token_bytes(
    t: &TensorInfo,
    group: Group,
    expert_count: Option<u64>,
    used: Option<u64>,
    notes: &mut Vec<String>,
) -> f64 {
    match group {
        Group::Experts => {
            match (expert_count, used) {
                (Some(total), Some(used)) if total > 0 && used <= total => {
                    if t.dims.last() != Some(&total) {
                        notes.push(format!(
                            "{}: last dimension {:?} is not the expert count {total}; counted in full",
                            t.name,
                            t.dims.last()
                        ));
                        return t.bytes as f64;
                    }
                    t.bytes as f64 * used as f64 / total as f64
                }
                _ => t.bytes as f64,
            }
        }
        Group::Embedding => row_bytes(t),
        _ => t.bytes as f64,
    }
}
