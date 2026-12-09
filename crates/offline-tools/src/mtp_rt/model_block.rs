//! Builds the runtime draft pack from the draft block a model file stores after its trunk. The source matrices are
//! Q4_K, which no draft kernel reads: they are decoded once here and stored in the forms the kernels do read (Q8_0
//! projections, BF16 hyper-connection, router and gate weights, F32 norms, Q2_0 routed experts). The pack is the only
//! form of these weights the engine loads.

mod q2_0_encode;
mod source;

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use leleka_model_profile::{DraftKind, DraftShape, DraftTensor, KERNEL_SETS};

use super::{Geometry, append_aligned, blob_of, q8_0};
use crate::{Result, half::f32_to_bf16_bits};
use source::{DraftBlock, Slice};

/// Writes `dense.txt`, `dense.bin` and `experts.bin` into `out` from the model shard `gguf_path` that holds the draft
/// block.
pub fn run(gguf_path: &Path, out: &Path) -> Result<String> {
    let mut block = DraftBlock::open(gguf_path)?;
    let shape = shape_of(&block)?;
    std::fs::create_dir_all(out)?;
    let dense = write_dense(&mut block, &shape, out)?;
    write_experts(&mut block, &shape, out)?;
    Ok(format!(
        "experts.bin {} B, dense.bin {dense} B, {} tensors -> {}\n",
        shape.expert_bank_bytes(),
        shape.dense_tensors(false).len(),
        out.display()
    ))
}

/// The compiled model shape whose hidden width and expert count the block has.
fn shape_of(block: &DraftBlock) -> Result<DraftShape> {
    let router = block.dimensions("ffn_gate_inp.weight")?;
    KERNEL_SETS
        .iter()
        .map(|set| DraftShape::of(&set.geometry))
        .find(|shape| router == [shape.n as u64, shape.experts as u64])
        .ok_or_else(|| format!("draft router {router:?} matches no compiled model shape").into())
}

/// The pack tensors that are a whole tensor of the model block, as (pack name, model name).
const WHOLE: [(&str, &str); 16] = [
    ("pre_fc_norm_embedding.weight", "nextn.enorm.weight"),
    ("pre_fc_norm_hidden.weight", "nextn.hnorm.weight"),
    ("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight"),
    ("hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight"),
    ("hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"),
    ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"),
    ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
    ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
];

/// Where the values of one pack tensor come from, in the model's own names.
fn source_of(name: &str, shape: &DraftShape) -> Result<Slice> {
    if let Some(&(_, tensor)) = WHOLE.iter().find(|(pack, _)| *pack == name) {
        return Ok(Slice::whole(tensor));
    }
    match name {
        "fc_embedding.weight" => Ok(Slice::columns("nextn.eh_proj.weight", 0, shape.n)),
        "fc_hidden.weight" => Ok(Slice::columns("nextn.eh_proj.weight", shape.n, shape.n)),
        _ => hyper_connection_source(name, shape),
    }
}

/// The two layer hyper-connections: the file stores the down rows and the inject rows as one matrix.
fn hyper_connection_source(name: &str, shape: &DraftShape) -> Result<Slice> {
    let (block, part) = name.split_once('.').ok_or_else(|| format!("{name}: no source in the model block"))?;
    let (norm, down_inject, up) = match block {
        "attn_hyper_connection" => ("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight"),
        "mlp_hyper_connection" => ("hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight"),
        _ => return Err(format!("{name}: no source in the model block").into()),
    };
    match part {
        "hc_norm.weight" => Ok(Slice::whole(norm)),
        "input_mix_weight_down.weight" => Ok(Slice::rows(down_inject, 0, shape.hc_lr)),
        "block_inject_weight.weight" => Ok(Slice::rows(down_inject, shape.hc_lr, shape.hc)),
        "input_mix_weight_up.weight" => Ok(Slice::whole(up)),
        _ => Err(format!("{name}: no source in the model block").into()),
    }
}

/// The values of a dense tensor in the form its kind stores.
fn encode(kind: DraftKind, values: &[f32]) -> Vec<u8> {
    match kind {
        DraftKind::Q8_0 => q8_0(values),
        DraftKind::Bf16 => values.iter().flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes()).collect(),
        DraftKind::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// One tensor of `dense.bin`: read, checked against the pack shape, encoded.
fn dense_bytes_of(block: &mut DraftBlock, tensor: &DraftTensor, shape: &DraftShape) -> Result<Vec<u8>> {
    let values = block.values(&source_of(tensor.name, shape)?)?;
    if values.len() != tensor.rows * tensor.columns || !values.iter().all(|v| v.is_finite()) {
        return Err(format!("{}: {} values for {}x{}", tensor.name, values.len(), tensor.rows, tensor.columns).into());
    }
    // The norm weights of a model file already carry the Gemma "+1": they are stored as they are.
    Ok(encode(tensor.kind, &values))
}

/// Flushes a finished pack file to disk.
fn sync(file: BufWriter<File>) -> Result<()> {
    file.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(())
}

/// Appends one tensor at its place in the layout; returns its index line and the end of the file.
fn append_tensor(dense: &mut BufWriter<File>, end: usize, tensor: &DraftTensor, raw: &[u8]) -> Result<(String, usize)> {
    let (at, next) = append_aligned(dense, end, raw)?;
    if at != tensor.offset || raw.len() != tensor.bytes() {
        return Err(format!("{}: written at {at}, the layout says {}", tensor.name, tensor.offset).into());
    }
    let (name, kind) = (tensor.name, tensor.kind.name());
    Ok((format!("{name} {kind} {} {} {at} {}\n", tensor.rows, tensor.columns, raw.len()), next))
}

/// Writes `dense.bin` and `dense.txt`; returns the size of `dense.bin`.
fn write_dense(block: &mut DraftBlock, shape: &DraftShape, out: &Path) -> Result<usize> {
    let mut dense = BufWriter::new(File::create(out.join("dense.bin"))?);
    let mut index = String::new();
    let mut end = 0usize;
    for tensor in shape.dense_tensors(false) {
        let raw = dense_bytes_of(block, &tensor, shape)?;
        let (line, next) = append_tensor(&mut dense, end, &tensor, &raw)?;
        index += &line;
        end = next;
    }
    sync(dense)?;
    std::fs::write(out.join("dense.txt"), index)?;
    Ok(end)
}

/// The blob of one routed expert, re-encoded as Q2_0.
fn expert_blob(block: &mut DraftBlock, shape: &DraftShape, expert: usize) -> Result<Vec<u8>> {
    let mut gate_up = block.expert_values("ffn_gate_exps.weight", expert)?;
    gate_up.extend(block.expert_values("ffn_up_exps.weight", expert)?);
    let down = block.expert_values("ffn_down_exps.weight", expert)?;
    if gate_up.len() != 2 * shape.ff * shape.n || down.len() != shape.n * shape.ff {
        return Err(format!("expert {expert}: unexpected matrix sizes").into());
    }
    let geometry = Geometry { h: shape.n, ff: shape.ff, n_expert: shape.experts };
    Ok(blob_of(&q2_0_encode::encode(&gate_up)?, &q2_0_encode::encode(&down)?, &geometry))
}

/// Writes `experts.bin`: every routed expert in the blob layout of the draft kernel.
fn write_experts(block: &mut DraftBlock, shape: &DraftShape, out: &Path) -> Result<()> {
    let mut experts = BufWriter::with_capacity(8 << 20, File::create(out.join("experts.bin"))?);
    for expert in 0..shape.experts {
        experts.write_all(&expert_blob(block, shape, expert)?)?;
    }
    sync(experts)
}

#[cfg(test)]
mod tests;
