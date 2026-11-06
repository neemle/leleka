//! `tools/mtp_rt.py`: the MTP draft layer's runtime files from the packed MTP GGUF (`mtp-q2_0.gguf`).
//!
//! * `experts.bin`: every routed expert in the engine's blob layout (`include/strata/kernels/cpu/expert.hpp`):
//!   gate/up rows interleaved (2r = gate r, 2r+1 = up r), then down rows; the Q2_0 codes in one plane and the fp16
//!   scales in another. A lossless relayout of the GGUF's Q2_0 blocks.
//! * `dense.bin`: every other tensor: the large projections quantized to Q8_0 (the reference rounding the Python
//!   tool spells with numpy float32), the hyper-connection and router weights kept BF16, RMSNorm weights as F32 with
//!   the Gemma "+1" applied. Each tensor starts on a 256-byte boundary.
//! * `dense.txt`: `name kind rows cols offset bytes` per tensor.
use std::{
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::Path,
};

use leleka_model_format::gguf::{self, TensorIndex, TensorInfo};

use crate::{Result, half::f32_to_f16_bits};

pub const H: usize = 2560;
pub const FF: usize = 640;
pub const NE: usize = 512;
const Q2_0: u32 = 42;
const Q2_BLOCK: usize = 18;

const GATE_UP: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
const DOWN: &str = "mtp.layers.0.mlp.experts.down_proj";

const Q8: &[&str] = &[
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.indexer.index_qk_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
];

#[derive(Clone, Copy)]
pub struct Geometry {
    pub h: usize,
    pub ff: usize,
    pub n_expert: usize,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            h: H,
            ff: FF,
            n_expert: NE,
        }
    }
}

impl Geometry {
    /// Bytes of one expert blob: three `h x ff` Q2_0 matrices.
    pub fn blob(&self) -> usize {
        3 * (self.h * self.ff * Q2_BLOCK / 64)
    }
}

/// `ggml quantize_row_q8_0_ref` as `mtp_rt.q8_0` writes it in numpy float32: 32-value blocks, fp16 `d = amax / 127`,
/// `q = sign(v) * floor(|v| + 0.5)` for `v = x / d`.
pub fn q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.as_chunks::<32>().0 {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0f32;
        let inverse = if d > 0.0 { 1.0f32 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        for x in block {
            let v = *x * inverse;
            let rounded = if v == 0.0 {
                0.0
            } else {
                v.signum() * (v.abs() + 0.5f32).floor()
            };
            out.push(rounded as i8 as u8);
        }
    }
    out
}

/// One expert: `gu` is `2 * ff` Q2_0 rows of `h / 64 * 18` bytes (gate rows first, then up rows); `dn` is `h` rows of
/// `ff / 64 * 18` bytes.
fn blob_of(gu: &[u8], dn: &[u8], g: &Geometry) -> Vec<u8> {
    let mut out = Vec::with_capacity(g.blob());
    push_gate_up(&mut out, gu, g, 2..Q2_BLOCK);
    push_down(&mut out, dn, g, 2..Q2_BLOCK);
    push_gate_up(&mut out, gu, g, 0..2);
    push_down(&mut out, dn, g, 0..2);
    debug_assert_eq!(out.len(), g.blob());
    out
}

/// The `part` bytes of every block of the interleaved gate/up rows.
fn push_gate_up(out: &mut Vec<u8>, gu: &[u8], g: &Geometry, part: Range<usize>) {
    let gu_blocks = g.h / 64;
    // inter[2r] = gate r, inter[2r + 1] = up r
    let row = |r: usize| -> &[u8] {
        let source = if r.is_multiple_of(2) {
            r / 2
        } else {
            g.ff + r / 2
        };
        &gu[source * gu_blocks * Q2_BLOCK..(source + 1) * gu_blocks * Q2_BLOCK]
    };
    for r in 0..2 * g.ff {
        for b in 0..gu_blocks {
            out.extend_from_slice(&row(r)[b * Q2_BLOCK + part.start..b * Q2_BLOCK + part.end]);
        }
    }
}

/// The `part` bytes of every block of the down rows.
fn push_down(out: &mut Vec<u8>, dn: &[u8], g: &Geometry, part: Range<usize>) {
    let dn_blocks = g.ff / 64;
    for block in dn.as_chunks::<Q2_BLOCK>().0.iter().take(g.h * dn_blocks) {
        out.extend_from_slice(&block[part.clone()]);
    }
}

fn read_at(file: &mut File, at: u64, length: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; length];
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// The gate/up and down expert tensors, checked against the geometry.
fn expert_tensors<'a>(
    index: &'a TensorIndex,
    gguf_path: &Path,
    g: &Geometry,
) -> Result<(&'a TensorInfo, &'a TensorInfo)> {
    let find = |name: &str| {
        index
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| format!("{name} is not in {}", gguf_path.display()))
    };
    let (gu, dn) = (find(GATE_UP)?, find(DOWN)?);
    let (ne, h, ff) = (g.n_expert as u64, g.h as u64, g.ff as u64);
    if gu.kind != Q2_0
        || dn.kind != Q2_0
        || gu.dimensions != [h, 2 * ff, ne]
        || dn.dimensions != [ff, h, ne]
    {
        return Err(format!(
            "unexpected expert tensors: {:?} kind {} / {:?} kind {}",
            gu.dimensions, gu.kind, dn.dimensions, dn.kind
        )
        .into());
    }
    Ok((gu, dn))
}

fn write_experts(
    file: &mut File,
    start: u64,
    tensors: (&TensorInfo, &TensorInfo),
    out: &Path,
    g: &Geometry,
) -> Result<()> {
    let (gu, dn) = tensors;
    let gu_bytes = 2 * g.ff * (g.h / 64) * Q2_BLOCK;
    let dn_bytes = g.h * (g.ff / 64) * Q2_BLOCK;
    let mut experts = BufWriter::with_capacity(8 << 20, File::create(out.join("experts.bin"))?);
    for e in 0..g.n_expert {
        let gu_e = read_at(file, start + gu.offset + (e * gu_bytes) as u64, gu_bytes)?;
        let dn_e = read_at(file, start + dn.offset + (e * dn_bytes) as u64, dn_bytes)?;
        experts.write_all(&blob_of(&gu_e, &dn_e, g))?;
    }
    experts.flush()?;
    experts
        .into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()?;
    Ok(())
}

/// One dense tensor as written to `dense.bin`: bytes, kind name, rows, columns.
type DenseEntry = (Vec<u8>, &'static str, usize, usize);

fn dense_entry(tensor: &TensorInfo, short: &str, data: Vec<u8>) -> Result<DenseEntry> {
    match tensor.kind {
        0 => Ok(norm_entry(&data)),
        30 => bf16_entry(tensor, short, data),
        other => Err(format!("{}: type {other} is neither F32 nor BF16", tensor.name).into()),
    }
}

fn norm_entry(data: &[u8]) -> DenseEntry {
    // F32 norm weights: raw GemmaRMSNorm w -> 1 + w
    let values: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b) + 1.0)
        .collect();
    let n = values.len();
    (values.iter().flat_map(|v| v.to_le_bytes()).collect(), "f32", 1, n)
}

fn bf16_entry(tensor: &TensorInfo, short: &str, data: Vec<u8>) -> Result<DenseEntry> {
    // numpy shape is the GGUF dims reversed; the tool reshapes to (shape[0], -1)
    let rows = *tensor
        .dimensions
        .last()
        .ok_or("tensor without dimensions")? as usize;
    let cols = data.len() / 2 / rows;
    if !Q8.contains(&short) {
        return Ok((data, "bf16", rows, cols));
    }
    let f32s: Vec<f32> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect();
    if !f32s.len().is_multiple_of(32) {
        return Err(format!("{short}: not a whole number of Q8_0 blocks").into());
    }
    Ok((q8_0(&f32s), "q8_0", rows, cols))
}

/// Appends `raw` to `dense.bin` on a 256-byte boundary; returns the offset it starts at and the new end.
fn append_aligned(dense: &mut impl Write, offset: usize, raw: &[u8]) -> Result<(usize, usize)> {
    let pad = (256 - offset % 256) % 256;
    dense.write_all(&vec![0u8; pad])?;
    dense.write_all(raw)?;
    Ok((offset + pad, offset + pad + raw.len()))
}

/// Appends one dense tensor to `dense.bin`; returns its `dense.txt` line.
fn write_dense_tensor(
    file: &mut File,
    dense: &mut impl Write,
    tensor: &TensorInfo,
    start: u64,
    offset: &mut usize,
) -> Result<String> {
    let short = tensor.name.strip_prefix("mtp.").unwrap_or(&tensor.name);
    let short = short.strip_prefix("layers.0.").unwrap_or(short);
    let data = read_at(file, start + tensor.offset, tensor.bytes as usize)?;
    let (raw, kind, rows, cols) = dense_entry(tensor, short, data)?;
    let (at, end) = append_aligned(dense, *offset, &raw)?;
    *offset = end;
    Ok(format!("{short} {kind} {rows} {cols} {at} {}", raw.len()))
}

/// Writes `dense.bin` and `dense.txt`; returns the `dense.txt` lines and the size of `dense.bin`.
fn write_dense(file: &mut File, index: &TensorIndex, out: &Path) -> Result<(Vec<String>, usize)> {
    let mut lines = Vec::new();
    let mut offset = 0usize;
    let mut dense = BufWriter::new(File::create(out.join("dense.bin"))?);
    for tensor in &index.tensors {
        if tensor.name.contains("experts.") {
            continue;
        }
        let start = index.summary.data_start;
        lines.push(write_dense_tensor(file, &mut dense, tensor, start, &mut offset)?);
    }
    dense.flush()?;
    dense.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    std::fs::write(out.join("dense.txt"), lines.join("\n") + "\n")?;
    Ok((lines, offset))
}

pub fn run(gguf_path: &Path, out: &Path, g: &Geometry) -> Result<String> {
    std::fs::create_dir_all(out)?;
    let index = gguf::tensor_index(gguf_path)?;
    let mut file = File::open(gguf_path)?;
    let tensors = expert_tensors(&index, gguf_path, g)?;
    write_experts(&mut file, index.summary.data_start, tensors, out, g)?;
    let (lines, offset) = write_dense(&mut file, &index, out)?;
    let mut report = format!(
        "experts.bin {} B, dense.bin {offset} B, {} tensors -> {}\n",
        g.n_expert * g.blob(),
        lines.len(),
        out.display()
    );
    for line in &lines {
        report += &format!("  {line}\n");
    }
    Ok(report)
}
