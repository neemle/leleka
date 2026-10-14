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
    path::Path,
};

use leleka_model_format::gguf;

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
    let gu_blocks = g.h / 64;
    let dn_blocks = g.ff / 64;
    let gate_up_rows = 2 * g.ff;
    // inter[2r] = gate r, inter[2r + 1] = up r
    let row = |r: usize| -> &[u8] {
        let source = if r.is_multiple_of(2) {
            r / 2
        } else {
            g.ff + r / 2
        };
        &gu[source * gu_blocks * Q2_BLOCK..(source + 1) * gu_blocks * Q2_BLOCK]
    };
    let mut out = Vec::with_capacity(g.blob());
    for r in 0..gate_up_rows {
        for b in 0..gu_blocks {
            out.extend_from_slice(&row(r)[b * Q2_BLOCK + 2..(b + 1) * Q2_BLOCK]);
        }
    }
    for block in dn.as_chunks::<Q2_BLOCK>().0.iter().take(g.h * dn_blocks) {
        out.extend_from_slice(&block[2..]);
    }
    for r in 0..gate_up_rows {
        for b in 0..gu_blocks {
            out.extend_from_slice(&row(r)[b * Q2_BLOCK..b * Q2_BLOCK + 2]);
        }
    }
    for block in dn.as_chunks::<Q2_BLOCK>().0.iter().take(g.h * dn_blocks) {
        out.extend_from_slice(&block[..2]);
    }
    debug_assert_eq!(out.len(), g.blob());
    out
}

fn read_at(file: &mut File, at: u64, length: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; length];
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

pub fn run(gguf_path: &Path, out: &Path, g: &Geometry) -> Result<String> {
    std::fs::create_dir_all(out)?;
    let index = gguf::tensor_index(gguf_path)?;
    let mut file = File::open(gguf_path)?;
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
    let gu_bytes = 2 * g.ff * (g.h / 64) * Q2_BLOCK;
    let dn_bytes = g.h * (g.ff / 64) * Q2_BLOCK;
    let start = index.summary.data_start;
    let mut experts = BufWriter::with_capacity(8 << 20, File::create(out.join("experts.bin"))?);
    for e in 0..g.n_expert {
        let gu_e = read_at(
            &mut file,
            start + gu.offset + (e * gu_bytes) as u64,
            gu_bytes,
        )?;
        let dn_e = read_at(
            &mut file,
            start + dn.offset + (e * dn_bytes) as u64,
            dn_bytes,
        )?;
        experts.write_all(&blob_of(&gu_e, &dn_e, g))?;
    }
    experts.flush()?;
    experts
        .into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()?;

    let mut lines = Vec::new();
    let mut offset = 0usize;
    let mut dense = BufWriter::new(File::create(out.join("dense.bin"))?);
    for tensor in &index.tensors {
        if tensor.name.contains("experts.") {
            continue;
        }
        let short = tensor.name.strip_prefix("mtp.").unwrap_or(&tensor.name);
        let short = short.strip_prefix("layers.0.").unwrap_or(short);
        let data = read_at(&mut file, start + tensor.offset, tensor.bytes as usize)?;
        let (raw, kind, rows, cols): (Vec<u8>, &str, usize, usize) = match tensor.kind {
            0 => {
                // F32 norm weights: raw GemmaRMSNorm w -> 1 + w
                let values: Vec<f32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b) + 1.0)
                    .collect();
                let n = values.len();
                (
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    "f32",
                    1,
                    n,
                )
            }
            30 => {
                // numpy shape is the GGUF dims reversed; the tool reshapes to (shape[0], -1)
                let rows = *tensor
                    .dimensions
                    .last()
                    .ok_or("tensor without dimensions")? as usize;
                let cols = data.len() / 2 / rows;
                if Q8.contains(&short) {
                    let f32s: Vec<f32> = data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                        .collect();
                    if !f32s.len().is_multiple_of(32) {
                        return Err(format!("{short}: not a whole number of Q8_0 blocks").into());
                    }
                    (q8_0(&f32s), "q8_0", rows, cols)
                } else {
                    (data, "bf16", rows, cols)
                }
            }
            other => {
                return Err(
                    format!("{}: type {other} is neither F32 nor BF16", tensor.name).into(),
                );
            }
        };
        let pad = (256 - offset % 256) % 256;
        dense.write_all(&vec![0u8; pad])?;
        offset += pad;
        dense.write_all(&raw)?;
        lines.push(format!(
            "{short} {kind} {rows} {cols} {offset} {}",
            raw.len()
        ));
        offset += raw.len();
    }
    dense.flush()?;
    dense.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    std::fs::write(out.join("dense.txt"), lines.join("\n") + "\n")?;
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
