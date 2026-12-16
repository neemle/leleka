//! The order check: are the reference files' experts, rows and columns those of a GGUF of the same model? Each
//! reference file of a layer is compared with the GGUF's IQ3_S tensor of the same name and with that of the other
//! half of the fused gate and up, which must be far off.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use leleka_gguf::{Gguf, TensorType};
use leleka_kar_codec::expert_file::{Arm, BLOCK_WEIGHTS, ExpertShape, file_name};
use leleka_kar_codec::int8_reference;
use leleka_quant_core::iq3_s;

use crate::errors::{squared_distance, squared_norm};

/// An expert tensor of a GGUF: where its IQ3_S blocks lie and how they divide into experts.
struct Stored {
    offset: u64,
    bytes: usize,
    experts: usize,
    shape: ExpertShape,
}

fn locate(file: &File, name: &str) -> Result<Stored, String> {
    let size = file.metadata().map_err(|error| error.to_string())?.len();
    let header = Gguf::read(BufReader::new(file), size).map_err(|error| format!("GGUF header: {error:?}"))?;
    let info = header.tensor(name).ok_or_else(|| format!("no tensor {name}"))?;
    if info.tensor_type != TensorType::Iq3S || info.dims.len() != 3 {
        return Err(format!("{name} is not a 3-D IQ3_S tensor"));
    }
    let shape = ExpertShape::new(info.dims[1] as usize, info.dims[0] as usize)?;
    let offset = header.absolute_offset(info);
    Ok(Stored { offset, bytes: info.bytes as usize, experts: info.dims[2] as usize, shape })
}

pub(crate) fn gguf_weights(path: &Path, name: &str) -> Result<(ExpertShape, Vec<f32>), String> {
    let io = |error: std::io::Error| format!("{}: {error}", path.display());
    let mut file = File::open(path).map_err(io)?;
    let stored = locate(&file, name)?;
    let mut blocks = vec![0u8; stored.bytes];
    file.seek(SeekFrom::Start(stored.offset)).map_err(io)?;
    file.read_exact(&mut blocks).map_err(io)?;
    let mut weights = vec![0.0f32; stored.shape.weights() * stored.experts];
    iq3_s::decode_into(&blocks, &mut weights)?;
    Ok((stored.shape, weights))
}

/// The weights of a reference file of experts of `shape`.
fn reference_weights(path: &Path, shape: ExpertShape) -> Result<Vec<f32>, String> {
    let file = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let expert_bytes = shape.stored_bytes(Arm::Reference);
    if file.len() % expert_bytes != 0 {
        return Err(format!("{}: not whole experts of the GGUF's shape", path.display()));
    }
    let mut weights = vec![0.0f32; file.len() / expert_bytes * shape.weights()];
    for (expert, out) in file.chunks_exact(expert_bytes).zip(weights.chunks_mut(shape.weights())) {
        let (codes, scales) = expert.split_at(shape.code_plane_bytes(Arm::Reference));
        let blocks = codes.as_chunks::<BLOCK_WEIGHTS>().0.iter().zip(scales.as_chunks::<2>().0);
        for ((codes, scale), out) in blocks.zip(out.chunks_mut(BLOCK_WEIGHTS)) {
            int8_reference::decode_block(codes, u16::from_le_bytes([scale[0], scale[1]]), out);
        }
    }
    Ok(weights)
}

/// The other half of the fused tensor, if the tensor is one.
fn other_half(tensor: &str) -> Option<&'static str> {
    match tensor {
        "gate" => Some("up"),
        "up" => Some("gate"),
        _ => None,
    }
}

fn relative_to_gguf(gguf: &Path, dir: &Path, layer: usize, pair: [&str; 2]) -> Result<f64, String> {
    let [file_tensor, gguf_tensor] = pair;
    let (shape, stored) = gguf_weights(gguf, &format!("blk.{layer}.ffn_{gguf_tensor}_exps.weight"))?;
    let ours = reference_weights(&dir.join(file_name(layer, file_tensor, Arm::Reference)), shape)?;
    if ours.len() != stored.len() {
        return Err(format!("layer {layer} {file_tensor}: {} weights, the GGUF has {}", ours.len(), stored.len()));
    }
    Ok((squared_distance(&ours, &stored) / squared_norm(&ours)).sqrt())
}

pub fn run(gguf: &Path, dir: &Path, layer: usize) -> Result<(), String> {
    for tensor in ["gate", "up", "down"] {
        let same = relative_to_gguf(gguf, dir, layer, [tensor, tensor])?;
        print!("layer {layer} {tensor}: relative L2 between the reference file and the GGUF {same:.5}");
        if let Some(other) = other_half(tensor) {
            print!(", with the GGUF's {other} {:.5}", relative_to_gguf(gguf, dir, layer, [tensor, other])?);
        }
        println!();
        if same > 0.3 {
            return Err(format!("layer {layer} {tensor}: the orders differ"));
        }
    }
    Ok(())
}
