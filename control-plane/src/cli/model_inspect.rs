//! `model` commands that read a GGUF file: metadata, tensor index and the derived identities.

use std::path::Path;

use serde_json::{Value, json};
use leleka_control_plane::{BoxError, derived_iq3, derived_mixed, gguf, model};

use super::args::{Outcome, flags, model_action};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let Some((action, rest)) = model_action(args) else {
        return Ok(false);
    };
    if let Some(handled) = gguf_commands(action, rest) {
        return handled.map(|()| true);
    }
    match identity_commands(action, rest).await {
        Some(handled) => handled.map(|()| true),
        None => Ok(false),
    }
}

fn gguf_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("inspect-metadata", [path]) => Some(inspect_metadata(path)),
        ("inspect", [path]) => Some(inspect(path)),
        ("index", [path]) => Some(print_tensor_index(Path::new(path), false)),
        ("index", [path, hash_flag]) if flags(&[(hash_flag, "--hash")]) => {
            Some(print_tensor_index(Path::new(path), true))
        }
        _ => None,
    }
}

async fn identity_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("derive-iq3-identity", [path]) => Some(derive_iq3_identity(path)),
        ("derive-mixed-identity", [path]) => Some(derive_mixed_identity(path)),
        ("derive-sharded-identity", [spec, source_flag, dir])
            if flags(&[(source_flag, "--source-dir")]) =>
        {
            Some(derive_sharded_identity(spec, dir).await)
        }
        _ => None,
    }
}

fn inspect_metadata(path: &str) -> Result<(), BoxError> {
    // Every key/value as one JSON object; non-finite floats are the strings "nan", "inf", "-inf".
    let entries = gguf::metadata_entries(Path::new(path))?;
    println!("{}", leleka_control_plane::gguf_json::metadata_json(entries));
    Ok(())
}

fn inspect(path: &str) -> Result<(), BoxError> {
    let summary = gguf::inspect(Path::new(path))?;
    println!("GGUF v3: {path}");
    println!("size: {} bytes", summary.file_size);
    println!(
        "tensors: {}; metadata: {}",
        summary.tensors, summary.metadata
    );
    println!("data starts at byte {}", summary.data_start);
    if let Some(architecture) = summary.architecture {
        println!("architecture: {architecture}");
    }
    if let (Some(no), Some(count)) = (summary.split_no, summary.split_count) {
        println!("split: {}/{}", no + 1, count);
    }
    println!("tensor types: {:?}", summary.types);
    Ok(())
}

fn derive_iq3_identity(path: &str) -> Result<(), BoxError> {
    let identity = derived_iq3::fingerprint(Path::new(path))?;
    let document = json!({
        "derivation": "leleka-api/iq3_s-to-f32-le-v1",
        "gguf_sha256": hex::encode(identity.gguf_sha256),
        "derived_f32_sha256": hex::encode(identity.derived_sha256),
        "derived_f32_bytes": identity.derived_bytes,
        "tensors": identity.tensors.iter().map(|tensor| json!({
            "name": tensor.name,
            "derived_offset": tensor.derived_offset,
            "derived_bytes": tensor.derived_bytes,
            "iq3_sha256": hex::encode(tensor.iq3_sha256),
            "f32_sha256": hex::encode(tensor.f32_sha256),
        })).collect::<Vec<_>>(),
    });
    println!("{}", serde_json::to_string_pretty(&document)?);
    Ok(())
}

/// The record of one tensor of a mixed-type derivation.
fn mixed_tensor_json(tensor: &derived_mixed::TensorIdentity) -> Value {
    json!({
        "name": tensor.name,
        "source_kind": tensor.source_kind,
        "source_sha256": hex::encode(tensor.source_sha256),
        "derived_offset": tensor.derived_offset,
        "derived_bytes": tensor.derived_bytes,
        "f32_sha256": hex::encode(tensor.f32_sha256),
    })
}

fn derive_mixed_identity(path: &str) -> Result<(), BoxError> {
    let identity = derived_mixed::fingerprint(Path::new(path))?;
    let document = json!({
        "derivation": "leleka-api/gguf-mixed-to-f32-le-v1",
        "gguf_sha256": hex::encode(identity.gguf_sha256),
        "derived_f32_sha256": hex::encode(identity.derived_sha256),
        "derived_f32_bytes": identity.derived_bytes,
        "tensors": identity.tensors.iter().map(mixed_tensor_json).collect::<Vec<_>>(),
    });
    println!("{}", serde_json::to_string_pretty(&document)?);
    Ok(())
}

async fn derive_sharded_identity(manifest_spec: &str, source_dir: &str) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let identity = derived_mixed::fingerprint_shards(&manifest, Path::new(source_dir))?;
    let document = json!({
        "derivation": "leleka-api/gguf-shards-to-f32-le-v1",
        "derived_f32_sha256": hex::encode(identity.derived_sha256),
        "derived_f32_bytes": identity.derived_bytes,
        "shards": identity.shards.iter().map(|shard| json!({
            "name": shard.name,
            "gguf_sha256": hex::encode(shard.gguf_sha256),
            "gguf_bytes": shard.gguf_bytes,
            "tensor_count": shard.tensor_count,
        })).collect::<Vec<_>>(),
        "tensors": identity.tensors.iter().map(mixed_tensor_json).collect::<Vec<_>>(),
    });
    println!("{}", serde_json::to_string_pretty(&document)?);
    Ok(())
}

fn print_tensor_index(path: &Path, hash: bool) -> Result<(), BoxError> {
    let index = gguf::tensor_index(path)?;
    for (number, tensor) in index.tensors.iter().enumerate() {
        let mut row = serde_json::json!({
            "name": tensor.name,
            "dimensions": tensor.dimensions,
            "type": tensor.kind,
            "offset": index.summary.data_start + tensor.offset,
            "bytes": tensor.bytes,
        });
        if hash {
            row["sha256"] = hex::encode(gguf::tensor_sha256(path, &index, number)?).into();
        }
        println!("{row}");
    }
    Ok(())
}
