//! The safetensors header: `[u64 LE n][n bytes of JSON][data]`.
use std::{fs::File, io::Read, path::Path};

use serde_json::{Map, Value};

use crate::Result;

/// `(header object, offset of the data section)`.
pub fn header(path: &Path) -> Result<(Map<String, Value>, u64)> {
    let mut file = File::open(path)?;
    let mut length = [0u8; 8];
    file.read_exact(&mut length)?;
    let n = u64::from_le_bytes(length);
    if n > 100 << 20 {
        return Err(format!(
            "{}: safetensors header of {n} bytes is not credible",
            path.display()
        )
        .into());
    }
    let mut json = vec![0u8; n as usize];
    file.read_exact(&mut json)?;
    match serde_json::from_slice(&json)? {
        Value::Object(map) => Ok((map, 8 + n)),
        _ => Err(format!("{}: safetensors header is not an object", path.display()).into()),
    }
}

/// `(dtype, shape, data_offsets)` of one tensor.
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

pub fn tensor(header: &Map<String, Value>, name: &str) -> Result<TensorMeta> {
    let meta = header
        .get(name)
        .ok_or_else(|| format!("{name} is not in the shard header"))?;
    let numbers = |value: &Value| -> Result<Vec<u64>> {
        value
            .as_array()
            .ok_or("safetensors field is not an array")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| "safetensors number expected".into())
            })
            .collect()
    };
    let offsets = numbers(&meta["data_offsets"])?;
    if offsets.len() != 2 {
        return Err(format!("{name}: data_offsets must hold two numbers").into());
    }
    Ok(TensorMeta {
        dtype: meta["dtype"].as_str().unwrap_or_default().to_owned(),
        shape: numbers(&meta["shape"])?,
        start: offsets[0],
        end: offsets[1],
    })
}
