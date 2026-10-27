//! The one-tensor GGUF v3 headers `embd_bf16_pack.py` and `ple_fp8_pack.py` write by hand.

pub const ALIGN: usize = 32;
const TYPE_STRING: u32 = 8;
const TYPE_F32: u32 = 6;

pub fn string(value: &str) -> Vec<u8> {
    let mut out = (value.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(value.as_bytes());
    out
}

pub fn kv_string(key: &str, value: &str) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&TYPE_STRING.to_le_bytes());
    out.extend(string(value));
    out
}

pub fn kv_f32(key: &str, value: f32) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&TYPE_F32.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out
}

/// Header of a GGUF with `kvs` metadata entries and exactly one 2-D tensor at data offset 0, padded to 32 bytes.
/// `dims` is GGUF order (fastest first).
pub fn one_tensor_header(kvs: &[Vec<u8>], name: &str, dims: [u64; 2], ggml_type: u32) -> Vec<u8> {
    let mut head = b"GGUF".to_vec();
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&1u64.to_le_bytes());
    head.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        head.extend_from_slice(kv);
    }
    head.extend(string(name));
    head.extend_from_slice(&2u32.to_le_bytes());
    head.extend_from_slice(&dims[0].to_le_bytes());
    head.extend_from_slice(&dims[1].to_le_bytes());
    head.extend_from_slice(&ggml_type.to_le_bytes());
    head.extend_from_slice(&0u64.to_le_bytes());
    head.resize(head.len().next_multiple_of(ALIGN), 0);
    head
}
