//! Builders and helpers shared by the tests of the sibling modules.

pub(in super::super) fn string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

pub(in super::super) fn one_shard(name: &str, kind: u32, elements: u64, payload: &[u8]) -> Vec<u8> {
    one_shard_with_arch(name, kind, elements, payload, true)
}

pub(in super::super) fn one_shard_with_arch(
    name: &str,
    kind: u32,
    elements: u64,
    payload: &[u8],
    include_architecture: bool,
) -> Vec<u8> {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    gguf.extend_from_slice(&u64::from(include_architecture).to_le_bytes());
    if include_architecture {
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen35");
    }
    string(&mut gguf, name);
    gguf.extend_from_slice(&1u32.to_le_bytes());
    gguf.extend_from_slice(&elements.to_le_bytes());
    gguf.extend_from_slice(&kind.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    gguf.resize(gguf.len().div_ceil(32) * 32, 0);
    gguf.extend_from_slice(payload);
    gguf
}
