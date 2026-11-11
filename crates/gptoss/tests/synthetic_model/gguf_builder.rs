//! The LCG generator and the writer of the synthetic GGUF file.

#[allow(unused_imports)]
use super::*;

impl Lcg {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    pub(super) fn unit(&mut self) -> f64 {
        (self.next() as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub(super) fn gauss(&mut self, scale: f32) -> f32 {
        let (a, b) = (self.unit(), self.unit());
        (((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32) * scale
    }
    pub(super) fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.gauss(scale)).collect()
    }
}

pub(super) fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

pub(super) fn kv_u32(out: &mut Vec<u8>, key: &str, v: u32) {
    put_str(out, key);
    out.extend(4u32.to_le_bytes());
    out.extend(v.to_le_bytes());
}

pub(super) fn kv_f32(out: &mut Vec<u8>, key: &str, v: f32) {
    put_str(out, key);
    out.extend(6u32.to_le_bytes());
    out.extend(v.to_le_bytes());
}

pub(super) fn kv_str(out: &mut Vec<u8>, key: &str, v: &str) {
    put_str(out, key);
    out.extend(8u32.to_le_bytes());
    put_str(out, v);
}

pub(super) fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The metadata key/value section and the number of entries in it.
fn metadata() -> (Vec<u8>, u64) {
    let mut kvs = Vec::new();
    let u32_keys: [(&str, u32); 12] = [
        ("gpt-oss.block_count", BLOCKS as u32),
        ("gpt-oss.context_length", 64),
        ("gpt-oss.embedding_length", E as u32),
        ("gpt-oss.attention.head_count", HEADS as u32),
        ("gpt-oss.attention.head_count_kv", KV_HEADS as u32),
        ("gpt-oss.attention.key_length", HD as u32),
        ("gpt-oss.attention.value_length", HD as u32),
        ("gpt-oss.attention.sliding_window", WINDOW as u32),
        ("gpt-oss.expert_count", NEXP as u32),
        ("gpt-oss.expert_used_count", USED as u32),
        ("gpt-oss.expert_feed_forward_length", FF as u32),
        ("gpt-oss.rope.scaling.original_context_length", ORIG_CTX),
    ];
    kv_str(&mut kvs, "general.architecture", "gpt-oss");
    for (key, value) in u32_keys {
        kv_u32(&mut kvs, key, value);
    }
    kv_f32(&mut kvs, "gpt-oss.attention.layer_norm_rms_epsilon", EPS);
    kv_f32(&mut kvs, "gpt-oss.rope.freq_base", BASE);
    kv_f32(&mut kvs, "gpt-oss.rope.scaling.factor", FACTOR);
    kv_str(&mut kvs, "gpt-oss.rope.scaling.type", "yarn");
    // 1 architecture + 12 integers + 3 floats + 1 scaling type
    (kvs, 1 + u32_keys.len() as u64 + 3 + 1)
}

/// The tensor info section and the 32-byte aligned tensor data.
fn tensor_sections(tensors: &[Tensor]) -> (Vec<u8>, Vec<u8>) {
    let mut infos = Vec::new();
    let mut data = Vec::new();
    for t in tensors {
        while data.len() % 32 != 0 {
            data.push(0);
        }
        put_str(&mut infos, &t.name);
        infos.extend((t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            infos.extend(d.to_le_bytes());
        }
        infos.extend(t.code.to_le_bytes());
        infos.extend((data.len() as u64).to_le_bytes());
        data.extend(&t.bytes);
    }
    (infos, data)
}

pub(super) fn build_gguf(tensors: &[Tensor]) -> Vec<u8> {
    let (kvs, count) = metadata();
    let (infos, data) = tensor_sections(tensors);
    let mut out = Vec::new();
    out.extend(b"GGUF");
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(count.to_le_bytes());
    out.extend(&kvs);
    out.extend(&infos);
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend(&data);
    out
}

pub(super) fn q8(t: &mut Vec<Tensor>, name: &str, dims: &[u64], w: &[f32]) -> Vec<f32> {
    let bytes = oracle::quantize_q8_0(w);
    let deq = oracle::dequantize_q8_0(&bytes);
    t.push(Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        code: 8,
        bytes,
    });
    deq
}

pub(super) fn mx(t: &mut Vec<Tensor>, name: &str, dims: &[u64], w: &[f32]) -> Vec<f32> {
    let bytes = oracle::quantize_mxfp4(w);
    let deq = oracle::dequantize_mxfp4(&bytes);
    t.push(Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        code: 39,
        bytes,
    });
    deq
}

pub(super) fn f32t(t: &mut Vec<Tensor>, name: &str, dims: &[u64], w: Vec<f32>) -> Vec<f32> {
    t.push(Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        code: 0,
        bytes: f32_bytes(&w),
    });
    w
}
