//! Tests on synthetic GGUF files built in memory. No model weights are involved.

use leleka_gguf::inventory::{Group, Inventory, classify};
use leleka_gguf::{Gguf, GgufError, Limits, TensorType, Value};

#[derive(Default)]
struct Builder {
    version: u32,
    kvs: Vec<u8>,
    kv_count: u64,
    tensors: Vec<u8>,
    tensor_count: u64,
    alignment: u64,
    data_len: usize,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

impl Builder {
    fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            ..Default::default()
        }
    }
    fn kv_u32(mut self, key: &str, v: u32) -> Self {
        put_str(&mut self.kvs, key);
        self.kvs.extend(4u32.to_le_bytes());
        self.kvs.extend(v.to_le_bytes());
        self.kv_count += 1;
        self
    }
    fn kv_str(mut self, key: &str, v: &str) -> Self {
        put_str(&mut self.kvs, key);
        self.kvs.extend(8u32.to_le_bytes());
        put_str(&mut self.kvs, v);
        self.kv_count += 1;
        self
    }
    fn kv_str_array(mut self, key: &str, items: &[&str]) -> Self {
        put_str(&mut self.kvs, key);
        self.kvs.extend(9u32.to_le_bytes());
        self.kvs.extend(8u32.to_le_bytes());
        self.kvs.extend((items.len() as u64).to_le_bytes());
        for i in items {
            put_str(&mut self.kvs, i);
        }
        self.kv_count += 1;
        self
    }
    fn tensor(mut self, name: &str, dims: &[u64], code: u32, offset: u64) -> Self {
        put_str(&mut self.tensors, name);
        self.tensors.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            self.tensors.extend(d.to_le_bytes());
        }
        self.tensors.extend(code.to_le_bytes());
        self.tensors.extend(offset.to_le_bytes());
        self.tensor_count += 1;
        self
    }
    fn data(mut self, len: usize) -> Self {
        self.data_len = len;
        self
    }
    fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(b"GGUF");
        out.extend(self.version.to_le_bytes());
        out.extend(self.tensor_count.to_le_bytes());
        out.extend(self.kv_count.to_le_bytes());
        out.extend(&self.kvs);
        out.extend(&self.tensors);
        let align = if self.alignment == 0 { 32 } else { self.alignment } as usize;
        while out.len() % align != 0 {
            out.push(0);
        }
        out.extend(std::iter::repeat_n(0u8, self.data_len));
        out
    }
}

fn read(bytes: &[u8]) -> Result<Gguf, GgufError> {
    Gguf::read(bytes, bytes.len() as u64)
}

fn moe_model() -> Vec<u8> {
    // 2 layers, 4 experts, 2 used per token. Dimensions: n_embd 64, ff 32, vocab 128.
    let mut b = Builder::new()
        .kv_str("general.architecture", "moe")
        .kv_u32("moe.block_count", 2)
        .kv_u32("moe.expert_count", 4)
        .kv_u32("moe.expert_used_count", 2);
    let mut offset = 0u64;
    let mut add = |b: Builder, name: &str, dims: &[u64], code: u32, bytes: u64| {
        let b = b.tensor(name, dims, code, offset);
        offset += bytes.div_ceil(32) * 32;
        b
    };
    b = add(b, "token_embd.weight", &[64, 128], 8, 64 * 128 / 32 * 34);
    b = add(b, "output.weight", &[64, 128], 8, 64 * 128 / 32 * 34);
    b = add(b, "output_norm.weight", &[64], 0, 256);
    for l in 0..2 {
        b = add(b, &format!("blk.{l}.attn_q.weight"), &[64, 64], 8, 64 * 64 / 32 * 34);
        b = add(b, &format!("blk.{l}.attn_sinks.weight"), &[8], 0, 32);
        b = add(b, &format!("blk.{l}.attn_norm.weight"), &[64], 0, 256);
        b = add(b, &format!("blk.{l}.ffn_gate_inp.weight"), &[64, 4], 0, 64 * 4 * 4);
        // experts MXFP4: 64 x 32 x 4 = 8192 elements -> 256 blocks of 17 bytes
        b = add(b, &format!("blk.{l}.ffn_up_exps.weight"), &[64, 32, 4], 39, 256 * 17);
    }
    b.data(offset as usize).build()
}

#[path = "synthetic/hostile_input_and_tensor_layout.rs"]
mod hostile_input_and_tensor_layout;
#[path = "synthetic/limits_and_inventory.rs"]
mod limits_and_inventory;
#[path = "synthetic/metadata_and_headers.rs"]
mod metadata_and_headers;
