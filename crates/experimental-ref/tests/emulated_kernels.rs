//! The literal experimental kernel text (`crates/cuda-driver/src/experimental_*.cu`), executed on the CPU by
//! `oracle/run_emulated_kernels.sh`, against the Rust references. The scenarios' inputs are regenerated here with
//! the mirrored generator, so a fixture/generator mismatch is caught by the input checksum first.

mod common;

use common::*;
use leleka_experimental_ref::{
    cache::{self, CellAt, CellKv, PoolSet, PoolTarget},
    fwht,
    layout::{KvFormat, QsaShapes},
    q4_0::Contraction,
};

const S: QsaShapes = QsaShapes::real();
// the harness compiles with -ffp-contract=off: separate multiply and add
const C: Contraction = Contraction::Separate;

fn rotate(x: &[f32]) -> Vec<f32> {
    let mut v = x.to_vec();
    fwht::fwht256_rows_in_place(&mut v);
    v
}

fn input_fnv(k: &[f32], v: &[f32]) -> u64 {
    fnv1a(&f32_bytes(k)) ^ fnv1a(&f32_bytes(v)).wrapping_mul(31)
}

fn cells(seed: u64, n: usize, scale: f32) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut g = Lcg::new(seed);
    let (mut ks, mut vs) = (Vec::new(), Vec::new());
    for _ in 0..n {
        ks.push((0..512).map(|_| g.soft() * scale).collect::<Vec<_>>());
        vs.push((0..512).map(|_| g.soft() * scale).collect::<Vec<_>>());
    }
    (ks, vs)
}

// ---------------------------------------------------------------------------------------- KV streaming

use leleka_experimental_ref::{
    kv_stream::{self, MissOrder, StreamMap},
    layout::StreamFormat,
};
use std::collections::BTreeSet;

fn host_byte(array: usize, i: usize) -> u8 {
    ((((i + array * 7919) as u32).wrapping_mul(2_654_435_761)) >> 24) as u8
}

fn state_hash(m: &StreamMap, placed: usize) -> u64 {
    let mut bytes = Vec::new();
    for v in [&m.page_table, &m.slot_block, &m.slot_stamp, &m.slot_ref] {
        bytes.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    bytes.extend(m.miss_slot[..placed].iter().flat_map(|x| x.to_le_bytes()));
    bytes.extend(m.ctl.iter().flat_map(|x| x.to_le_bytes()));
    fnv1a(&bytes)
}

// ---------------------------------------------------------------------------------- keyless routing

use leleka_experimental_ref::{
    attn,
    cvec::{self, CvecMode, CvecTables},
    keyless,
};

fn routing_matrices(heads: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; heads * 256 * 256];
    for h in 0..heads {
        for d in 0..256 {
            for j in 0..256 {
                let a = if d == j { 0.8f32 } else { 0.0 };
                m[(h * 256 + d) * 256 + j] = a + ((((h * 19 + d * 3 + j * 11) % 17) as i32 - 8) as f32) * 0.001f32;
            }
        }
    }
    m
}

// ------------------------------------------------------------------------------------------ attention

const CELLS: usize = 70;
const NQ: usize = 2;
const NH: usize = 24;

fn gqa_tensors(ids: &[i32], deq: &dyn Fn(&[i32]) -> Vec<f32>) -> Vec<f32> {
    deq(ids)
}

/// The dequantizers of one attention case: the K and V values at the selected cells.
struct KvDequantizers<'a> {
    k: &'a dyn Fn(&[i32]) -> Vec<f32>,
    v: &'a dyn Fn(&[i32]) -> Vec<f32>,
}

fn check_attention(name: &str, got: &[f32], q: &[Vec<f32>], selections: &[Vec<i32>], deq: KvDequantizers) {
    assert_eq!(got.len(), NQ * NH * 256);
    for b in 0..NQ {
        let ids = &selections[b];
        let shape = attn::ReferenceAttentionShape { head_count: NH, kv_head_count: 2, attended_count: ids.len() };
        let want = attn::reference(&q[b], &gqa_tensors(ids, deq.k), &gqa_tensors(ids, deq.v), shape);
        let (l2, max) = attn::errors(&got[b * NH * 256..(b + 1) * NH * 256], &want);
        eprintln!("{name} query {b}: relative L2 {l2:e}, max abs {max:e}");
        assert!(
            l2 < 1e-5 && max < 1e-5,
            "{name} query {b}: relative L2 {l2:e}, max abs {max:e}"
        );
    }
}

#[path = "emulated_kernels/cvec_reduction.rs"]
mod cvec_reduction;
#[path = "emulated_kernels/fwht_and_q4_append.rs"]
mod fwht_and_q4_append;
#[path = "emulated_kernels/int8_and_k8v4_append.rs"]
mod int8_and_k8v4_append;
#[path = "emulated_kernels/kv_stream_and_keyless_routing.rs"]
mod kv_stream_and_keyless_routing;
#[path = "emulated_kernels/quantized_attention.rs"]
mod quantized_attention;
