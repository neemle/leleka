//! The GPU encoder against the CPU encoder on blocks spread over a shard's first routed tensor: the two must write
//! the same bytes, for the weights, for the residual the correction encodes and under unequal column importance.

use leleka_kar_codec::expert_file::{Arm, BLOCK_WEIGHTS};
use leleka_kar_codec::trellis::shaped::Cost;
use leleka_kar_codec::trellis::{BLOCK_CODE_BYTES, encoder::BlockEncoder, value_table::state_values};
use leleka_obs::time::{Clock as _, SystemClock};

use crate::errors::{squared_distance, squared_norm};
use crate::expert_source::{Matrices, Shard};
use crate::gpu::trellis_encoder::{Shaping, TrellisEncoder};
use crate::parallel::zip_chunks;
use crate::planes::Planes;

const RECORD: usize = BLOCK_CODE_BYTES + 2;

/// Every block as its code bytes and scale.
fn cpu_records(weights: &[f32], importance: &[f32]) -> Vec<u8> {
    let mut records = vec![0u8; weights.len() / BLOCK_WEIGHTS * RECORD];
    zip_chunks((weights, BLOCK_WEIGHTS), (&mut records, RECORD), |block, weights, record| {
        let (codes, scale) = record.split_at_mut(BLOCK_CODE_BYTES);
        let importance = &importance[block * BLOCK_WEIGHTS..(block + 1) * BLOCK_WEIGHTS];
        scale.copy_from_slice(&BlockEncoder::new().encode_weighted(weights, importance, codes).to_le_bytes());
    });
    records
}

fn gpu_records(encoder: &TrellisEncoder<'_>, weights: &[f32], importance: &[f32]) -> Result<Vec<u8>, String> {
    let blocks = weights.len() / BLOCK_WEIGHTS;
    let (mut codes, mut scales) = (vec![0u8; blocks * BLOCK_CODE_BYTES], vec![0u16; blocks]);
    encoder.encode_weighted((weights, importance), &mut codes, &mut scales)?;
    let join = |(code, scale): (&[u8; BLOCK_CODE_BYTES], &u16)| {
        code.iter().copied().chain(scale.to_le_bytes()).collect::<Vec<u8>>()
    };
    Ok(codes.as_chunks::<BLOCK_CODE_BYTES>().0.iter().zip(&scales).flat_map(join).collect())
}

/// Returns the number of blocks whose bytes differ.
fn compare(
    encoder: &TrellisEncoder<'_>,
    what: &str,
    (weights, importance): (&[f32], &[f32]),
) -> Result<usize, String> {
    let start = SystemClock.now();
    let gpu = gpu_records(encoder, weights, importance)?;
    let gpu_seconds = start.elapsed().as_secs_f64();
    let start = SystemClock.now();
    let cpu = cpu_records(weights, importance);
    let cpu_seconds = start.elapsed().as_secs_f64();
    let differing = gpu.as_chunks::<RECORD>().0.iter().zip(cpu.as_chunks::<RECORD>().0).filter(|(a, b)| a != b).count();
    println!(
        "{what}: {} blocks, {differing} differ; GPU {gpu_seconds:.2} s, CPU {cpu_seconds:.2} s",
        weights.len() / BLOCK_WEIGHTS
    );
    Ok(differing)
}

/// The shaped kernel against its CPU definition: two directions, one of them large, and six searches a block.
fn compare_shaped(encoder: &TrellisEncoder<'_>, weights: &[f32]) -> Result<usize, String> {
    let (rank, iterations) = (2, 6);
    let directions: Vec<f32> = (0..rank * BLOCK_WEIGHTS)
        .map(|n| if n < BLOCK_WEIGHTS { 0.5 } else { (((n * 7919) % 101) as f32 - 50.0) / 400.0 })
        .collect();
    let blocks = weights.len() / BLOCK_WEIGHTS;
    let which = vec![0u32; blocks];
    let (mut codes, mut scales) = (vec![0u8; blocks * BLOCK_CODE_BYTES], vec![0u16; blocks]);
    let shaping = Shaping { directions: &directions, rank, which: &which, iterations };
    let importance = unequal(weights.len());
    encoder.encode_shaped((weights, &importance), &shaping, &mut codes, &mut scales)?;
    let mut records = vec![0u8; blocks * RECORD];
    zip_chunks((weights, BLOCK_WEIGHTS), (&mut records, RECORD), |block, weights, record| {
        let (codes, scale) = record.split_at_mut(BLOCK_CODE_BYTES);
        let counts = &importance[block * BLOCK_WEIGHTS..(block + 1) * BLOCK_WEIGHTS];
        let cost = Cost { importance: counts, directions: &directions };
        let found = BlockEncoder::new().encode_shaped(weights, cost, iterations, codes);
        scale.copy_from_slice(&found.to_le_bytes());
    });
    let cpu = records.as_chunks::<RECORD>().0;
    let gpu = codes.as_chunks::<BLOCK_CODE_BYTES>().0.iter().zip(&scales);
    let differing = gpu
        .zip(cpu)
        .filter(|((code, scale), record)| {
            record[..BLOCK_CODE_BYTES] != code[..] || record[BLOCK_CODE_BYTES..] != scale.to_le_bytes()
        })
        .count();
    println!("shaped: {blocks} blocks, {differing} differ");
    Ok(differing)
}

/// `count` blocks evenly spread over the matrices.
fn sample(m: &Matrices, count: usize) -> Vec<f32> {
    let blocks = m.weights.len() / BLOCK_WEIGHTS;
    let step = (blocks / count.max(1)).max(1);
    m.weights.chunks(BLOCK_WEIGHTS).step_by(step).take(count).flatten().copied().collect()
}

fn relative(reference: &[f32], values: &[f32]) -> f64 {
    (squared_distance(reference, values) / squared_norm(reference)).sqrt()
}

/// Importances spread over orders of magnitude, mean about 1, that differ from column to column.
fn unequal(count: usize) -> Vec<f32> {
    (0..count).map(|n| ((n * 7919) % 101) as f32 * ((n * 31) % 7) as f32 / 150.0 + 0.01).collect()
}

pub fn run(shard: &Shard, encoder: &TrellisEncoder<'_>, count: usize) -> Result<(), String> {
    let routed = shard.routed();
    let first = routed.first().ok_or("no routed tensor in the shard")?;
    let matrices = shard.read(first)?;
    let weights = sample(&matrices[0], count);
    let table = state_values();
    let stage = Planes::trellis(encoder, Arm::TrellisFirst, &weights)?.values(&table);
    let reference = Planes::reference(&weights).values(&table);
    let residual: Vec<f32> = reference.iter().zip(&stage).map(|(r, f)| r - f).collect();
    let second = Planes::trellis(encoder, Arm::TrellisResidual, &residual)?.values(&table);
    let sum: Vec<f32> = stage.iter().zip(&second).map(|(a, b)| a + b).collect();
    let ones = vec![1.0f32; weights.len()];
    let differing = compare(encoder, "weights", (&weights, &ones))?
        + compare(encoder, "residual", (&residual, &ones))?
        + compare(encoder, "weighted", (&weights, &unequal(weights.len())))?
        + compare_shaped(encoder, &weights)?;
    println!(
        "relative L2 to BF16: reference {:.5}, trellis {:.5}, trellis + correction {:.5}",
        relative(&weights, &reference),
        relative(&weights, &stage),
        relative(&weights, &sum)
    );
    if differing == 0 { Ok(()) } else { Err(format!("{differing} blocks differ between the GPU and the CPU")) }
}
