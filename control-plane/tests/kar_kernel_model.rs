//! Real-archive cross check of the KAR level-decode kernel model.
//!
//! Archives are written by the production `kar_writer`, opened by the shared
//! inspector, and every kernel-model window is compared bit-for-bit with the
//! file-backed CPU oracle `kar::decode_tensor_range` (payload CRCs verified).
//! This is a CPU-only check of the addressing specification; no CUDA is used.
use leleka_model_format::kar::{KarInspection, KarNestedRecord};
use leleka_model_format::kar_kernel_model::{
    MAX_LEVEL, MIN_LEVEL, MultiplyDims, expert_rows, f16_to_f32, kernel_decode, kernel_multiply, plan_rows,
    plan_window, stage_packet,
};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};
use leleka_control_plane::{kar, kar_writer};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn finite_f16(&mut self) -> u16 {
        loop {
            let bits = (self.next() >> 20) as u16;
            if bits & 0x7c00 != 0x7c00 {
                return bits;
            }
        }
    }
}

struct Synthetic {
    name: &'static str,
    dims: Vec<u64>,
    group: u16,
    planes: u8,
    planes_min: u8,
    planes_max: u8,
}

struct Encoded {
    scales: Vec<u16>,
    books: Vec<Vec<u16>>,
    planes: Vec<Vec<u32>>,
}

fn encode(rng: &mut Rng, t: &Synthetic) -> Encoded {
    let n: u64 = t.dims.iter().product();
    let group = u64::from(t.group);
    let padded = n.div_ceil(group) * group;
    let scales = (0..padded / group).map(|_| rng.finite_f16()).collect();
    let books = (1..=t.planes)
        .map(|level| (0..1u32 << level).map(|_| rng.finite_f16()).collect())
        .collect();
    let planes = (0..t.planes)
        .map(|_| {
            (0..padded / 32)
                .map(|word| {
                    let mut value = rng.next() as u32;
                    // Padding positions (>= n_elements) must be zero bits.
                    for bit in 0..32u64 {
                        if word * 32 + bit >= n {
                            value &= !(1u32 << bit);
                        }
                    }
                    value
                })
                .collect()
        })
        .collect();
    Encoded {
        scales,
        books,
        planes,
    }
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "leleka-kar-kernel-model-{tag}-{}.kar",
        std::process::id()
    ))
}

#[test]
fn f16_widening_matches_quant_core_for_every_bit_pattern() {
    for bits in 0..=u16::MAX {
        let ours = f16_to_f32(bits);
        let theirs = leleka_quant_core::f16_bits_to_f32(bits);
        assert!(
            ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()),
            "{bits:#06x}"
        );
    }
}

fn synthetic_tensors() -> [Synthetic; 3] {
    [
        Synthetic {
            name: "blk.0.ffn_gate_exps.weight",
            dims: vec![20, 7, 3],
            group: 32,
            planes: 5,
            planes_min: 2,
            planes_max: 5,
        },
        Synthetic {
            name: "blk.1.ffn_down.weight",
            dims: vec![96, 9],
            group: 64,
            planes: 4,
            planes_min: 3,
            planes_max: 4,
        },
        Synthetic {
            name: "blk.2.attn.weight",
            dims: vec![130],
            group: 96,
            planes: 3,
            planes_min: 2,
            planes_max: 3,
        },
    ]
}

fn nested_tensor<'a>(
    t: &'a Synthetic,
    e: &'a Encoded,
    books: &'a [&'a [u16]],
    planes: &'a [&'a [u32]],
) -> kar_writer::Tensor<'a> {
    kar_writer::Tensor {
        name: t.name,
        dims: &t.dims,
        source_dtype: 0,
        source_digest: Sha256::digest(t.name.as_bytes()).into(),
        source_offset: 0,
        data: kar_writer::TensorData::Nested {
            group: t.group,
            nesting: 0,
            planes_min: t.planes_min,
            planes_max: t.planes_max,
            scales: &e.scales,
            books,
            planes,
        },
    }
}

fn raw_norm_tensor(raw_norm: &[u8]) -> kar_writer::Tensor<'_> {
    kar_writer::Tensor {
        name: "output_norm.weight",
        dims: &[64],
        source_dtype: 0,
        source_digest: Sha256::digest(b"norm").into(),
        source_offset: 0,
        data: kar_writer::TensorData::Raw(raw_norm),
    }
}

fn source_identity(synthetic: &[Synthetic]) -> kar_writer::SourceIdentity<'static> {
    let total: u64 = synthetic
        .iter()
        .map(|t| t.dims.iter().product::<u64>())
        .sum::<u64>()
        + 64;
    kar_writer::SourceIdentity {
        name: "kernel-model-synthetic",
        architecture: "synthetic",
        builder: "leleka-test/kernel-model-v1",
        digest: Sha256::digest(b"source").into(),
        total_elements: total,
        bytes: total * 4,
    }
}

/// Writes the synthetic archive (three NESTED tensors and one RAW norm) to `path`.
fn write_synthetic_archive(path: &PathBuf, synthetic: &[Synthetic], encoded: &[Encoded]) {
    let raw_norm: Vec<u8> = (0..64u32)
        .flat_map(|i| (i as f32 * 0.25 - 4.0).to_le_bytes())
        .collect();
    let plane_refs: Vec<Vec<&[u32]>> = encoded
        .iter()
        .map(|e| e.planes.iter().map(Vec::as_slice).collect())
        .collect();
    let book_refs: Vec<Vec<&[u16]>> = encoded
        .iter()
        .map(|e| e.books.iter().map(Vec::as_slice).collect())
        .collect();
    let mut tensors: Vec<kar_writer::Tensor<'_>> = Vec::new();
    for (i, t) in synthetic.iter().enumerate() {
        tensors.push(nested_tensor(t, &encoded[i], &book_refs[i], &plane_refs[i]));
    }
    tensors.push(raw_norm_tensor(&raw_norm));
    let _ = fs::remove_file(path);
    let source = source_identity(synthetic);
    kar_writer::write_archive(path, &source, &tensors).unwrap();
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Kernel-model window `(start, count)` at `level` against the file-backed oracle.
fn check_window(
    archive: (&PathBuf, &[u8]),
    record: &KarNestedRecord,
    level: u8,
    (start, count): (u64, u64),
    context: Option<&str>,
) {
    let (path, image) = archive;
    let plan = plan_window(record, level, start, count).unwrap();
    let packet = stage_packet(&plan, image).unwrap();
    let mut out = vec![0f32; count as usize];
    assert_eq!(kernel_decode(&plan.params, &packet, &mut out), 0);
    let name = record.name.as_str();
    let oracle =
        kar::decode_tensor_range(path, name, level, start as usize, count as usize).unwrap();
    match context {
        Some(c) => assert_eq!(bits(&out), bits(&oracle), "{name} L{level} {c}"),
        None => assert_eq!(bits(&out), bits(&oracle)),
    }
}

fn assert_record_describes(record: &KarNestedRecord, t: &Synthetic) {
    assert_eq!(record.name, t.name);
    assert_eq!(record.dimensions, t.dims);
    assert_eq!(record.group, u32::from(t.group));
    assert_eq!(record.planes_stored, t.planes);
    assert_eq!(
        (record.planes_min, record.planes_max),
        (t.planes_min, t.planes_max)
    );
}

/// Forty random windows, the whole tensor and its last element alone at `level`.
fn check_level_windows(
    rng: &mut Rng,
    archive: (&PathBuf, &[u8]),
    record: &KarNestedRecord,
    level: u8,
) -> usize {
    let n = record.n_elements;
    let mut windows = 0usize;
    for _ in 0..40 {
        let start = rng.below(n);
        let count = 1 + rng.below(n - start);
        let context = format!("{start}+{count}");
        check_window(archive, record, level, (start, count), Some(&context));
        windows += 1;
    }
    // Whole tensor, plus the last element alone.
    for window in [(0, n), (n - 1, 1)] {
        check_window(archive, record, level, window, None);
        windows += 1;
    }
    windows
}

fn check_record_windows(
    rng: &mut Rng,
    archive: (&PathBuf, &[u8]),
    (record, t): (&KarNestedRecord, &Synthetic),
) -> usize {
    assert_record_describes(record, t);
    let mut windows = 0usize;
    for level in MIN_LEVEL..=MAX_LEVEL {
        if !(record.planes_min..=record.planes_max).contains(&level) {
            assert!(
                plan_window(record, level, 0, 1).is_err(),
                "{} L{level}",
                t.name
            );
            continue;
        }
        windows += check_level_windows(rng, archive, record, level);
    }
    windows
}

/// Expert rows: decode then multiply equals oracle rows then multiply.
fn check_expert_rows(archive: (&PathBuf, &[u8]), experts: &KarNestedRecord) {
    let (path, image) = archive;
    let x: Vec<f32> = (0..20).map(|i| (i as f32 - 9.5) / 8.0).collect();
    for level in MIN_LEVEL..=MAX_LEVEL {
        for expert in 0..3u64 {
            let (first_row, rows) = expert_rows(experts, expert).unwrap();
            let plan = plan_rows(experts, level, first_row, rows).unwrap();
            let packet = stage_packet(&plan.window, image).unwrap();
            let mut weights = vec![0f32; 140];
            assert_eq!(kernel_decode(&plan.window.params, &packet, &mut weights), 0);
            let oracle = kar::decode_tensor_range(
                path,
                experts.name.as_str(),
                level,
                (expert * 140) as usize,
                140,
            )
            .unwrap();
            let mut got = vec![0f32; 7];
            let mut want = vec![0f32; 7];
            assert_eq!(kernel_multiply(&weights, &x, MultiplyDims::new(20, 7, 1), &mut got), 0);
            assert_eq!(kernel_multiply(&oracle, &x, MultiplyDims::new(20, 7, 1), &mut want), 0);
            assert_eq!(bits(&got), bits(&want));
        }
    }
}

#[test]
fn kernel_model_matches_file_backed_oracle_on_writer_archives() {
    let mut rng = Rng(0x600d_c0de_1234_5678);
    let synthetic = synthetic_tensors();
    let encoded: Vec<Encoded> = synthetic.iter().map(|t| encode(&mut rng, t)).collect();
    let path = temp_path("main");
    write_synthetic_archive(&path, &synthetic, &encoded);
    let image = fs::read(&path).unwrap();
    let inspection = KarInspection::inspect(fs::File::open(&path).unwrap()).unwrap();

    // Directory parsing: NESTED only, RAW refused by name.
    let records = inspection.nested_records().unwrap();
    assert_eq!(records.len(), 3);
    assert!(inspection.nested_record("output_norm.weight").is_err());
    assert!(inspection.nested_record("absent").is_err());

    let archive = (&path, image.as_slice());
    let mut windows = 0usize;
    for pair in records.iter().zip(&synthetic) {
        windows += check_record_windows(&mut rng, archive, pair);
    }
    assert!(windows > 300);
    check_expert_rows(archive, &records[0]);
    fs::remove_file(path).unwrap();
}
