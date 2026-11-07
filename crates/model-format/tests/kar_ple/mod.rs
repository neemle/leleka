//! Independent SDET161 KAR2 bytes. These miniature archives never qualify a
//! serving capability, an immutable deployment source, or a physical model.
use super::*;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const NAMES: &[u8] = b"fixture.part0\0fixture.part1\0";
const SCALES: [u16; 5] = [0x3c00, 0x4000, 0x3800, 0xbc00, 0x0001];
const BOOKS: [[u16; 4]; 2] = [[0xc000, 0xb800, 0x3800, 0x4000], [0xc400, 0xbc00, 0x3c00, 0x4400]];
// Literal expected binary32 products, fixed before candidate implementation.
const EXPECTED: [[u32; 4]; 5] = [
    [0xc0000000, 0xbf000000, 0x3f000000, 0x40000000],
    [0xc0800000, 0xbf800000, 0x3f800000, 0x40800000],
    [0xbf800000, 0xbe800000, 0x3e800000, 0x3f800000],
    [0x40000000, 0x3f000000, 0xbf000000, 0xc0000000],
    [0xb4000000, 0xb3000000, 0x33000000, 0x34000000],
];
fn put16(b: &mut [u8], at: usize, value: u16) {
    b[at..at + 2].copy_from_slice(&value.to_le_bytes());
}
fn put32(b: &mut [u8], at: usize, value: u32) {
    b[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, value: u64) {
    b[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
fn oracle_crc(bytes: &[u8]) -> u32 {
    let mut remainder = 0xffff_ffffu32;
    for byte in bytes {
        remainder ^= u32::from(*byte);
        for _ in 0..8 {
            remainder = (remainder >> 1) ^ if remainder & 1 == 0 { 0 } else { 0xedb8_8320 };
        }
    }
    !remainder
}
fn header_crc(b: &mut [u8]) {
    put32(b, 192, oracle_crc(&b[..192]));
}
fn directory_digest(b: &mut [u8]) {
    let mut hash = Sha256::new();
    hash.update(&b[640..640 + NAMES.len()]);
    hash.update(&b[256..640]);
    b[160..192].copy_from_slice(&hash.finalize());
    header_crc(b);
}
fn payload_integrity(b: &mut [u8]) {
    put32(b, 256 + 108, oracle_crc(&b[768..1024]));
    put32(b, 448 + 108, oracle_crc(&b[1024..1280]));
    directory_digest(b);
}
fn tiny_header(b: &mut [u8]) {
    b[..8].copy_from_slice(b"KARCHIV2");
    for (at, v) in [(8, 2), (12, 0x04030201), (16, 256), (20, 192), (32, 2)] {
        put32(b, at, v);
    }
    for (at, v) in [
        (24, 256),
        (40, 640),
        (48, NAMES.len() as u64),
        (56, 768),
        (64, 1280),
        (72, 480),
        (80, 1200),
        (88, 480),
        (120, 320_001_536 * 640),
    ] {
        put64(b, at, v);
    }
    b[96..104].copy_from_slice(&(1280f64 * 8.0 / 480.0).to_le_bytes());
    b[104..107].copy_from_slice(&[1, 2, 1]);
    b[128..160].fill(0x11);
    b[640..640 + NAMES.len()].copy_from_slice(NAMES);
}

/// Where one partition's directory record and sections sit in the tiny archive.
struct TinyPart {
    part: usize,
    record: usize,
    rows: u64,
    section: u64,
    books: u64,
    planes: u64,
    stride: usize,
}

fn tiny_record(b: &mut [u8], p: &TinyPart) {
    let (part, record, rows) = (p.part, p.record, p.rows);
    put32(b, record, part as u32 * 14);
    put16(b, record + 4, 13);
    b[record + 6] = 2;
    for (at, v) in [
        (8, 160),
        (16, rows),
        (24, 1),
        (32, 1),
        (48, rows * 160),
        (56, rows * 160),
        (64, p.section),
        (72, rows * 10),
        (80, p.books),
        (88, 12),
        (96, p.planes),
        (112, p.section),
        (120, 256),
        (160, part as u64 * 1280),
    ] {
        put64(b, record + at, v);
    }
    b[record + 42..record + 45].copy_from_slice(&[2, 1, 2]);
    put16(b, record + 46, 32);
    put32(b, record + 104, p.stride as u32);
    b[record + 128..record + 160].fill(0x22 + part as u8);
}

fn tiny_section(b: &mut [u8], p: &TinyPart) {
    let (books, section, planes, stride) = (p.books, p.section, p.planes, p.stride);
    put16(b, books as usize, 0xbc00);
    put16(b, books as usize + 2, 0x3c00);
    for (i, word) in BOOKS[p.part].iter().enumerate() {
        put16(b, books as usize + 4 + i * 2, *word);
    }
    for row in 0..p.rows as usize {
        for (i, scale) in SCALES.iter().enumerate() {
            put16(b, section as usize + row * 10 + i * 2, *scale);
        }
        for group in 0..5 {
            put32(b, planes as usize + row * 20 + group * 4, 0xcccc_cccc);
            put32(b, planes as usize + stride + row * 20 + group * 4, 0xaaaa_aaaa);
        }
    }
}

pub(super) fn tiny_archive() -> Vec<u8> {
    let mut b = vec![0u8; 1280];
    tiny_header(&mut b);
    for p in [
        TinyPart { part: 0, record: 256, rows: 2, section: 768, books: 800, planes: 816, stride: 48 },
        TinyPart { part: 1, record: 448, rows: 1, section: 1024, books: 1040, planes: 1056, stride: 32 },
    ] {
        tiny_record(&mut b, &p);
        tiny_section(&mut b, &p);
    }
    payload_integrity(&mut b);
    b
}
struct Fixture {
    directory: PathBuf,
    path: PathBuf,
}
impl Fixture {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/stra161-kar-sdet"));
        let directory =
            base.join(format!("kar-ple-fixture-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("synthetic.kar");
        std::fs::write(&path, bytes).unwrap();
        Self { directory, path }
    }
    fn inspect(&self) -> KarInspection {
        KarInspection::inspect(File::open(&self.path).unwrap()).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.directory).unwrap();
    }
}
fn f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 31;
    let fraction = u32::from(bits & 1023);
    if exponent == 0 {
        let value = (fraction as f32) * 2f32.powi(-24);
        return if sign == 0 { value } else { -value };
    }
    if exponent == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (fraction << 13));
    }
    f32::from_bits(sign | ((u32::from(exponent) + 112) << 23) | (fraction << 13))
}
fn scalar(
    scales: &[u16],
    book: &[u16],
    planes: &[&[u32]],
    group: u16,
    start: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if group != 32 || planes.len() != 2 || book.len() != 4 || scales.iter().chain(book).any(|w| w & 0x7c00 == 0x7c00) {
        return Err("independent finite L2 oracle domain".into());
    }
    for (i, value) in out.iter_mut().enumerate() {
        let at = start + i;
        let low = (planes[1][at / 32] >> (at % 32)) & 1;
        let high = (planes[0][at / 32] >> (at % 32)) & 1;
        *value = f16(book[(2 * high + low) as usize]) * f16(scales[at / 32]);
    }
    Ok(())
}
fn unexpected_decoder(_: &[u16], _: &[u16], _: &[&[u32]], _: u16, _: usize, _: &mut [f32]) -> Result<(), String> {
    panic!("invalid range reached scalar decoder")
}
fn profile(bytes: &[u8]) -> KarPleProfileSpec {
    KarPleProfileSpec {
        archive_bytes: bytes.len() as u64,
        archive_sha256: Sha256::digest(bytes).into(),
        provenance_sha256: [0x33; 32],
        virtual_f32_bytes: 320_001_536 * 640,
        virtual_f32_sha256: [0x11; 32],
        native_shard_sha256: [[0x44; 32], [0x55; 32]],
        parts: vec![KarPlePartProvenance {
            name: "fixture.part0".into(),
            row_base: 0,
            row_count: 320_001_536,
            derived_f32_offset: 0,
            derived_f32_sha256: [0x22; 32],
        }],
    }
}
fn refused(bytes: &[u8]) -> String {
    let f = Fixture::new(bytes);
    match KarInspection::inspect(File::open(&f.path).unwrap()) {
        Ok(_) => panic!("malformed bytes admitted"),
        Err(e) => e.to_string(),
    }
}
impl KarInspection {
    /// Fuzz helper: the file-backed CPU oracle with the test's L2 decoder, or
    /// `None` when that decoder's finite-domain refuses the window.
    fn clone_decode_for_fuzz(&self, name: &str, level: u8, start: usize, count: usize) -> Option<Vec<f32>> {
        let index = self.sources.iter().position(|s| s.name == name)?;
        let record: [u8; RECORD_BYTES] =
            self.directory[index * RECORD_BYTES..(index + 1) * RECORD_BYTES].try_into().ok()?;
        let mut file = self.file.try_clone().ok()?;
        decode_record_range(&mut file, &record, level, start, count, scalar).ok()
    }
}

mod fused_integrity_scan_preserves_crc;
mod literal_rows_and_partition_books;
