//! Randomized proof that the kernel's index math reproduces the CPU decode
//! oracle (a literal transcription of `kar_codec::decode_range` fed by the
//! inspector's `decode_record_range` byte arithmetic) on synthetic records.
//! Nothing here touches a GPU, a physical archive, or the model-quality gate.
use super::*;

// ------------------------------------------------------------------ rng
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*; deterministic, fixed seeds only.
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn range(&mut self, lo: u64, hi_inclusive: u64) -> u64 {
        lo + self.below(hi_inclusive - lo + 1)
    }
    fn finite_f16(&mut self) -> u16 {
        loop {
            let bits = (self.next() >> 20) as u16;
            if !nonfinite_f16(bits) {
                return bits;
            }
        }
    }
}

// -------------------------------------------------------------- fixture
const SECTION_OFFSET: u64 = 256;

struct Fixture {
    archive: Vec<u8>,
    record: KarNestedRecord,
    n_padded: usize,
}

fn round16(value: u64) -> u64 {
    round_up(value, 16)
}

/// Byte layout of one synthetic section.
struct Geometry {
    n_elements: u64,
    n_padded: u64,
    group: u32,
    stored: u8,
    levels: (u8, u8),
    scales_bytes: u64,
    books_offset: u64,
    books_bytes: u64,
    planes_offset: u64,
    stride: u64,
    section_end: u64,
}

fn geometry(dims: &[u64], group: u32, stored: u8, levels: (u8, u8)) -> Geometry {
    let n_elements: u64 = dims.iter().product();
    let n_padded = n_elements.div_ceil(u64::from(group)) * u64::from(group);
    let scales_bytes = n_padded / u64::from(group) * 2;
    let books_offset = round16(SECTION_OFFSET + scales_bytes);
    let books_bytes = (1u64 << (u32::from(stored) + 2)) - 4;
    let planes_offset = round16(books_offset + books_bytes);
    let stride = round16(n_padded / 32 * 4);
    let section_end = planes_offset + u64::from(stored) * stride;
    Geometry {
        n_elements,
        n_padded,
        group,
        stored,
        levels,
        scales_bytes,
        books_offset,
        books_bytes,
        planes_offset,
        stride,
        section_end,
    }
}

/// Random bytes everywhere, then random finite scales and books.
fn random_archive(rng: &mut Rng, g: &Geometry) -> Vec<u8> {
    let mut archive: Vec<u8> = (0..g.section_end).map(|_| rng.next() as u8).collect();
    for s in 0..(g.scales_bytes / 2) as usize {
        let at = SECTION_OFFSET as usize + 2 * s;
        archive[at..at + 2].copy_from_slice(&rng.finite_f16().to_le_bytes());
    }
    for e in 0..(g.books_bytes / 2) as usize {
        let at = g.books_offset as usize + 2 * e;
        archive[at..at + 2].copy_from_slice(&rng.finite_f16().to_le_bytes());
    }
    archive
}

fn nested_record(name: &str, dims: &[u64], g: &Geometry) -> KarNestedRecord {
    KarNestedRecord {
        name: name.into(),
        dimensions: dims.to_vec(),
        n_elements: g.n_elements,
        n_padded: g.n_padded,
        group: g.group,
        planes_stored: g.stored,
        planes_min: g.levels.0,
        planes_max: g.levels.1,
        nesting: 0,
        section_offset: SECTION_OFFSET,
        section_bytes: g.section_end - SECTION_OFFSET,
        scales_offset: SECTION_OFFSET,
        scales_bytes: g.scales_bytes,
        books_offset: g.books_offset,
        books_bytes: g.books_bytes,
        planes_offset: g.planes_offset,
        plane_stride_bytes: g.stride as u32,
    }
}

/// Build a section laid out exactly as the inspector's formulas require, with
/// random finite scales/books/planes and random garbage in every padding gap.
/// The nested shape of a fixture: the group size, the planes stored and the dial range (`min..=max` planes).
#[derive(Clone, Copy)]
struct Nesting {
    group: u32,
    stored: u8,
    min: u8,
    max: u8,
}

impl Nesting {
    /// The nested shape: group size, planes stored and the dial range.
    fn new(group: u32, stored: u8, min: u8, max: u8) -> Self {
        Self { group, stored, min, max }
    }
}

fn fixture(rng: &mut Rng, name: &str, dims: &[u64], nesting: Nesting) -> Fixture {
    let Nesting { group, stored, min, max } = nesting;
    let g = geometry(dims, group, stored, (min, max));
    let archive = random_archive(rng, &g);
    // Plane words stay random, padding bytes after them stay garbage.
    let record = nested_record(name, dims, &g);
    record.validate().unwrap();
    Fixture { archive, record, n_padded: g.n_padded as usize }
}

fn oracle_geometry_is_valid(group: usize, planes: &[&[u32]], book: &[u16]) -> bool {
    !(group == 0
        || group > 1024
        || !group.is_multiple_of(32)
        || !(1..=16).contains(&planes.len())
        || book.len() != 1usize << planes.len())
}

fn oracle_has_nonfinite(scales: &[u16], book: &[u16], group: usize, span: std::ops::Range<usize>) -> bool {
    scales[span.start / group..span.end.div_ceil(group)].iter().any(|bits| bits & 0x7c00 == 0x7c00)
        || book.iter().any(|bits| bits & 0x7c00 == 0x7c00)
}

// --------------------------------------------------------------- oracle
/// `control-plane/src/kar_codec.rs::decode_range`, transcribed.
fn oracle_decode_range(
    source: &crate::kar::DecodeSource<'_>,
    start: usize,
    output: &mut [f32],
) -> std::result::Result<(), String> {
    let crate::kar::DecodeSource { scales, book, planes, group } = *source;
    let group = usize::from(group);
    if !oracle_geometry_is_valid(group, planes, book) {
        return Err("invalid KAR decoder geometry or book".into());
    }
    let padded = scales.len() * group;
    let end = start + output.len();
    if end > padded || planes.iter().any(|plane| plane.len() != padded / 32) {
        return Err("KAR decoder range or plane length is invalid".into());
    }
    if oracle_has_nonfinite(scales, book, group, start..end) {
        return Err("KAR decoder received non-finite f16 data".into());
    }
    for (relative, value) in output.iter_mut().enumerate() {
        *value = oracle_element(scales, book, planes, group, start + relative);
    }
    Ok(())
}

/// One decoded element: the book entry its plane bits select, scaled by its group.
fn oracle_element(scales: &[u16], book: &[u16], planes: &[&[u32]], group: usize, position: usize) -> f32 {
    let mut index = 0usize;
    for plane in planes {
        let bit = (plane[position / 32] >> (position % 32)) & 1;
        index = (index << 1) | bit as usize;
    }
    f16_to_f32(book[index]) * f16_to_f32(scales[position / group])
}

fn region(archive: &[u8], offset: u64, len: usize) -> &[u8] {
    &archive[offset as usize..offset as usize + len]
}

/// The little-endian words of `bytes`.
fn words_u16(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

/// The byte windows `oracle` reads: the groups covering the range, and the base element of the first.
struct OracleWindow {
    base_group: usize,
    end_group: usize,
    base_element: usize,
    local_padded: usize,
}

fn oracle_window(r: &KarNestedRecord, start: usize, count: usize) -> OracleWindow {
    let group_size = r.group as usize;
    let end = start + count;
    let base_group = start / group_size;
    let end_group = end.div_ceil(group_size);
    let base_element = base_group * group_size;
    let local_padded = (end_group - base_group) * group_size;
    assert!(base_element + local_padded <= r.n_padded as usize);
    OracleWindow { base_group, end_group, base_element, local_padded }
}

fn oracle_planes(archive: &[u8], r: &KarNestedRecord, level: u8, w: &OracleWindow) -> Vec<Vec<u32>> {
    let plane_bytes = w.local_padded / 32 * 4;
    let plane_base = (w.base_element / 32 * 4) as u64;
    (0..u64::from(level))
        .map(|plane| {
            region(archive, r.planes_offset + plane * u64::from(r.plane_stride_bytes) + plane_base, plane_bytes)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        })
        .collect()
}

/// `model-format/src/kar.rs::decode_record_range` byte arithmetic, over an
/// in-memory archive instead of a file.
fn oracle(
    archive: &[u8],
    r: &KarNestedRecord,
    level: u8,
    start: usize,
    count: usize,
) -> std::result::Result<Vec<f32>, String> {
    let w = oracle_window(r, start, count);
    let scales =
        words_u16(region(archive, r.scales_offset + w.base_group as u64 * 2, (w.end_group - w.base_group) * 2));
    let book_offset = r.books_offset + (1u64 << (u32::from(level) + 1)) - 4;
    let book = words_u16(region(archive, book_offset, (1usize << level) * 2));
    let planes = oracle_planes(archive, r, level, &w);
    let refs: Vec<&[u32]> = planes.iter().map(Vec::as_slice).collect();
    let mut out = vec![0f32; count];
    let source = crate::kar::DecodeSource { scales: &scales, book: &book, planes: &refs, group: r.group as u16 };
    oracle_decode_range(&source, start - w.base_element, &mut out)?;
    Ok(out)
}

fn run_kernel(f: &Fixture, level: u8, start: u64, count: u64) -> (WindowPlan, Vec<f32>, u32) {
    let plan = plan_window(&f.record, level, start, count).unwrap();
    let packet = stage_packet(&plan, &f.archive).unwrap();
    let mut out = vec![f32::from_bits(0xdead_beef); plan.count as usize];
    let status = kernel_decode(&plan.params, &packet, &mut out);
    (plan, out, status)
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{context}: element {i}");
    }
}

// ------------------------------------------------- records beyond 2^32 elements
/// Deterministic archive bytes for a record far too large to allocate. Scale
/// and book regions are forced finite; everything else is hash noise.
struct VirtualArchive<'a> {
    r: &'a KarNestedRecord,
}
impl VirtualArchive<'_> {
    fn byte(&self, offset: u64) -> u8 {
        let mut h = offset.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0;
        h ^= h >> 29;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 32;
        let r = self.r;
        let in_f16 = (r.scales_offset..r.scales_offset + r.scales_bytes).contains(&offset)
            || (r.books_offset..r.books_offset + r.books_bytes).contains(&offset);
        let byte = h as u8;
        // f16 little endian: odd offsets (relative to the region) hold the
        // exponent's top bits; clearing bit 2 keeps the exponent below 31.
        let relative = if offset >= r.books_offset { offset - r.books_offset } else { offset - r.scales_offset };
        if in_f16 && relative % 2 == 1 { byte & 0xbb } else { byte }
    }
}
impl crate::kar_levels::RangeSource for VirtualArchive<'_> {
    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> std::result::Result<(), crate::kar::KarError> {
        let end = offset + out.len() as u64;
        let r = self.r;
        if end > r.section_offset + r.section_bytes {
            return Err(crate::kar::KarError::Range("virtual read escapes the section"));
        }
        for (i, b) in out.iter_mut().enumerate() {
            *b = self.byte(offset + i as u64);
        }
        Ok(())
    }
}

/// Direct per-element decode from the format definition, in u64/u128 only.
fn direct_element(v: &VirtualArchive<'_>, level: u8, element: u64) -> f32 {
    let r = v.r;
    let mut code = 0usize;
    for plane in 0..u64::from(level) {
        let at = r.planes_offset + plane * u64::from(r.plane_stride_bytes) + (element / 32) * 4 + (element % 32) / 8;
        code = (code << 1) | usize::from((v.byte(at) >> (element % 8)) & 1);
    }
    let scale_at = r.scales_offset + 2 * (element / u64::from(r.group));
    let scale = u16::from_le_bytes([v.byte(scale_at), v.byte(scale_at + 1)]);
    let book_at = r.books_offset + ((1u64 << level) - 2) * 2 + 2 * code as u64;
    let book = u16::from_le_bytes([v.byte(book_at), v.byte(book_at + 1)]);
    f16_to_f32(book) * f16_to_f32(scale)
}

mod corrupt_launch_parameters_fail_closed;
mod f16_widening_matches_exact_reference;
mod swiglu_model_matches_silu_times;
