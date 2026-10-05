//! Bounded KAR-2 metadata inspector. Payload CRC validation and decoding are separate work.

use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Component, Path},
};

use sha2::{Digest, Sha256};

use crate::{kar_codec, model::Manifest};

const HEADER_BYTES: usize = 256;
const RECORD_BYTES: usize = 192;
const MAX_TENSORS: usize = 100_000;
const MAX_NAMES: usize = 64 * 1024 * 1024;

#[derive(Debug, PartialEq)]
pub struct Summary {
    pub archive_bytes: u64,
    pub tensor_count: u32,
    pub total_elements: u64,
    pub source_total_elements: u64,
    pub accounted_bpw: f64,
    pub source_digest: [u8; 32],
    pub source_bytes: u64,
    pub max_planes: u8,
}

#[derive(Debug)]
pub struct TensorSource {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub dtype: u8,
    pub digest: [u8; 32],
    pub offset: u64,
    pub section_bytes: u64,
    pub storage_class: u8,
    pub n_elements: u64,
    pub planes_min: u8,
    pub planes_max: u8,
    pub section_offset: u64,
    pub planes_offset: u64,
    pub plane_stride_bytes: u32,
}

impl TensorSource {
    /// The bytes libkar::kar_reserve stages for this record at the requested
    /// level. RAW records have no precision dial and always stage in full.
    pub fn gpu_resident_bytes(&self, level: u8) -> Result<u64, String> {
        if self.storage_class == 1 {
            return Ok(self.section_bytes);
        }
        if !(1..=8).contains(&level) || level < self.planes_min || level > self.planes_max {
            return Err(format!(
                "{}: KAR level {level} is outside its supported dial",
                self.name
            ));
        }
        self.planes_offset
            .checked_sub(self.section_offset)
            .and_then(|prefix| {
                prefix.checked_add(u64::from(level) * u64::from(self.plane_stride_bytes))
            })
            .filter(|bytes| *bytes <= self.section_bytes)
            .ok_or_else(|| format!("{}: invalid KAR GPU prefix size", self.name))
    }

    pub fn gpu_decode_bytes(&self) -> Result<u64, String> {
        self.n_elements
            .checked_mul(4)
            .ok_or_else(|| format!("{}: KAR F32 decode size overflow", self.name))
    }

    /// One-row output size for a geometrically addressable NESTED table.
    /// Whether the model can consume only selected rows is a separate question.
    pub fn gpu_one_row_decode_bytes(&self) -> Option<u64> {
        let row_len = *self.dimensions.first()?;
        if self.storage_class == 0
            && self.dimensions.len() >= 2
            && row_len.is_multiple_of(32)
            && row_len <= u32::MAX as u64
            && self.n_elements > row_len
            && self.n_elements.is_multiple_of(row_len)
        {
            row_len.checked_mul(4)
        } else {
            None
        }
    }
}

/// CPU quality oracle for repeated bounded reads from one verified archive.
/// Payload CRCs are checked once when opened; callers must keep the archive
/// immutable while this reader is alive.
pub struct VerifiedRangeDecoder {
    file: File,
    directory: Vec<u8>,
    names: Vec<u8>,
}

impl VerifiedRangeDecoder {
    pub fn open(path: &Path) -> Result<Self, String> {
        verify(path)?;
        Self::open_previously_verified(path)
    }

    /// Only for callers that have already verified the exact archive bytes.
    pub(crate) fn open_previously_verified(path: &Path) -> Result<Self, String> {
        inspect(path)?;
        let mut file = File::open(path).map_err(|error| error.to_string())?;
        let header = read_region(&mut file, 0, HEADER_BYTES)?;
        let directory_bytes = u64::from(u32_at(&header, 32)) * RECORD_BYTES as u64;
        let directory = read_region(
            &mut file,
            u64_at(&header, 24),
            usize::try_from(directory_bytes).map_err(|_| "KAR directory is too large")?,
        )?;
        let names = read_region(
            &mut file,
            u64_at(&header, 40),
            usize::try_from(u64_at(&header, 48)).map_err(|_| "KAR names are too large")?,
        )?;
        Ok(Self {
            file,
            directory,
            names,
        })
    }

    pub fn decode_range(
        &mut self,
        name: &str,
        level: u8,
        start: usize,
        count: usize,
    ) -> Result<Vec<f32>, String> {
        let record = *self.record(name)?;
        decode_record_range(&mut self.file, &record, level, start, count)
    }

    pub fn element_count(&self, name: &str) -> Result<usize, String> {
        usize::try_from(u64_at(self.record(name)?, 48))
            .map_err(|_| "KAR tensor is too large".into())
    }

    fn record(&self, name: &str) -> Result<&[u8; RECORD_BYTES], String> {
        let (records, _) = self.directory.as_chunks::<RECORD_BYTES>();
        records
            .iter()
            .find(|record| {
                let start = u32_at(*record, 0) as usize;
                let end = start + u16_at(*record, 4) as usize;
                self.names.get(start..end) == Some(name.as_bytes())
            })
            .ok_or_else(|| format!("KAR tensor not found: {name}"))
    }
}

pub fn inspect(path: &Path) -> Result<Summary, String> {
    let (summary, _, _, _) = inspect_inner(path)?;
    Ok(summary)
}

pub fn inspect_with_sources(path: &Path) -> Result<(Summary, Vec<TensorSource>), String> {
    let (summary, _, _, sources) = inspect_inner(path)?;
    Ok((summary, sources))
}

pub fn verify(path: &Path) -> Result<Summary, String> {
    Ok(verify_with_sources(path)?.0)
}

/// Independently reconstruct one bounded nested tensor from the archived bytes.
/// This is a CPU validation path for preview archives, not a serving decoder.
pub fn decode_preview_tensor(path: &Path, name: &str, level: u8) -> Result<Vec<f32>, String> {
    decode_tensor_inner(path, name, level, 0, None)
}

/// Decode at most one million values from an arbitrary offset of a nested
/// tensor. Only the relevant scales and plane words are read into memory.
/// This is a CPU quality oracle, not a serving implementation.
pub fn decode_tensor_range(
    path: &Path,
    name: &str,
    level: u8,
    start: usize,
    count: usize,
) -> Result<Vec<f32>, String> {
    decode_tensor_inner(path, name, level, start, Some(count))
}

/// CPU parity oracle for one CUDA row-gather request. The entire archive is
/// verified before the bounded row is decoded.
pub fn decode_tensor_row(
    path: &Path,
    name: &str,
    level: u8,
    row_id: u32,
) -> Result<Vec<f32>, String> {
    let (_, records) = inspect_with_sources(path)?;
    let record = records
        .iter()
        .find(|record| record.name == name)
        .ok_or_else(|| format!("KAR tensor not found: {name}"))?;
    let row_len = usize::try_from(
        *record
            .dimensions
            .first()
            .ok_or("KAR tensor has no dimensions")?,
    )
    .map_err(|_| "KAR row length is too large")?;
    if record.storage_class != 0
        || row_len == 0
        || !row_len.is_multiple_of(32)
        || row_len > 1_000_000
    {
        return Err("CUDA row gather requires a compressed record with a row length divisible by 32 and at most one million values".into());
    }
    let start = (row_id as usize)
        .checked_mul(row_len)
        .ok_or("KAR row offset overflow")?;
    if start
        .checked_add(row_len)
        .is_none_or(|end| end as u64 > record.n_elements)
    {
        return Err("KAR row ID exceeds tensor bounds".into());
    }
    decode_tensor_range(path, name, level, start, row_len)
}

fn decode_tensor_inner(
    path: &Path,
    name: &str,
    level: u8,
    start: usize,
    count: Option<usize>,
) -> Result<Vec<f32>, String> {
    let mut decoder = VerifiedRangeDecoder::open(path)?;
    let count = count.map_or_else(|| decoder.element_count(name), Ok)?;
    decoder.decode_range(name, level, start, count)
}

fn decode_record_range(
    file: &mut File,
    record: &[u8; RECORD_BYTES],
    level: u8,
    start: usize,
    count: usize,
) -> Result<Vec<f32>, String> {
    let elements = usize::try_from(u64_at(record, 48)).map_err(|_| "KAR tensor is too large")?;
    let end = start
        .checked_add(count)
        .ok_or("KAR decode range overflow")?;
    if count == 0 || count > 1_000_000 || end > elements {
        return Err("CPU KAR decoder requires 1..=1,000,000 values within tensor bounds".into());
    }
    if record[7] == 1 {
        if record[41] != 0 {
            return Err("CPU quality oracle only supports RAW F32 tensors".into());
        }
        let offset = u64_at(record, 112)
            .checked_add(
                (start as u64)
                    .checked_mul(4)
                    .ok_or("KAR raw offset overflow")?,
            )
            .ok_or("KAR raw offset overflow")?;
        let bytes = read_region(
            file,
            offset,
            count.checked_mul(4).ok_or("KAR raw byte count overflow")?,
        )?;
        return Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect());
    }
    let stored = record[42];
    if level == 0 || level > stored {
        return Err(format!("KAR tensor stores 1..={stored} levels"));
    }
    let group = u16_at(record, 46);
    let group_size = usize::from(group);
    if group_size == 0 {
        return Err("KAR group is zero".into());
    }
    let padded = usize::try_from(u64_at(record, 56)).map_err(|_| "KAR tensor is too large")?;
    let base_group = start / group_size;
    let end_group = end.div_ceil(group_size);
    let base_element = base_group
        .checked_mul(group_size)
        .ok_or("KAR decode base overflow")?;
    let local_padded = (end_group - base_group)
        .checked_mul(group_size)
        .ok_or("KAR decode padded size overflow")?;
    if base_element
        .checked_add(local_padded)
        .is_none_or(|end| end > padded)
    {
        return Err("KAR decode range exceeds padded tensor".into());
    }
    let scale_bytes = read_region(
        file,
        u64_at(record, 64)
            .checked_add(
                (base_group as u64)
                    .checked_mul(2)
                    .ok_or("KAR scale offset overflow")?,
            )
            .ok_or("KAR scale offset overflow")?,
        (end_group - base_group)
            .checked_mul(2)
            .ok_or("KAR scale byte count overflow")?,
    )?;
    let scales = scale_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect::<Vec<_>>();
    let book_offset = u64_at(record, 80)
        .checked_add((1u64 << (u32::from(level) + 1)) - 4)
        .ok_or("KAR book offset overflow")?;
    let book_bytes = read_region(file, book_offset, (1usize << level) * 2)?;
    let book = book_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect::<Vec<_>>();
    let plane_stride = u64::from(u32_at(record, 104));
    let plane_bytes = local_padded / 32 * 4;
    let plane_base = u64::try_from(
        (base_element / 32)
            .checked_mul(4)
            .ok_or("KAR plane offset overflow")?,
    )
    .map_err(|_| "KAR plane offset overflow")?;
    let mut planes = Vec::with_capacity(usize::from(level));
    for plane in 0..u64::from(level) {
        let offset = u64_at(record, 96)
            .checked_add(
                plane
                    .checked_mul(plane_stride)
                    .ok_or("KAR plane offset overflow")?,
            )
            .and_then(|offset| offset.checked_add(plane_base))
            .ok_or("KAR plane offset overflow")?;
        let bytes = read_region(file, offset, plane_bytes)?;
        planes.push(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect::<Vec<_>>(),
        );
    }
    let plane_refs = planes.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let mut output = vec![0.0f32; count];
    kar_codec::decode_range(
        &scales,
        &book,
        &plane_refs,
        group,
        start - base_element,
        &mut output,
    )?;
    Ok(output)
}

pub fn f32_fnv1a64(values: &[f32]) -> u64 {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

pub fn verify_with_sources(path: &Path) -> Result<(Summary, Vec<TensorSource>), String> {
    let (summary, mut file, sections, sources) = inspect_inner(path)?;
    let mut buffer = vec![0; 8 * 1024 * 1024];
    for (index, section) in sections.iter().enumerate() {
        file.seek(SeekFrom::Start(section.offset))
            .map_err(|error| error.to_string())?;
        let mut remaining = section.bytes;
        let mut crc = !0u32;
        while remaining > 0 {
            let length = remaining.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..length])
                .map_err(|error| error.to_string())?;
            crc = crc32_step(crc, &buffer[..length]);
            remaining -= length as u64;
        }
        if !crc != section.crc32 {
            return Err(format!("KAR tensor {index} payload CRC-32 mismatch"));
        }
    }
    Ok((summary, sources))
}

pub fn verify_source_files(
    summary: &Summary,
    manifest: &Manifest,
    source_dir: &Path,
) -> Result<(), String> {
    let mut files = manifest.files.iter().collect::<Vec<_>>();
    if files.is_empty() {
        return Err("source manifest has no files".into());
    }
    files.sort_unstable_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    let mut combined = Sha256::new();
    let mut total = 0u64;
    let mut buffer = vec![0; 8 * 1024 * 1024];
    for entry in files {
        let mut components = Path::new(&entry.name).components();
        if !matches!(components.next(), Some(Component::Normal(_))) || components.next().is_some() {
            return Err("source manifest contains an invalid file name".into());
        }
        let mut file = File::open(source_dir.join(&entry.name))
            .map_err(|error| format!("{}: {error}", entry.name))?;
        let size = file.metadata().map_err(|error| error.to_string())?.len();
        if size != entry.size {
            return Err(format!("{}: source size differs from manifest", entry.name));
        }
        total = total
            .checked_add(size)
            .ok_or("source byte count overflow")?;
        let mut individual = Sha256::new();
        loop {
            let read = file.read(&mut buffer).map_err(|error| error.to_string())?;
            if read == 0 {
                break;
            }
            individual.update(&buffer[..read]);
            combined.update(&buffer[..read]);
        }
        if hex::encode(individual.finalize()) != entry.sha256.to_ascii_lowercase() {
            return Err(format!(
                "{}: source SHA-256 differs from manifest",
                entry.name
            ));
        }
    }
    if total != summary.source_bytes || combined.finalize().as_slice() != summary.source_digest {
        return Err("KAR source identity differs from verified manifest shards".into());
    }
    Ok(())
}

struct Section {
    offset: u64,
    bytes: u64,
    crc32: u32,
}

fn inspect_inner(path: &Path) -> Result<(Summary, File, Vec<Section>, Vec<TensorSource>), String> {
    let mut file = File::open(path).map_err(|error| error.to_string())?;
    let file_bytes = file.metadata().map_err(|error| error.to_string())?.len();
    let header = read_region(&mut file, 0, HEADER_BYTES)?;
    if &header[0..8] != b"KARCHIV2" || u32_at(&header, 8) != 2 {
        return Err("unsupported KAR archive magic or version".into());
    }
    if u32_at(&header, 12) != 0x04030201
        || u32_at(&header, 16) != HEADER_BYTES as u32
        || u32_at(&header, 20) != RECORD_BYTES as u32
    {
        return Err("invalid KAR byte order or record size".into());
    }
    if crc32(&header[..192]) != u32_at(&header, 192) {
        return Err("KAR header CRC-32 mismatch".into());
    }
    let directory_offset = u64_at(&header, 24);
    let tensor_count = u32_at(&header, 32);
    let string_offset = u64_at(&header, 40);
    let string_bytes = u64_at(&header, 48);
    let payload_offset = u64_at(&header, 56);
    let archive_bytes = u64_at(&header, 64);
    let total_elements = u64_at(&header, 72);
    let payload_bits = u64_at(&header, 80);
    let source_total_elements = u64_at(&header, 88);
    let source_bytes = u64_at(&header, 120);
    let accounted_bpw = f64::from_le_bytes(header[96..104].try_into().unwrap());
    let mut source_digest = [0; 32];
    source_digest.copy_from_slice(&header[128..160]);
    if archive_bytes != file_bytes || archive_bytes < HEADER_BYTES as u64 {
        return Err("KAR archive length mismatch".into());
    }
    if tensor_count == 0 || tensor_count as usize > MAX_TENSORS || string_bytes > MAX_NAMES as u64 {
        return Err("KAR metadata exceeds bounded inspector limits".into());
    }
    if u32_at(&header, 36) != 0
        || header[106] != 1
        || total_elements == 0
        || total_elements > source_total_elements
        || source_bytes == 0
    {
        return Err("invalid KAR flags, digest algorithm, or element counts".into());
    }
    let expected_bpw = archive_bytes as f64 * 8.0 / total_elements as f64;
    if !accounted_bpw.is_finite()
        || ((accounted_bpw - expected_bpw) / expected_bpw).abs() > 2f64.powi(-40)
    {
        return Err("KAR accounted_bpw does not match archive size".into());
    }
    let directory_bytes = (tensor_count as u64)
        .checked_mul(RECORD_BYTES as u64)
        .ok_or("KAR directory length overflow")?;
    let directory_end = directory_offset
        .checked_add(directory_bytes)
        .ok_or("KAR directory overflow")?;
    let string_end = string_offset
        .checked_add(string_bytes)
        .ok_or("KAR string table overflow")?;
    if !directory_offset.is_multiple_of(64)
        || !string_offset.is_multiple_of(64)
        || !payload_offset.is_multiple_of(256)
        || directory_offset < HEADER_BYTES as u64
        || directory_end > string_offset
        || string_end > payload_offset
        || payload_offset > archive_bytes
    {
        return Err("invalid KAR metadata offsets or alignment".into());
    }
    let names = read_region(&mut file, string_offset, string_bytes as usize)?;
    let directory = read_region(&mut file, directory_offset, directory_bytes as usize)?;
    let mut digest = Sha256::new();
    digest.update(&names);
    digest.update(&directory);
    if digest.finalize().as_slice() != &header[160..192] {
        return Err("KAR directory digest mismatch".into());
    }

    let mut seen_names = HashSet::new();
    let mut elements_sum = 0u64;
    let mut bits_sum = 0u64;
    let mut previous_end = payload_offset;
    let mut min_planes = u8::MAX;
    let mut max_planes = 0u8;
    let mut sections = Vec::with_capacity(tensor_count as usize);
    let mut sources = Vec::with_capacity(tensor_count as usize);
    let (records, remainder) = directory.as_chunks::<RECORD_BYTES>();
    debug_assert!(remainder.is_empty());
    for record in records {
        let name_start = u32_at(record, 0) as usize;
        let name_len = u16_at(record, 4) as usize;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or("KAR name offset overflow")?;
        if name_end >= names.len() || names[name_end] != 0 {
            return Err("invalid KAR tensor name bounds".into());
        }
        let name = std::str::from_utf8(&names[name_start..name_end])
            .map_err(|_| "KAR tensor name is not UTF-8")?;
        if !seen_names.insert(name) {
            return Err("duplicate KAR tensor name".into());
        }
        let n_dims = record[6] as usize;
        let storage = record[7];
        if !(1..=4).contains(&n_dims) || storage > 1 || record[40] != 0 || record[41] > 2 {
            return Err("unsupported KAR tensor layout".into());
        }
        let dims = (0..4)
            .map(|index| u64_at(record, 8 + index * 8))
            .collect::<Vec<_>>();
        if dims[n_dims..].iter().any(|dim| *dim != 1) {
            return Err("invalid KAR unused dimension".into());
        }
        let product = dims[..n_dims]
            .iter()
            .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
            .ok_or("KAR tensor shape overflow")?;
        let n_elements = u64_at(record, 48);
        if product != n_elements || n_elements == 0 {
            return Err("KAR tensor element count mismatch".into());
        }
        elements_sum = elements_sum
            .checked_add(n_elements)
            .ok_or("KAR model element count overflow")?;
        let mut source_digest = [0u8; 32];
        source_digest.copy_from_slice(&record[128..160]);
        sources.push(TensorSource {
            name: name.to_owned(),
            dimensions: dims[..n_dims].to_vec(),
            dtype: record[41],
            digest: source_digest,
            offset: u64_at(record, 160),
            section_bytes: u64_at(record, 120),
            storage_class: storage,
            n_elements,
            planes_min: record[43],
            planes_max: record[44],
            section_offset: u64_at(record, 112),
            planes_offset: u64_at(record, 96),
            plane_stride_bytes: u32_at(record, 104),
        });
        let section_offset = u64_at(record, 112);
        let section_bytes = u64_at(record, 120);
        let section_end = section_offset
            .checked_add(section_bytes)
            .ok_or("KAR tensor section overflow")?;
        if section_offset != previous_end
            || !section_offset.is_multiple_of(256)
            || section_end > archive_bytes
        {
            return Err("KAR tensor sections are not contiguous or bounded".into());
        }
        previous_end = section_end;
        sections.push(Section {
            offset: section_offset,
            bytes: section_bytes,
            crc32: u32_at(record, 108),
        });
        if storage == 0 {
            let group = u16_at(record, 46) as u64;
            let planes = record[42];
            let n_padded = u64_at(record, 56);
            if group == 0
                || group > 1024
                || !group.is_multiple_of(32)
                || !(1..=16).contains(&planes)
                || record[43] == 0
                || record[43] > record[44]
                || record[44] > planes
                || record[45] > 1
            {
                return Err("invalid KAR nested tensor parameters".into());
            }
            let rounded = n_elements
                .div_ceil(group)
                .checked_mul(group)
                .ok_or("KAR padded count overflow")?;
            if n_padded != rounded {
                return Err("KAR padded tensor count mismatch".into());
            }
            let scales_offset = u64_at(record, 64);
            let scales_bytes = u64_at(record, 72);
            let books_offset = u64_at(record, 80);
            let books_bytes = u64_at(record, 88);
            let planes_offset = u64_at(record, 96);
            let stride = u32_at(record, 104) as u64;
            let expected_scales = (n_padded / group)
                .checked_mul(2)
                .ok_or("KAR scale count overflow")?;
            let expected_books = (1u64 << (planes as u32 + 2)) - 4;
            let plane_words_bytes = (n_padded / 32)
                .checked_mul(4)
                .ok_or("KAR plane size overflow")?;
            let expected_stride =
                round_up(plane_words_bytes, 16).ok_or("KAR plane stride overflow")?;
            let books_start = scales_offset
                .checked_add(scales_bytes)
                .and_then(|value| round_up(value, 16))
                .ok_or("KAR books offset overflow")?;
            let planes_start = books_offset
                .checked_add(books_bytes)
                .and_then(|value| round_up(value, 16))
                .ok_or("KAR planes offset overflow")?;
            if scales_offset != section_offset
                || scales_bytes != expected_scales
                || books_offset != books_start
                || books_bytes != expected_books
                || planes_offset != planes_start
                || stride != expected_stride
                || planes_offset
                    .checked_add(planes as u64 * stride)
                    .is_none_or(|end| end > section_end)
            {
                return Err("invalid KAR nested tensor section layout".into());
            }
            let tensor_bits = (planes as u64)
                .checked_mul(n_padded)
                .and_then(|bits| {
                    (n_padded / group)
                        .checked_mul(16)
                        .and_then(|scale_bits| bits.checked_add(scale_bits))
                })
                .ok_or("KAR tensor bit count overflow")?;
            bits_sum = bits_sum
                .checked_add(tensor_bits)
                .ok_or("KAR coded bit count overflow")?;
            min_planes = min_planes.min(record[43]);
            max_planes = max_planes.max(record[44]);
        } else {
            if record[42..48].iter().any(|value| *value != 0)
                || u64_at(record, 56) != n_elements
                || record[64..104].iter().any(|value| *value != 0)
                || u32_at(record, 104) != 0
            {
                return Err("invalid KAR raw tensor metadata".into());
            }
            let width = if record[41] == 0 { 4 } else { 2 };
            if section_bytes
                < n_elements
                    .checked_mul(width)
                    .ok_or("KAR raw tensor size overflow")?
            {
                return Err("KAR raw tensor section is too small".into());
            }
        }
    }
    if previous_end != archive_bytes
        || elements_sum != total_elements
        || bits_sum != payload_bits
        || header[104] != if min_planes == u8::MAX { 0 } else { min_planes }
        || header[105] != max_planes
    {
        return Err("KAR aggregate metadata mismatch".into());
    }
    let summary = Summary {
        archive_bytes,
        tensor_count,
        total_elements,
        source_total_elements,
        accounted_bpw,
        source_digest,
        source_bytes,
        max_planes,
    };
    Ok((summary, file, sections, sources))
}

fn read_region(file: &mut File, offset: u64, length: usize) -> Result<Vec<u8>, String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|error| error.to_string())?;
    let mut bytes = vec![0; length];
    file.read_exact(&mut bytes)
        .map_err(|error| error.to_string())?;
    Ok(bytes)
}

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    !crc32_step(!0u32, bytes)
}

pub(crate) fn crc32_step(mut crc: u32, bytes: &[u8]) -> u32 {
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320u32 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    crc
}

fn round_up(value: u64, alignment: u64) -> Option<u64> {
    value.div_ceil(alignment).checked_mul(alignment)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelFile;
    use crate::{kar_codec, kar_writer};
    use std::fs;

    fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn crc32_matches_iso_hdlc_reference() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let first = crc32_step(!0, b"1234");
        assert_eq!(!crc32_step(first, b"56789"), 0xcbf4_3926);
    }

    #[test]
    fn source_identity_uses_verified_shards_in_filename_order() {
        let root = std::env::temp_dir().join(format!("strata-kar-source-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("b.gguf"), b"def").unwrap();
        fs::write(root.join("a.gguf"), b"abc").unwrap();
        let sha = |bytes: &[u8]| hex::encode(Sha256::digest(bytes));
        let manifest = Manifest {
            schema_version: 1,
            files: vec![
                ModelFile {
                    name: "b.gguf".into(),
                    url: "https://example.invalid/b".into(),
                    size: 3,
                    sha256: sha(b"def"),
                },
                ModelFile {
                    name: "a.gguf".into(),
                    url: "https://example.invalid/a".into(),
                    size: 3,
                    sha256: sha(b"abc"),
                },
            ],
        };
        let mut digest = [0; 32];
        digest.copy_from_slice(&Sha256::digest(b"abcdef"));
        let summary = Summary {
            archive_bytes: 1,
            tensor_count: 1,
            total_elements: 1,
            source_total_elements: 1,
            accounted_bpw: 8.0,
            source_digest: digest,
            source_bytes: 6,
            max_planes: 0,
        };
        verify_source_files(&summary, &manifest, &root).unwrap();
        fs::write(root.join("b.gguf"), b"xyz").unwrap();
        assert!(
            verify_source_files(&summary, &manifest, &root)
                .unwrap_err()
                .contains("SHA-256")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn inspects_a_raw_archive_and_rejects_corruption() {
        let mut archive = vec![0u8; 768];
        let payload_crc = crc32(&archive[512..]);
        let (header, rest) = archive.split_at_mut(256);
        let (directory, string_and_payload) = rest.split_at_mut(192);
        let names = &mut string_and_payload[..7];
        names.copy_from_slice(b"weight\0");
        put_u32(directory, 0, 0);
        directory[4..6].copy_from_slice(&6u16.to_le_bytes());
        directory[6] = 1;
        directory[7] = 1;
        for index in 0..4 {
            put_u64(directory, 8 + index * 8, if index == 0 { 64 } else { 1 });
        }
        put_u64(directory, 48, 64);
        put_u64(directory, 56, 64);
        put_u64(directory, 112, 512);
        put_u64(directory, 120, 256);
        put_u32(directory, 108, payload_crc);

        header[..8].copy_from_slice(b"KARCHIV2");
        put_u32(header, 8, 2);
        put_u32(header, 12, 0x04030201);
        put_u32(header, 16, 256);
        put_u32(header, 20, 192);
        put_u64(header, 24, 256);
        put_u32(header, 32, 1);
        put_u64(header, 40, 448);
        put_u64(header, 48, 7);
        put_u64(header, 56, 512);
        put_u64(header, 64, 768);
        put_u64(header, 72, 64);
        put_u64(header, 88, 64);
        put_u64(header, 120, 256);
        header[96..104].copy_from_slice(&96f64.to_le_bytes());
        header[106] = 1;
        let mut digest = Sha256::new();
        digest.update(names);
        digest.update(directory);
        header[160..192].copy_from_slice(&digest.finalize());
        let header_crc = crc32(&header[..192]);
        put_u32(header, 192, header_crc);

        let path = std::env::temp_dir().join(format!("strata-kar-test-{}", std::process::id()));
        fs::write(&path, &archive).unwrap();
        let summary = inspect(&path).unwrap();
        assert_eq!(summary.tensor_count, 1);
        assert_eq!(summary.accounted_bpw, 96.0);
        assert_eq!(verify(&path).unwrap(), summary);
        let mut decoder = VerifiedRangeDecoder::open(&path).unwrap();
        assert_eq!(decoder.element_count("weight").unwrap(), 64);
        assert_eq!(
            decoder.decode_range("weight", 0, 8, 4).unwrap(),
            vec![0.0; 4]
        );
        let mut nested = archive.clone();
        let (header, rest) = nested.split_at_mut(256);
        let (directory, string_and_payload) = rest.split_at_mut(192);
        directory[7] = 0;
        put_u64(directory, 8, 32);
        put_u64(directory, 48, 32);
        put_u64(directory, 56, 32);
        directory[42..45].fill(1);
        directory[46..48].copy_from_slice(&32u16.to_le_bytes());
        put_u64(directory, 64, 512);
        put_u64(directory, 72, 2);
        put_u64(directory, 80, 528);
        put_u64(directory, 88, 4);
        put_u64(directory, 96, 544);
        put_u32(directory, 104, 16);
        put_u64(header, 72, 32);
        put_u64(header, 80, 48);
        put_u64(header, 88, 32);
        header[96..104].copy_from_slice(&192f64.to_le_bytes());
        header[104..106].fill(1);
        let mut digest = Sha256::new();
        digest.update(&string_and_payload[..7]);
        digest.update(directory);
        header[160..192].copy_from_slice(&digest.finalize());
        let header_crc = crc32(&header[..192]);
        put_u32(header, 192, header_crc);
        fs::write(&path, &nested).unwrap();
        let summary = inspect(&path).unwrap();
        assert_eq!(summary.accounted_bpw, 192.0);
        assert_eq!(verify(&path).unwrap(), summary);
        nested[512] ^= 1;
        fs::write(&path, &nested).unwrap();
        assert_eq!(inspect(&path).unwrap(), summary);
        assert!(verify(&path).unwrap_err().contains("payload CRC"));

        archive[300] ^= 1;
        fs::write(&path, &archive).unwrap();
        assert!(inspect(&path).unwrap_err().contains("digest"));
        archive.truncate(767);
        fs::write(&path, &archive).unwrap();
        assert!(inspect(&path).unwrap_err().contains("length"));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn bounded_archive_range_decode_crosses_scale_and_plane_groups() {
        let weights = [-1.0f32, -0.25, 0.25, 1.0].repeat(24);
        let encoded =
            kar_codec::encode_with_boundaries(&weights, 32, &[-0.5, 0.0, 0.5], 2).unwrap();
        let book1 = [0xb800u16, 0x3800];
        let book2 = [0xba00u16, 0xb400, 0x3400, 0x3a00];
        let books: [&[u16]; 2] = [&book1, &book2];
        let planes = encoded.planes.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let source = kar_writer::SourceIdentity {
            name: "range-fixture",
            architecture: "synthetic",
            builder: "strata-next/kar-range-test",
            digest: Sha256::digest(b"source").into(),
            total_elements: 96,
            bytes: 384,
        };
        let tensor = [kar_writer::Tensor {
            name: "expert",
            dims: &[96],
            source_dtype: 0,
            source_digest: Sha256::digest(b"weights").into(),
            source_offset: 0,
            data: kar_writer::TensorData::Nested {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: 2,
                scales: &encoded.scales,
                books: &books,
                planes: &planes,
            },
        }];
        let path =
            std::env::temp_dir().join(format!("strata-kar-range-{}.kar", std::process::id()));
        let _ = fs::remove_file(&path);
        kar_writer::write_archive(&path, &source, &tensor).unwrap();
        let full = decode_preview_tensor(&path, "expert", 2).unwrap();
        for (start, count) in [(0, 1), (27, 10), (31, 34), (64, 32), (95, 1)] {
            assert_eq!(
                decode_tensor_range(&path, "expert", 2, start, count).unwrap(),
                full[start..start + count]
            );
        }
        assert!(decode_tensor_range(&path, "expert", 2, 96, 1).is_err());
        assert!(decode_tensor_range(&path, "expert", 2, 0, 0).is_err());
        fs::remove_file(path).unwrap();
    }
}
