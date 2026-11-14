//! Writes the payload section of one tensor into the archive, from memory or by streaming a byte range of a source
//! file, while tracking its CRC and length. Also checks file-backed regions (padding bytes and NESTED headers) and
//! provides the padded byte writers used by the section writers.

use super::{Digest, File, Path, Placed, Read, RegionRule, Seek, SeekFrom, Sha256, TensorData, Write, kar};

/// The running output of one section: the file plus the CRC and byte count of what was written so far.
struct Out<'f> {
    file: &'f mut File,
    crc: u32,
    written: u64,
}

impl Out<'_> {
    fn bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        write_bytes(self.file, bytes, &mut self.crc, &mut self.written)
    }

    fn pad_to(&mut self, target: u64) -> Result<(), String> {
        pad_to(self.file, target, &mut self.crc, &mut self.written)
    }
}

/// A byte range of a source file that is copied into a section.
struct FileSpan<'a> {
    path: &'a Path,
    offset: u64,
    bytes: u64,
}

impl<'a> FileSpan<'a> {
    /// The span of a tensor whose data is a file (RAW or NESTED).
    fn of(data: &TensorData<'a>) -> Self {
        match data {
            TensorData::RawFile {
                path,
                offset,
                bytes,
            }
            | TensorData::NestedFile {
                path,
                offset,
                bytes,
                ..
            } => Self {
                path: *path,
                offset: *offset,
                bytes: *bytes,
            },
            _ => unreachable!(),
        }
    }
}

pub(super) fn write_section(file: &mut File, entry: &Placed<'_>) -> Result<u32, String> {
    file.seek(SeekFrom::Start(entry.section_offset))
        .map_err(|error| error.to_string())?;
    let mut out = Out {
        file,
        crc: !0u32,
        written: 0,
    };
    match &entry.tensor.data {
        TensorData::Raw(raw) => out.bytes(raw)?,
        TensorData::RawFile { .. } => write_raw_file(&mut out, entry)?,
        TensorData::NestedFile { .. } => write_nested_file(&mut out, entry)?,
        TensorData::Nested {
            scales,
            books,
            planes,
            ..
        } => write_nested(&mut out, entry, (*scales, *books, *planes))?,
    }
    out.pad_to(entry.section_bytes)?;
    Ok(!out.crc)
}

/// Open the source file of a span and check that it covers the span.
fn open_span(span: &FileSpan<'_>, truncated: &str) -> Result<File, String> {
    let source = File::open(span.path).map_err(|error| error.to_string())?;
    let source_len = source.metadata().map_err(|error| error.to_string())?.len();
    if span
        .offset
        .checked_add(span.bytes)
        .is_none_or(|end| end > source_len)
    {
        return Err(truncated.into());
    }
    Ok(source)
}

/// Copy the span from the start offset of `source` into the section; returns the SHA-256 of the bytes copied.
fn stream_span(
    out: &mut Out<'_>,
    source: &mut File,
    span: &FileSpan<'_>,
) -> Result<Vec<u8>, String> {
    source
        .seek(SeekFrom::Start(span.offset))
        .map_err(|error| error.to_string())?;
    let mut remaining = span.bytes;
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut digest = Sha256::new();
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        source
            .read_exact(&mut buffer[..count])
            .map_err(|error| error.to_string())?;
        digest.update(&buffer[..count]);
        out.bytes(&buffer[..count])?;
        remaining -= count as u64;
    }
    Ok(digest.finalize().to_vec())
}

fn write_raw_file(out: &mut Out<'_>, entry: &Placed<'_>) -> Result<(), String> {
    let span = FileSpan::of(&entry.tensor.data);
    let mut source = open_span(&span, "KAR RAW source file is truncated")?;
    let digest = stream_span(out, &mut source, &span)?;
    if digest[..] != entry.tensor.source_digest {
        return Err(format!("{}: RAW source digest mismatch", entry.tensor.name));
    }
    Ok(())
}

fn write_nested_file(out: &mut Out<'_>, entry: &Placed<'_>) -> Result<(), String> {
    let TensorData::NestedFile {
        group,
        levels,
        digest,
        ..
    } = &entry.tensor.data
    else {
        unreachable!()
    };
    let span = FileSpan::of(&entry.tensor.data);
    let mut source = open_span(&span, "KAR nested source file is truncated")?;
    validate_nested_file(&mut source, entry, span.offset, *group, *levels)?;
    let actual = stream_span(out, &mut source, &span)?;
    if actual[..] != *digest {
        return Err(format!(
            "{}: nested section digest mismatch",
            entry.tensor.name
        ));
    }
    Ok(())
}

/// The in-memory parts of a NESTED tensor: scales, per-level codebooks and bit planes.
type NestedParts<'a> = (&'a [u16], &'a [&'a [u16]], &'a [&'a [u32]]);

fn write_nested(
    out: &mut Out<'_>,
    entry: &Placed<'_>,
    parts: NestedParts<'_>,
) -> Result<(), String> {
    let (scales, books, planes) = parts;
    for value in scales {
        out.bytes(&value.to_le_bytes())?;
    }
    out.pad_to(entry.books_offset - entry.section_offset)?;
    write_books(out, books)?;
    out.pad_to(entry.planes_offset - entry.section_offset)?;
    write_planes(out, entry, planes)
}

fn write_books(out: &mut Out<'_>, books: &[&[u16]]) -> Result<(), String> {
    for book in books {
        for value in *book {
            out.bytes(&value.to_le_bytes())?;
        }
    }
    Ok(())
}

fn write_planes(out: &mut Out<'_>, entry: &Placed<'_>, planes: &[&[u32]]) -> Result<(), String> {
    for plane in planes {
        let base = out.written;
        for value in *plane {
            out.bytes(&value.to_le_bytes())?;
        }
        out.pad_to(base + entry.plane_stride as u64)?;
    }
    Ok(())
}

/// Checks regions of a nested section file, given as offsets from the start of the section.
struct Regions<'a> {
    source: &'a mut File,
    base: u64,
}

impl Regions<'_> {
    fn check(&mut self, start: u64, bytes: u64, rule: RegionRule) -> Result<(), String> {
        check_file_region(self.source, self.base + start, bytes, rule)
    }

    /// Scales, the padding up to the codebooks, the codebooks and the padding up to the planes.
    fn head(&mut self, entry: &Placed<'_>, group: u16, levels: u8) -> Result<(), String> {
        let scales_bytes = (entry.n_padded / u64::from(group)) * 2;
        let books_start = entry.books_offset - entry.section_offset;
        let books_bytes = (1u64 << (u32::from(levels) + 2)) - 4;
        let planes_start = entry.planes_offset - entry.section_offset;
        let books_end = books_start + books_bytes;
        self.check(0, scales_bytes, RegionRule::FiniteScale)?;
        self.check(
            scales_bytes,
            books_start - scales_bytes,
            RegionRule::ZeroPadding,
        )?;
        self.check(books_start, books_bytes, RegionRule::FiniteBook)?;
        self.check(books_end, planes_start - books_end, RegionRule::ZeroPadding)
    }

    /// Every plane is followed by zero padding up to the plane stride.
    fn plane_padding(
        &mut self,
        entry: &Placed<'_>,
        planes_start: u64,
        levels: u8,
    ) -> Result<(), String> {
        let plane_bytes = (entry.n_padded / 32) * 4;
        let stride = u64::from(entry.plane_stride);
        for level in 0..u64::from(levels) {
            let start = planes_start + level * stride + plane_bytes;
            self.check(start, stride - plane_bytes, RegionRule::ZeroPadding)?;
        }
        Ok(())
    }
}

pub(super) fn validate_nested_file(
    source: &mut File,
    entry: &Placed<'_>,
    source_offset: u64,
    group: u16,
    levels: u8,
) -> Result<(), String> {
    let planes_start = entry.planes_offset - entry.section_offset;
    let mut region = Regions {
        source,
        base: source_offset,
    };
    region.head(entry, group, levels)?;
    region.plane_padding(entry, planes_start, levels)?;
    let used_end = planes_start + u64::from(levels) * u64::from(entry.plane_stride);
    region.check(
        used_end,
        entry.section_bytes - used_end,
        RegionRule::ZeroPadding,
    )
}

pub(super) fn check_file_region(
    source: &mut File,
    offset: u64,
    bytes: u64,
    rule: RegionRule,
) -> Result<(), String> {
    source
        .seek(SeekFrom::Start(offset))
        .map_err(|error| error.to_string())?;
    let mut remaining = bytes;
    let mut buffer = [0u8; 64 * 1024];
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        source
            .read_exact(&mut buffer[..count])
            .map_err(|error| error.to_string())?;
        check_chunk(&buffer[..count], rule)?;
        remaining -= count as u64;
    }
    Ok(())
}

fn check_chunk(chunk: &[u8], rule: RegionRule) -> Result<(), String> {
    match rule {
        RegionRule::FiniteScale | RegionRule::FiniteBook => {
            let non_finite = chunk
                .as_chunks::<2>()
                .0
                .iter()
                .any(|pair| u16::from_le_bytes(*pair) & 0x7c00 == 0x7c00);
            if non_finite {
                let name = if matches!(rule, RegionRule::FiniteScale) {
                    "scale"
                } else {
                    "codebook"
                };
                return Err(format!("non-finite f16 {name} in nested file"));
            }
        }
        RegionRule::ZeroPadding => {
            if chunk.iter().any(|byte| *byte != 0) {
                return Err("nonzero padding in nested file".into());
            }
        }
    }
    Ok(())
}

pub(super) fn write_bytes(
    file: &mut File,
    bytes: &[u8],
    crc: &mut u32,
    written: &mut u64,
) -> Result<(), String> {
    file.write_all(bytes).map_err(|error| error.to_string())?;
    *crc = kar::crc32_step(*crc, bytes);
    *written = written
        .checked_add(bytes.len() as u64)
        .ok_or("KAR section write overflow")?;
    Ok(())
}

pub(super) fn pad_to(
    file: &mut File,
    target: u64,
    crc: &mut u32,
    written: &mut u64,
) -> Result<(), String> {
    if *written > target {
        return Err("KAR section exceeds planned layout".into());
    }
    let zeros = [0u8; 4096];
    while *written < target {
        let count = (target - *written).min(zeros.len() as u64) as usize;
        write_bytes(file, &zeros[..count], crc, written)?;
    }
    Ok(())
}
