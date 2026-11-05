//! Moved out of the parent module by STRA-338: fn write_section, fn validate_nested_file, fn check_file_region, fn write_bytes, fn pad_to.

#[allow(unused_imports)]
use super::*;

pub(super) fn write_section(file: &mut File, entry: &Placed<'_>) -> Result<u32, String> {
    file.seek(SeekFrom::Start(entry.section_offset))
        .map_err(|error| error.to_string())?;
    let mut crc = !0u32;
    let mut written = 0u64;
    match &entry.tensor.data {
        TensorData::Raw(raw) => write_bytes(file, raw, &mut crc, &mut written)?,
        TensorData::RawFile {
            path,
            offset,
            bytes,
        } => {
            let mut source = File::open(path).map_err(|error| error.to_string())?;
            let source_len = source.metadata().map_err(|error| error.to_string())?.len();
            if offset
                .checked_add(*bytes)
                .is_none_or(|end| end > source_len)
            {
                return Err("KAR RAW source file is truncated".into());
            }
            source
                .seek(SeekFrom::Start(*offset))
                .map_err(|error| error.to_string())?;
            let mut remaining = *bytes;
            let mut buffer = vec![0u8; 1024 * 1024];
            let mut digest = Sha256::new();
            while remaining > 0 {
                let count = remaining.min(buffer.len() as u64) as usize;
                source
                    .read_exact(&mut buffer[..count])
                    .map_err(|error| error.to_string())?;
                digest.update(&buffer[..count]);
                write_bytes(file, &buffer[..count], &mut crc, &mut written)?;
                remaining -= count as u64;
            }
            if digest.finalize().as_slice() != entry.tensor.source_digest {
                return Err(format!("{}: RAW source digest mismatch", entry.tensor.name));
            }
        }
        TensorData::NestedFile {
            group,
            levels,
            path,
            offset,
            bytes,
            digest,
            ..
        } => {
            let mut source = File::open(path).map_err(|error| error.to_string())?;
            let source_len = source.metadata().map_err(|error| error.to_string())?.len();
            if offset
                .checked_add(*bytes)
                .is_none_or(|end| end > source_len)
            {
                return Err("KAR nested source file is truncated".into());
            }
            validate_nested_file(&mut source, entry, *offset, *group, *levels)?;
            source
                .seek(SeekFrom::Start(*offset))
                .map_err(|error| error.to_string())?;
            let mut remaining = *bytes;
            let mut buffer = vec![0u8; 1024 * 1024];
            let mut actual_digest = Sha256::new();
            while remaining > 0 {
                let count = remaining.min(buffer.len() as u64) as usize;
                source
                    .read_exact(&mut buffer[..count])
                    .map_err(|error| error.to_string())?;
                actual_digest.update(&buffer[..count]);
                write_bytes(file, &buffer[..count], &mut crc, &mut written)?;
                remaining -= count as u64;
            }
            if actual_digest.finalize().as_slice() != *digest {
                return Err(format!(
                    "{}: nested section digest mismatch",
                    entry.tensor.name
                ));
            }
        }
        TensorData::Nested {
            scales,
            books,
            planes,
            ..
        } => {
            for value in *scales {
                write_bytes(file, &value.to_le_bytes(), &mut crc, &mut written)?;
            }
            pad_to(
                file,
                entry.books_offset - entry.section_offset,
                &mut crc,
                &mut written,
            )?;
            for book in *books {
                for value in *book {
                    write_bytes(file, &value.to_le_bytes(), &mut crc, &mut written)?;
                }
            }
            pad_to(
                file,
                entry.planes_offset - entry.section_offset,
                &mut crc,
                &mut written,
            )?;
            for plane in *planes {
                let base = written;
                for value in *plane {
                    write_bytes(file, &value.to_le_bytes(), &mut crc, &mut written)?;
                }
                pad_to(
                    file,
                    base + entry.plane_stride as u64,
                    &mut crc,
                    &mut written,
                )?;
            }
        }
    }
    pad_to(file, entry.section_bytes, &mut crc, &mut written)?;
    Ok(!crc)
}

pub(super) fn validate_nested_file(
    source: &mut File,
    entry: &Placed<'_>,
    source_offset: u64,
    group: u16,
    levels: u8,
) -> Result<(), String> {
    let scales_bytes = (entry.n_padded / u64::from(group)) * 2;
    let books_start = entry.books_offset - entry.section_offset;
    let books_bytes = (1u64 << (u32::from(levels) + 2)) - 4;
    let planes_start = entry.planes_offset - entry.section_offset;
    let plane_bytes = (entry.n_padded / 32) * 4;
    let stride = u64::from(entry.plane_stride);
    check_file_region(source, source_offset, scales_bytes, RegionRule::FiniteScale)?;
    check_file_region(
        source,
        source_offset + scales_bytes,
        books_start - scales_bytes,
        RegionRule::ZeroPadding,
    )?;
    check_file_region(
        source,
        source_offset + books_start,
        books_bytes,
        RegionRule::FiniteBook,
    )?;
    check_file_region(
        source,
        source_offset + books_start + books_bytes,
        planes_start - books_start - books_bytes,
        RegionRule::ZeroPadding,
    )?;
    for level in 0..u64::from(levels) {
        check_file_region(
            source,
            source_offset + planes_start + level * stride + plane_bytes,
            stride - plane_bytes,
            RegionRule::ZeroPadding,
        )?;
    }
    let used_end = planes_start + u64::from(levels) * stride;
    check_file_region(
        source,
        source_offset + used_end,
        entry.section_bytes - used_end,
        RegionRule::ZeroPadding,
    )?;
    Ok(())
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
        match rule {
            RegionRule::FiniteScale | RegionRule::FiniteBook => {
                if buffer[..count]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .any(|pair| u16::from_le_bytes(*pair) & 0x7c00 == 0x7c00)
                {
                    let name = if matches!(rule, RegionRule::FiniteScale) {
                        "scale"
                    } else {
                        "codebook"
                    };
                    return Err(format!("non-finite f16 {name} in nested file"));
                }
            }
            RegionRule::ZeroPadding => {
                if buffer[..count].iter().any(|byte| *byte != 0) {
                    return Err("nonzero padding in nested file".into());
                }
            }
        }
        remaining -= count as u64;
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
