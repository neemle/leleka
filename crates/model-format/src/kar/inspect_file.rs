//! Moved out of the parent module by STRA-338: fn inspect_file.

#[allow(unused_imports)]
use super::*;

pub(super) fn inspect_file(mut file: File) -> Result<Parsed, String> {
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
    seen_names
        .try_reserve(tensor_count as usize)
        .map_err(|_| "KAR allocation failed")?;
    let mut elements_sum = 0u64;
    let mut bits_sum = 0u64;
    let mut previous_end = payload_offset;
    let mut min_planes = u8::MAX;
    let mut max_planes = 0u8;
    let mut sections = Vec::new();
    sections
        .try_reserve_exact(tensor_count as usize)
        .map_err(|_| "KAR allocation failed")?;
    let mut sources = Vec::new();
    sources
        .try_reserve_exact(tensor_count as usize)
        .map_err(|_| "KAR allocation failed")?;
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
        sources.push(KarTensorSource {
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
    let summary = KarSummary {
        archive_bytes,
        tensor_count,
        total_elements,
        source_total_elements,
        accounted_bpw,
        source_digest,
        source_bytes,
        max_planes,
    };
    Ok(Parsed {
        summary,
        file,
        sections,
        sources,
        directory,
        payload_offset,
        metadata_bytes: HEADER_BYTES as u64 + string_bytes + directory_bytes,
    })
}
