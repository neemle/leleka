//! Moved out of the parent module by STRA-338: fn write_archive_inner.

#[allow(unused_imports)]
use super::*;

pub(super) fn write_archive_inner(
    destination: &Path,
    source: &SourceIdentity<'_>,
    tensors: &[Tensor<'_>],
    consume_files: bool,
) -> Result<kar::Summary, String> {
    if fs::symlink_metadata(destination).is_ok() || tensors.is_empty() || tensors.len() > 100_000 {
        return Err("KAR destination exists or tensor count is invalid".into());
    }
    if source.bytes == 0 || source.total_elements == 0 {
        return Err("KAR source identity needs nonzero bytes and elements".into());
    }
    let mut names = Vec::new();
    let mut name_offsets = Vec::with_capacity(tensors.len());
    let mut unique = HashSet::new();
    for tensor in tensors {
        if tensor.name.is_empty() || !unique.insert(tensor.name) {
            return Err("KAR tensor names must be nonempty and unique".into());
        }
        name_offsets.push(u32::try_from(names.len()).map_err(|_| "KAR string table is too large")?);
        push_cstr(&mut names, tensor.name)?;
    }
    let source_name = u32::try_from(names.len()).map_err(|_| "KAR string table is too large")?;
    push_cstr(&mut names, source.name)?;
    let source_arch = u32::try_from(names.len()).map_err(|_| "KAR string table is too large")?;
    push_cstr(&mut names, source.architecture)?;
    let builder_name = u32::try_from(names.len()).map_err(|_| "KAR string table is too large")?;
    push_cstr(&mut names, source.builder)?;
    if names.len() > 64 * 1024 * 1024 {
        return Err("KAR string table exceeds inspector limit".into());
    }

    let directory_offset = 256u64;
    let directory_bytes = (tensors.len() as u64)
        .checked_mul(192)
        .ok_or("KAR directory overflow")?;
    let string_offset = round_up(directory_offset + directory_bytes, 64)?;
    let payload_offset = round_up(string_offset + names.len() as u64, 256)?;
    let mut cursor = payload_offset;
    let mut total_elements = 0u64;
    let mut payload_bits = 0u64;
    let mut min_planes = u8::MAX;
    let mut max_planes = 0u8;
    let mut placed = Vec::with_capacity(tensors.len());
    for (tensor, &name_offset) in tensors.iter().zip(&name_offsets) {
        let n_elements = validate_shape(tensor)?;
        total_elements = total_elements
            .checked_add(n_elements)
            .ok_or("KAR element count overflow")?;
        let (n_padded, section_bytes, scales_offset, books_offset, planes_offset, plane_stride) =
            match &tensor.data {
                TensorData::Raw(raw) => {
                    let width = if tensor.source_dtype == 0 { 4 } else { 2 };
                    if raw.len() as u64
                        != n_elements
                            .checked_mul(width)
                            .ok_or("KAR RAW byte count overflow")?
                    {
                        return Err(format!(
                            "{}: RAW byte count differs from tensor shape",
                            tensor.name
                        ));
                    }
                    (n_elements, round_up(raw.len() as u64, 256)?, 0, 0, 0, 0)
                }
                TensorData::RawFile { bytes, .. } => {
                    let width = if tensor.source_dtype == 0 { 4 } else { 2 };
                    if *bytes
                        != n_elements
                            .checked_mul(width)
                            .ok_or("KAR RAW byte count overflow")?
                    {
                        return Err(format!(
                            "{}: RAW file byte count differs from tensor shape",
                            tensor.name
                        ));
                    }
                    (n_elements, round_up(*bytes, 256)?, 0, 0, 0, 0)
                }
                TensorData::Nested {
                    group,
                    nesting,
                    planes_min,
                    planes_max,
                    scales,
                    books,
                    planes,
                } => {
                    let levels = u8::try_from(planes.len()).map_err(|_| "too many KAR planes")?;
                    let layout = nested_layout(
                        cursor,
                        n_elements,
                        *group,
                        *nesting,
                        *planes_min,
                        *planes_max,
                        levels,
                    )?;
                    validate_nested_slices(tensor.name, &layout, *group, scales, books, planes)?;
                    payload_bits = payload_bits
                        .checked_add(layout.payload_bits)
                        .ok_or("KAR payload bit count overflow")?;
                    min_planes = min_planes.min(*planes_min);
                    max_planes = max_planes.max(*planes_max);
                    (
                        layout.n_padded,
                        layout.section_bytes,
                        layout.scales_offset,
                        layout.books_offset,
                        layout.planes_offset,
                        layout.plane_stride,
                    )
                }
                TensorData::NestedFile {
                    group,
                    nesting,
                    planes_min,
                    planes_max,
                    levels,
                    bytes,
                    ..
                } => {
                    let layout = nested_layout(
                        cursor,
                        n_elements,
                        *group,
                        *nesting,
                        *planes_min,
                        *planes_max,
                        *levels,
                    )?;
                    if *bytes != layout.section_bytes {
                        return Err(format!(
                            "{}: nested file section size mismatch",
                            tensor.name
                        ));
                    }
                    payload_bits = payload_bits
                        .checked_add(layout.payload_bits)
                        .ok_or("KAR payload bit count overflow")?;
                    min_planes = min_planes.min(*planes_min);
                    max_planes = max_planes.max(*planes_max);
                    (
                        layout.n_padded,
                        layout.section_bytes,
                        layout.scales_offset,
                        layout.books_offset,
                        layout.planes_offset,
                        layout.plane_stride,
                    )
                }
            };
        placed.push(Placed {
            tensor,
            name_offset,
            n_elements,
            n_padded,
            section_offset: cursor,
            section_bytes,
            scales_offset,
            books_offset,
            planes_offset,
            plane_stride,
            payload_crc32: 0,
        });
        cursor = cursor
            .checked_add(section_bytes)
            .ok_or("KAR archive size overflow")?;
    }
    if total_elements > source.total_elements {
        return Err("KAR tensors exceed source element count".into());
    }
    let archive_bytes = cursor;
    let temporary = destination.with_file_name(format!(
        "{}.part",
        destination
            .file_name()
            .ok_or("KAR destination has no filename")?
            .to_string_lossy()
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        file.set_len(payload_offset)
            .map_err(|error| error.to_string())?;
        file.seek(SeekFrom::Start(string_offset))
            .map_err(|error| error.to_string())?;
        file.write_all(&names).map_err(|error| error.to_string())?;
        for entry in &mut placed {
            entry.payload_crc32 = write_section(&mut file, entry)?;
            if consume_files {
                let path = match &entry.tensor.data {
                    TensorData::RawFile { path, .. } | TensorData::NestedFile { path, .. } => path,
                    _ => unreachable!(),
                };
                fs::remove_file(path).map_err(|error| error.to_string())?;
            }
        }
        if file.metadata().map_err(|error| error.to_string())?.len() != archive_bytes {
            return Err("KAR writer produced the wrong archive length".into());
        }
        let mut directory = vec![0u8; directory_bytes as usize];
        let (records, remainder) = directory.as_chunks_mut::<192>();
        debug_assert!(remainder.is_empty());
        for (entry, record) in placed.iter().zip(records) {
            write_record(record, entry)?;
        }
        file.seek(SeekFrom::Start(directory_offset))
            .map_err(|error| error.to_string())?;
        file.write_all(&directory)
            .map_err(|error| error.to_string())?;
        let mut digest = Sha256::new();
        digest.update(&names);
        digest.update(&directory);
        let mut header = [0u8; 256];
        header[..8].copy_from_slice(b"KARCHIV2");
        put_u32(&mut header, 8, 2);
        put_u32(&mut header, 12, 0x0403_0201);
        put_u32(&mut header, 16, 256);
        put_u32(&mut header, 20, 192);
        put_u64(&mut header, 24, directory_offset);
        put_u32(&mut header, 32, tensors.len() as u32);
        put_u64(&mut header, 40, string_offset);
        put_u64(&mut header, 48, names.len() as u64);
        put_u64(&mut header, 56, payload_offset);
        put_u64(&mut header, 64, archive_bytes);
        put_u64(&mut header, 72, total_elements);
        put_u64(&mut header, 80, payload_bits);
        put_u64(&mut header, 88, source.total_elements);
        header[96..104]
            .copy_from_slice(&(archive_bytes as f64 * 8.0 / total_elements as f64).to_le_bytes());
        header[104] = if min_planes == u8::MAX { 0 } else { min_planes };
        header[105] = max_planes;
        header[106] = 1;
        put_u32(&mut header, 108, source_name);
        put_u32(&mut header, 112, source_arch);
        put_u32(&mut header, 116, builder_name);
        put_u64(&mut header, 120, source.bytes);
        header[128..160].copy_from_slice(&source.digest);
        header[160..192].copy_from_slice(&digest.finalize());
        let header_crc = kar::crc32(&header[..192]);
        put_u32(&mut header, 192, header_crc);
        file.seek(SeekFrom::Start(0))
            .map_err(|error| error.to_string())?;
        file.write_all(&header).map_err(|error| error.to_string())?;
        file.sync_all().map_err(|error| error.to_string())?;
        Ok(())
    })();
    drop(file);
    if let Err(error) = result {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    let summary = match kar::verify(&temporary) {
        Ok(summary) => summary,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };
    // A hard link publishes a fully written archive atomically without replacing
    // an existing destination, even if another writer won the race after preflight.
    if let Err(error) = fs::hard_link(&temporary, destination) {
        let _ = fs::remove_file(&temporary);
        return Err(error.to_string());
    }
    fs::remove_file(&temporary).map_err(|error| error.to_string())?;
    Ok(summary)
}
