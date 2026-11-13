//! Write stage of the KAR writer: sections, directory and header of a planned archive.

#[allow(unused_imports)]
use super::archive_plan::Plan;
use super::{
    Digest, File, Placed, Seek, SeekFrom, Sha256, SourceIdentity, TensorData, Write, fs, kar, put_u32, put_u64,
    write_record, write_section,
};

fn io_error(error: std::io::Error) -> String {
    error.to_string()
}

pub(super) fn write_archive_file(
    file: &mut File,
    plan: &mut Plan<'_>,
    source: &SourceIdentity<'_>,
    consume_files: bool,
) -> Result<(), String> {
    write_sections(file, plan, consume_files)?;
    let directory = write_directory(file, plan)?;
    write_header(file, plan, source, &directory)
}

fn write_sections(file: &mut File, plan: &mut Plan<'_>, consume_files: bool) -> Result<(), String> {
    file.set_len(plan.payload_offset).map_err(io_error)?;
    file.seek(SeekFrom::Start(plan.string_offset))
        .map_err(io_error)?;
    file.write_all(&plan.names).map_err(io_error)?;
    for entry in &mut plan.placed {
        entry.payload_crc32 = write_section(file, entry)?;
        if consume_files {
            consume_staged(entry)?;
        }
    }
    if file.metadata().map_err(io_error)?.len() != plan.archive_bytes {
        return Err("KAR writer produced the wrong archive length".into());
    }
    Ok(())
}

fn consume_staged(entry: &Placed<'_>) -> Result<(), String> {
    let path = match &entry.tensor.data {
        TensorData::RawFile { path, .. } | TensorData::NestedFile { path, .. } => path,
        _ => unreachable!(),
    };
    fs::remove_file(path).map_err(io_error)
}

fn write_directory(file: &mut File, plan: &Plan<'_>) -> Result<Vec<u8>, String> {
    let mut directory = vec![0u8; plan.directory_bytes as usize];
    let (records, remainder) = directory.as_chunks_mut::<192>();
    debug_assert!(remainder.is_empty());
    for (entry, record) in plan.placed.iter().zip(records) {
        write_record(record, entry)?;
    }
    file.seek(SeekFrom::Start(plan.directory_offset))
        .map_err(io_error)?;
    file.write_all(&directory).map_err(io_error)?;
    Ok(directory)
}

fn write_header(
    file: &mut File,
    plan: &Plan<'_>,
    source: &SourceIdentity<'_>,
    directory: &[u8],
) -> Result<(), String> {
    let mut digest = Sha256::new();
    digest.update(&plan.names);
    digest.update(directory);
    let mut header = [0u8; 256];
    fill_geometry(&mut header, plan);
    fill_identity(&mut header, plan, source);
    header[160..192].copy_from_slice(&digest.finalize());
    let header_crc = kar::crc32(&header[..192]);
    put_u32(&mut header, 192, header_crc);
    file.seek(SeekFrom::Start(0)).map_err(io_error)?;
    file.write_all(&header).map_err(io_error)?;
    file.sync_all().map_err(io_error)?;
    Ok(())
}

fn fill_geometry(header: &mut [u8; 256], plan: &Plan<'_>) {
    let totals = &plan.totals;
    header[..8].copy_from_slice(b"KARCHIV2");
    put_u32(header, 8, 2);
    put_u32(header, 12, 0x0403_0201);
    put_u32(header, 16, 256);
    put_u32(header, 20, 192);
    put_u64(header, 24, plan.directory_offset);
    put_u32(header, 32, plan.placed.len() as u32);
    put_u64(header, 40, plan.string_offset);
    put_u64(header, 48, plan.names.len() as u64);
    put_u64(header, 56, plan.payload_offset);
    put_u64(header, 64, plan.archive_bytes);
    put_u64(header, 72, totals.elements);
    put_u64(header, 80, totals.payload_bits);
}

fn fill_identity(header: &mut [u8; 256], plan: &Plan<'_>, source: &SourceIdentity<'_>) {
    let totals = &plan.totals;
    put_u64(header, 88, source.total_elements);
    header[96..104]
        .copy_from_slice(&(plan.archive_bytes as f64 * 8.0 / totals.elements as f64).to_le_bytes());
    header[104] = if totals.min_planes == u8::MAX {
        0
    } else {
        totals.min_planes
    };
    header[105] = totals.max_planes;
    header[106] = 1;
    put_u32(header, 108, plan.source_name);
    put_u32(header, 112, plan.source_arch);
    put_u32(header, 116, plan.builder_name);
    put_u64(header, 120, source.bytes);
    header[128..160].copy_from_slice(&source.digest);
}
