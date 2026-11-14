//! Metadata inspection of a KAR file: parses the header, reads the name table and directory, checks their digest
//! against the header, and scans every record into the sections, sources and summary of a Parsed archive.

use super::{
    Digest, File, HEADER_BYTES, HashSet, KarSummary, KarTensorSource, MAX_NAMES, MAX_TENSORS, Parsed, RECORD_BYTES,
    Section, Sha256, crc32, read_region, round_up, u16_at, u32_at, u64_at,
};

mod header;
mod nested;
mod records;

use header::KarHeader;
use records::RecordScan;

pub(super) fn inspect_file(mut file: File) -> Result<Parsed, String> {
    let file_bytes = file.metadata().map_err(|error| error.to_string())?.len();
    let header_bytes = read_region(&mut file, 0, HEADER_BYTES)?;
    let header = KarHeader::parse(&header_bytes, file_bytes)?;
    let (names, directory) = read_tables(&mut file, &header, &header_bytes)?;
    let mut scan = RecordScan::new(&header)?;
    let (records, remainder) = directory.as_chunks::<RECORD_BYTES>();
    debug_assert!(remainder.is_empty());
    for record in records {
        scan.record(&header, &names, record)?;
    }
    scan.finish(&header, &header_bytes)?;
    Ok(Parsed {
        summary: header.summary(scan.max_planes),
        file,
        sections: scan.sections,
        sources: scan.sources,
        directory,
        payload_offset: header.payload_offset,
        metadata_bytes: HEADER_BYTES as u64 + header.string_bytes + header.directory_bytes,
    })
}

/// The name table and the directory, after their digest matched the header's.
fn read_tables(file: &mut File, header: &KarHeader, header_bytes: &[u8]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let names = read_region(file, header.string_offset, header.string_bytes as usize)?;
    let directory = read_region(file, header.directory_offset, header.directory_bytes as usize)?;
    check_directory_digest(header_bytes, &names, &directory)?;
    Ok((names, directory))
}

fn check_directory_digest(header: &[u8], names: &[u8], directory: &[u8]) -> Result<(), String> {
    let mut digest = Sha256::new();
    digest.update(names);
    digest.update(directory);
    if digest.finalize().as_slice() != &header[160..192] {
        return Err("KAR directory digest mismatch".into());
    }
    Ok(())
}
