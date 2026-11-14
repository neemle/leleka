//! Writes a source tensor as a raw F32 file while hashing both the source bytes and the decoded values, so a part too
//! large for memory can be encoded from disk in chunks.

use super::{BufWriter, Digest, File, Path, Read, Seek, Sha256, Write, fs, gguf_f32_stream};

pub(super) fn spool_raw_f32<R: Read + Seek>(
    reader: &mut R,
    absolute: u64,
    source_kind: u32,
    source_bytes: u64,
    path: &Path,
) -> Result<([u8; 32], [u8; 32], u64), String> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| error.to_string())?;
    let result = write_raw_f32(reader, absolute, source_kind, source_bytes, file);
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}

fn write_raw_f32<R: Read + Seek>(
    reader: &mut R,
    absolute: u64,
    source_kind: u32,
    source_bytes: u64,
    file: File,
) -> Result<([u8; 32], [u8; 32], u64), String> {
    let mut writer = BufWriter::new(file);
    let mut source_hash = Sha256::new();
    let mut derived_hash = Sha256::new();
    let bytes = gguf_f32_stream::visit(
        reader,
        absolute,
        source_kind,
        source_bytes,
        |raw, f32_bytes| {
            source_hash.update(raw);
            derived_hash.update(f32_bytes);
            writer
                .write_all(f32_bytes)
                .map_err(|error| error.to_string())
        },
    )?;
    finish_writer(writer)?;
    Ok((
        source_hash.finalize().into(),
        derived_hash.finalize().into(),
        bytes,
    ))
}

fn finish_writer(mut writer: BufWriter<File>) -> Result<(), String> {
    writer.flush().map_err(|error| error.to_string())?;
    writer
        .get_ref()
        .sync_all()
        .map_err(|error| error.to_string())
}
