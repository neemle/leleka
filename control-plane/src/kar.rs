//! Bounded KAR-2 metadata inspector. Payload CRC validation and decoding are separate work.

use std::{
    fs::File,
    io::Read,
    path::{Component, Path},
};

use sha2::{Digest, Sha256};

use crate::{kar_codec, model::Manifest};

use leleka_model_format::kar::KarInspection;
pub use leleka_model_format::kar::KarSummary as Summary;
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

impl From<leleka_model_format::kar::KarTensorSource> for TensorSource {
    fn from(s: leleka_model_format::kar::KarTensorSource) -> Self {
        Self {
            name: s.name,
            dimensions: s.dimensions,
            dtype: s.dtype,
            digest: s.digest,
            offset: s.offset,
            section_bytes: s.section_bytes,
            storage_class: s.storage_class,
            n_elements: s.n_elements,
            planes_min: s.planes_min,
            planes_max: s.planes_max,
            section_offset: s.section_offset,
            planes_offset: s.planes_offset,
            plane_stride_bytes: s.plane_stride_bytes,
        }
    }
}

pub(crate) use leleka_model_format::kar::{crc32, crc32_step};

pub struct VerifiedRangeDecoder {
    reader: KarInspection,
}
impl VerifiedRangeDecoder {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut s = Self::open_previously_verified(path)?;
        s.reader.verify_payloads().map_err(|e| e.to_string())?;
        Ok(s)
    }
    pub(crate) fn open_previously_verified(path: &Path) -> Result<Self, String> {
        Ok(Self {
            reader: KarInspection::inspect(File::open(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?,
        })
    }
    pub fn decode_range(
        &mut self,
        name: &str,
        level: u8,
        start: usize,
        count: usize,
    ) -> Result<Vec<f32>, String> {
        self.reader
            .decode_range(name, level, start, count, kar_codec::decode_range)
            .map_err(|e| e.to_string())
    }
    pub fn element_count(&self, name: &str) -> Result<usize, String> {
        let n = self
            .reader
            .tensor_sources()
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| format!("KAR tensor not found: {name}"))?
            .n_elements;
        usize::try_from(n).map_err(|_| "KAR tensor is too large".into())
    }
}
pub fn inspect(path: &Path) -> Result<Summary, String> {
    Ok(open_inspection(path)?.summary().clone())
}
pub fn inspect_with_sources(path: &Path) -> Result<(Summary, Vec<TensorSource>), String> {
    let reader = open_inspection(path)?;
    Ok((
        reader.summary().clone(),
        reader
            .tensor_sources()
            .iter()
            .cloned()
            .map(TensorSource::from)
            .collect(),
    ))
}
pub fn verify(path: &Path) -> Result<Summary, String> {
    Ok(verify_with_sources(path)?.0)
}
fn open_inspection(path: &Path) -> Result<KarInspection, String> {
    KarInspection::inspect(File::open(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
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

pub fn f32_fnv1a64(values: &[f32]) -> u64 {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

pub fn verify_with_sources(path: &Path) -> Result<(Summary, Vec<TensorSource>), String> {
    let mut reader = open_inspection(path)?;
    reader.verify_payloads().map_err(|e| e.to_string())?;
    Ok((
        reader.summary().clone(),
        reader
            .tensor_sources()
            .iter()
            .cloned()
            .map(TensorSource::from)
            .collect(),
    ))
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
