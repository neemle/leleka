//! Steps shared by prepare, compare and resolve_verified: sidecar lookup, JSON reading, the GGUF tensor locations.

use super::{File, HashMap, Location, Manifest, Path, PathBuf, gguf, kar};

/// The `.provenance.json` file next to an archive; `missing_name` is the error when the path has no file name.
pub(super) fn sidecar_of(archive: &Path, missing_name: &'static str) -> Result<PathBuf, String> {
    let name = archive.file_name().ok_or(missing_name)?;
    Ok(archive.with_file_name(format!("{}.provenance.json", name.to_string_lossy())))
}

pub(super) fn read_json<T: serde::de::DeserializeOwned>(path: PathBuf) -> Result<T, String> {
    serde_json::from_reader(File::open(path).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())
}

/// The element count of a shape, or `None` on overflow.
pub(super) fn shape_elements(dimensions: &[u64]) -> Option<u64> {
    dimensions
        .iter()
        .try_fold(1u64, |n, dim| n.checked_mul(*dim))
}

/// The F32 byte size of a shape, or `None` on overflow.
pub(super) fn shape_f32_bytes(dimensions: &[u64]) -> Option<u64> {
    shape_elements(dimensions).and_then(|n| n.checked_mul(4))
}

pub(super) fn sorted_manifest_files(manifest: &Manifest) -> Vec<&crate::model::ModelFile> {
    let mut files = manifest.files.iter().collect::<Vec<_>>();
    files.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    files
}

/// Record every tensor of one GGUF shard by name; a name seen twice is an error.
pub(super) fn add_locations(
    locations: &mut HashMap<String, Location>,
    path: &Path,
    index: gguf::TensorIndex,
) -> Result<(), String> {
    for tensor in index.tensors {
        let absolute = index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .ok_or("GGUF tensor offset overflow")?;
        let location = Location {
            path: path.to_path_buf(),
            absolute,
            kind: tensor.kind,
            source_bytes: tensor.bytes,
            dimensions: tensor.dimensions,
        };
        if locations.insert(tensor.name, location).is_some() {
            return Err("duplicate GGUF tensor name".into());
        }
    }
    Ok(())
}

/// The directory entries of a KAR archive by tensor name.
pub(super) fn index_by_name(sources: &[kar::TensorSource]) -> HashMap<&str, &kar::TensorSource> {
    sources
        .iter()
        .map(|record| (record.name.as_str(), record))
        .collect()
}
