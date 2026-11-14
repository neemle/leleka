//! The two public ways to write a KAR archive: from tensors held in memory or file-backed, and from file-backed
//! tensors whose staging files are consumed while their sections are copied, which bounds peak disk use.

use super::{Path, SourceIdentity, Tensor, TensorData, kar, write_archive_inner};

pub fn write_archive(
    destination: &Path,
    source: &SourceIdentity<'_>,
    tensors: &[Tensor<'_>],
) -> Result<kar::Summary, String> {
    write_archive_inner(destination, source, tensors, false)
}

/// Consume caller-owned, private staging files as their sections are copied.
/// This bounds peak disk use during streamed model preparation. A failed build
/// must be restarted because some input sections may already be removed.
pub(crate) fn write_archive_consuming_files(
    destination: &Path,
    source: &SourceIdentity<'_>,
    tensors: &[Tensor<'_>],
) -> Result<kar::Summary, String> {
    if tensors.iter().any(|tensor| {
        !matches!(
            &tensor.data,
            TensorData::RawFile { .. } | TensorData::NestedFile { .. }
        )
    }) {
        return Err("consuming KAR writer requires file-backed tensors".into());
    }
    write_archive_inner(destination, source, tensors, true)
}
