//! Moved out of the parent module by STRA-338: fn write_archive, fn write_archive_consuming_files.

#[allow(unused_imports)]
use super::*;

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
