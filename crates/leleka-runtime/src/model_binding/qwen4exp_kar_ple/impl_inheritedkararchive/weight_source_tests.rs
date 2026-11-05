//! The admitted archive seen through the WeightSource port: borrowed descriptor, pinned identity, no copy.
use super::super::*;
use leleka_model_format::weight_source::{BackingKind, Verification, WeightSource};

fn archive_over(path: &Path, bytes: &[u8], sparse: Option<[u8; 32]>) -> InheritedKarArchive {
    std::fs::write(path, bytes).unwrap();
    InheritedKarArchive {
        archive: File::open(path).unwrap(),
        provenance: File::open(path).unwrap(),
        file_backed: sparse.is_none(),
        sparse: sparse.map(|extents_sha256| SparseArchive {
            extents_sha256,
            extents: Vec::new(),
        }),
    }
}

#[test]
fn the_archive_is_a_borrowed_positional_source_with_the_pinned_identity() {
    let path = std::env::temp_dir().join(format!("kar-port-file-{}", std::process::id()));
    let archive = archive_over(&path, b"0123456789abcdef", None);
    let source = archive.weight_source();
    let identity = source.identity();
    assert_eq!(identity.sha256, ARCHIVE_DIGEST);
    assert_eq!(identity.bytes, PINNED_ARCHIVE_BYTES);
    assert_eq!(identity.verification, Verification::Unverified);
    assert_eq!(identity.backing, BackingKind::File);
    let region = source.region(4..12).unwrap();
    assert!(region.as_slice().is_none());
    let mut out = [0u8; 8];
    region.read_at(0, &mut out).unwrap();
    assert_eq!(&out, b"456789ab");
    drop(archive);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_sparse_memfd_reports_the_digest_of_its_extents() {
    let path = std::env::temp_dir().join(format!("kar-port-sparse-{}", std::process::id()));
    let archive = archive_over(&path, b"holes", Some([7; 32]));
    let identity = archive.weight_source().identity();
    assert_eq!(identity.sha256, [7; 32]);
    assert_eq!(identity.backing, BackingKind::SealedMemfd);
    drop(archive);
    std::fs::remove_file(path).unwrap();
}
