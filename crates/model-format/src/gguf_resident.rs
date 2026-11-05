//! Actual immutable bytes loaded from one admitted retained source owner.
//! No finite, runtime row, activation or device certificate is minted here.
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

// Private source-owner identity, assigned only after actual admitted-file fill.
// No caller can mint/transplant it; checked exhaustion refuses rather than wraps.
static NEXT_SOURCE_ID: AtomicU64 = AtomicU64::new(1);
#[derive(Debug)]
pub(crate) enum ResidentLoadError {
    Allocation,
    Budget,
    Source(Box<dyn std::error::Error>),
}

pub(crate) struct ResidentTensor {
    source: u64,
    tensor_number: usize,
    bytes: ResidentStorage,
    charged_bytes: usize,
}

/// Where a retained tensor's bytes live: an owned copy in RAM (the resident source), or a read-only shared
/// mapping of the verified GGUF file itself (the low-RAM source: the OS file cache holds what is used and
/// can give it back; the bytes are the file's, so the answers are the same).
enum ResidentStorage {
    Owned(Box<[u8]>),
    Mapped(FileSpan),
    /// An owned copy in a 2 MiB-aligned huge-page mapping (`LELEKA_HUGEPAGES`, `huge_pages.rs`).
    #[cfg(target_os = "linux")]
    Huge(crate::huge_pages::HugeBuffer),
}

/// A `PROT_READ`/`MAP_SHARED` mapping of one tensor's exact byte range of a verified file (rounded out to
/// pages for the kernel, never exposed beyond the tensor). Unmapped on drop.
pub(crate) struct FileSpan {
    base: *mut std::ffi::c_void,
    map_len: usize,
    start: usize,
    len: usize,
}

#[cfg(test)]
#[path = "gguf_resident_sdet.rs"]
mod sdet;

#[cfg(test)]
mod retained_lease_test {
    use super::*;
    #[test]
    fn original_file_first_retained_box_address_and_foreign_source_refusal() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "strata-bank-lease-{}-{nonce}.gguf",
            std::process::id()
        ));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let name = b"public.retained.owner";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(16u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for word in [0x80000000u32, 0, 0x3f800000, 0xbf800000]
            .into_iter()
            .cycle()
            .take(16)
        {
            bytes.extend(word.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        let hex = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let digest = format!("sha256:{hex}");
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        let mut original = Vec::new();
        source
            .stream_tensor(0, 0, 64, |part| {
                original.extend_from_slice(part);
                Ok(())
            })
            .unwrap();
        let tensor = source.load_resident_tensor(0, 64).unwrap();
        let address = tensor.retained_bytes().as_ptr();
        let charge = tensor.charged_bytes();
        source.file.seek(SeekFrom::Start(7)).unwrap();
        let retained = tensor.into_retained();
        source.validate_retained_tensor(&retained).unwrap();
        let lease = std::rc::Rc::clone(&retained);
        assert!(std::rc::Rc::ptr_eq(&retained, &lease));
        assert_eq!(lease.retained_bytes().as_ptr(), address);
        assert_eq!(lease.retained_bytes(), original);
        assert_eq!(lease.charged_bytes(), charge);
        assert_eq!(source.file.stream_position().unwrap(), 7);
        let mut foreign = VerifiedGgufFile::open(&path, &digest).unwrap();
        let foreign_owner = foreign.load_resident_tensor(0, 64).unwrap().into_retained();
        assert!(foreign.validate_retained_tensor(&lease).is_err());
        assert!(source.validate_retained_tensor(&foreign_owner).is_err());
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len((bytes.len() - 1) as u64)
            .unwrap();
        assert!(source.validate_retained_tensor(&lease).is_err());
        assert_eq!(source.file.stream_position().unwrap(), 7);
        drop(retained);
        drop(source);
        drop(foreign_owner);
        drop(foreign);
        // Retention is still safe storage, not a claim of current source health.
        assert_eq!(lease.retained_bytes().as_ptr(), address);
        assert_eq!(lease.retained_bytes(), original);
        drop(lease);
        std::fs::remove_file(path).unwrap();
    }

    /// The low-RAM source maps the verified file instead of copying it: the same bytes, the same retained-owner
    /// checks, and the mapping outlives the source handle like the owned copy does.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn mapped_tensor_is_the_files_bytes_and_a_retained_owner() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "strata-bank-map-{}-{nonce}.gguf",
            std::process::id()
        ));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let name = b"public.mapped.owner";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(16u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for word in [0x80000000u32, 0x3f800000, 0xbf800000, 0x40490fdb]
            .into_iter()
            .cycle()
            .take(16)
        {
            bytes.extend(word.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        let hex = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let digest = format!("sha256:{hex}");
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        let copy = source.load_resident_tensor(0, 64).unwrap();
        let mapped = source.map_resident_tensor(0).unwrap();
        assert!(mapped.file_mapped() && !copy.file_mapped());
        assert_eq!(mapped.len(), 64);
        assert_eq!(mapped.charged_bytes(), 64);
        let mapped = mapped.into_retained();
        assert_eq!(mapped.retained_bytes(), copy.into_retained().retained_bytes());
        assert_eq!(mapped.retained_bytes().as_ptr() as usize % 16, 0);
        source.validate_retained_tensor(&mapped).unwrap();
        let out = source
            .copy_resident_tensor(&mapped, 16, vec![0u8; 16].into_boxed_slice())
            .unwrap();
        assert_eq!(&*out, &mapped.retained_bytes()[16..32]);
        let expected = mapped.retained_bytes().to_vec();
        drop(source);
        // the mapping is its own owner, like the owned copy
        assert_eq!(mapped.retained_bytes(), expected);
        drop(mapped);
        std::fs::remove_file(path).unwrap();
    }

    /// A shortened file must never be mapped: the mapping would extend past EOF and fault (SIGBUS) on the missing
    /// tail. `map_resident_tensor` compares the file length with the verified size before it maps.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn mapped_tensor_refuses_a_file_shortened_after_verification() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "strata-bank-map-short-{}-{nonce}.gguf",
            std::process::id()
        ));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let name = b"public.mapped.short";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(16u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for word in [0x80000000u32, 0x3f800000, 0xbf800000, 0x40490fdb].into_iter().cycle().take(16) {
            bytes.extend(word.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        let hex = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect::<String>();
        let mut source = VerifiedGgufFile::open(&path, &format!("sha256:{hex}")).unwrap();
        assert!(source.map_resident_tensor(0).is_ok());
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len((bytes.len() - 1) as u64)
            .unwrap();
        assert!(source.map_resident_tensor(0).is_err());
        drop(source);
        std::fs::remove_file(path).unwrap();
    }
}

#[path = "gguf_resident/next_source_id.rs"]
mod next_source_id;
#[allow(unused_imports)]
pub use next_source_id::*;
#[path = "gguf_resident/impl_verifiedgguffile.rs"]
mod impl_verifiedgguffile;
#[allow(unused_imports)]
pub use impl_verifiedgguffile::*;
#[path = "gguf_resident/impl_verifiedgguffile_2.rs"]
mod impl_verifiedgguffile_2;
#[allow(unused_imports)]
pub use impl_verifiedgguffile_2::*;
