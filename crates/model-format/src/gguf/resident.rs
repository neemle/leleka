//! Actual immutable bytes loaded from one admitted retained source owner.
//! No finite, runtime row, activation or device certificate is minted here.
#[cfg(test)]
use super::{Digest, File, Seek, SeekFrom, Sha256};
use super::{GgufSourceFence, Result, VerifiedGgufFile};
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
mod sdet;

#[cfg(test)]
mod bulk_run_tests;

/// The memory `length` bytes of a resident tensor will live in: the huge-page mapping where `LELEKA_HUGEPAGES`
/// asks for one, the heap otherwise. Charged against `ceiling` exactly as `load_resident_tensor` charges it, and
/// never filled here — whoever allocates reads the bytes into what comes back.
fn allocate_resident(
    length: usize,
    ceiling: usize,
) -> std::result::Result<(ResidentStorage, usize), ResidentLoadError> {
    #[cfg(target_os = "linux")]
    if crate::huge_pages::mode() != crate::huge_pages::Mode::Off {
        return allocate_huge(length, ceiling);
    }
    allocate_heap(length, ceiling)
}

/// The heap copy, reserved to the exact length and admitted against `ceiling` before a byte of it is read.
fn allocate_heap(length: usize, ceiling: usize) -> std::result::Result<(ResidentStorage, usize), ResidentLoadError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| ResidentLoadError::Allocation)?;
    let charged_bytes = bytes.capacity();
    if charged_bytes > ceiling {
        return Err(ResidentLoadError::Budget);
    }
    bytes.resize(length, 0);
    Ok((ResidentStorage::Owned(bytes.into_boxed_slice()), charged_bytes))
}

/// The huge-page mapping, admitted against `ceiling` before a byte of it is read.
#[cfg(target_os = "linux")]
fn allocate_huge(length: usize, ceiling: usize) -> std::result::Result<(ResidentStorage, usize), ResidentLoadError> {
    let buffer = crate::huge_pages::HugeBuffer::allocate(length).map_err(|_| ResidentLoadError::Allocation)?;
    let charged_bytes = buffer.charged_len();
    if charged_bytes > ceiling {
        return Err(ResidentLoadError::Budget);
    }
    Ok((ResidentStorage::Huge(buffer), charged_bytes))
}

#[cfg(test)]
mod retained_lease_test {
    use super::*;

    /// A one-tensor GGUF file on disk, its bytes and its artifact digest.
    struct OneTensorFile {
        path: std::path::PathBuf,
        bytes: Vec<u8>,
        digest: String,
    }

    impl OneTensorFile {
        fn write(tag: &str, owner: &[u8], words: [u32; 4]) -> Self {
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("leleka-bank-{tag}-{}-{nonce}.gguf", std::process::id()));
            let mut bytes = b"GGUF".to_vec();
            bytes.extend(3u32.to_le_bytes());
            bytes.extend(1u64.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            bytes.extend((owner.len() as u64).to_le_bytes());
            bytes.extend(owner);
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(16u64.to_le_bytes());
            bytes.extend(0u32.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            bytes.resize(bytes.len().div_ceil(32) * 32, 0);
            for word in words.into_iter().cycle().take(16) {
                bytes.extend(word.to_le_bytes());
            }
            std::fs::write(&path, &bytes).unwrap();
            let hex = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect::<String>();
            let digest = format!("sha256:{hex}");
            Self { path, bytes, digest }
        }

        fn open(&self) -> VerifiedGgufFile {
            VerifiedGgufFile::open(&self.path, &self.digest).unwrap()
        }

        fn shorten_by_one(&self) {
            let writer = std::fs::OpenOptions::new().write(true).open(&self.path).unwrap();
            writer.set_len((self.bytes.len() - 1) as u64).unwrap();
        }
    }

    fn stream_whole_tensor(source: &mut VerifiedGgufFile) -> Vec<u8> {
        let mut original = Vec::new();
        source
            .stream_tensor(0, 0, 64, |part| {
                original.extend_from_slice(part);
                Ok(())
            })
            .unwrap();
        original
    }

    fn assert_foreign_sources_refuse_each_others_owner(
        file: &OneTensorFile,
        source: &mut VerifiedGgufFile,
        lease: &std::rc::Rc<ResidentTensor>,
    ) -> (VerifiedGgufFile, std::rc::Rc<ResidentTensor>) {
        let mut foreign = file.open();
        let foreign_owner = foreign.load_resident_tensor(0, 64).unwrap().into_retained();
        assert!(foreign.validate_retained_tensor(lease).is_err());
        assert!(source.validate_retained_tensor(&foreign_owner).is_err());
        (foreign, foreign_owner)
    }

    #[test]
    fn original_file_first_retained_box_address_and_foreign_source_refusal() {
        let file = OneTensorFile::write("lease", b"public.retained.owner", [0x80000000, 0, 0x3f800000, 0xbf800000]);
        let mut source = file.open();
        let original = stream_whole_tensor(&mut source);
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
        let (foreign, foreign_owner) = assert_foreign_sources_refuse_each_others_owner(&file, &mut source, &lease);
        file.shorten_by_one();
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
        std::fs::remove_file(&file.path).unwrap();
    }

    /// The low-RAM source maps the verified file instead of copying it: the same bytes, the same retained-owner
    /// checks, and the mapping outlives the source handle like the owned copy does.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn mapped_tensor_is_the_files_bytes_and_a_retained_owner() {
        let file =
            OneTensorFile::write("map", b"public.mapped.owner", [0x80000000, 0x3f800000, 0xbf800000, 0x40490fdb]);
        let mut source = file.open();
        let copy = source.load_resident_tensor(0, 64).unwrap();
        let mapped = source.map_resident_tensor(0).unwrap();
        assert!(mapped.file_mapped() && !copy.file_mapped());
        assert_eq!(mapped.len(), 64);
        assert_eq!(mapped.charged_bytes(), 64);
        let mapped = mapped.into_retained();
        assert_eq!(mapped.retained_bytes(), copy.into_retained().retained_bytes());
        assert_eq!(mapped.retained_bytes().as_ptr() as usize % 16, 0);
        source.validate_retained_tensor(&mapped).unwrap();
        let out = source.copy_resident_tensor(&mapped, 16, vec![0u8; 16].into_boxed_slice()).unwrap();
        assert_eq!(&*out, &mapped.retained_bytes()[16..32]);
        let expected = mapped.retained_bytes().to_vec();
        drop(source);
        // the mapping is its own owner, like the owned copy
        assert_eq!(mapped.retained_bytes(), expected);
        drop(mapped);
        std::fs::remove_file(&file.path).unwrap();
    }

    /// A shortened file must never be mapped: the mapping would extend past EOF and fault (SIGBUS) on the missing
    /// tail. `map_resident_tensor` compares the file length with the verified size before it maps.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn mapped_tensor_refuses_a_file_shortened_after_verification() {
        let file =
            OneTensorFile::write("map-short", b"public.mapped.short", [0x80000000, 0x3f800000, 0xbf800000, 0x40490fdb]);
        let mut source = file.open();
        assert!(source.map_resident_tensor(0).is_ok());
        file.shorten_by_one();
        assert!(source.map_resident_tensor(0).is_err());
        drop(source);
        std::fs::remove_file(&file.path).unwrap();
    }
}

mod next_source_id;
use next_source_id::*;
mod verified_gguf_bulk_run;
mod verified_gguf_capture_retention;
mod verified_gguf_file;
