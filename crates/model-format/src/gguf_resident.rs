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
fn next_source_id() -> Result<u64> {
    let mut current = NEXT_SOURCE_ID.load(Ordering::Relaxed);
    loop {
        let next = current
            .checked_add(1)
            .ok_or("resident source identity exhausted")?;
        match NEXT_SOURCE_ID.compare_exchange(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(current),
            Err(actual) => current = actual,
        }
    }
}

pub(crate) struct ResidentTensor {
    source: u64,
    tensor_number: usize,
    bytes: ResidentStorage,
    charged_bytes: usize,
}
impl ResidentTensor {
    pub(crate) fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }
    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }
    /// True when the bytes are the verified file's own pages (the Original's `--mmap-experts` GGUF-in-place
    /// source), false for an owned RAM copy.
    pub(crate) fn file_mapped(&self) -> bool {
        matches!(self.bytes, ResidentStorage::Mapped(_))
    }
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
impl ResidentStorage {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Mapped(span) => span.as_slice(),
            #[cfg(target_os = "linux")]
            Self::Huge(buffer) => buffer.as_slice(),
        }
    }
    fn len(&self) -> usize {
        self.as_slice().len()
    }
}
impl std::ops::Deref for ResidentStorage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// A `PROT_READ`/`MAP_SHARED` mapping of one tensor's exact byte range of a verified file (rounded out to
/// pages for the kernel, never exposed beyond the tensor). Unmapped on drop.
pub(crate) struct FileSpan {
    base: *mut std::ffi::c_void,
    map_len: usize,
    start: usize,
    len: usize,
}
impl FileSpan {
    #[allow(unsafe_code)]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `base..base+map_len` is a live read-only mapping owned by `self`; `start + len <= map_len`
        // was checked at construction. The source file's stability is the `VerifiedGgufFile` contract (its
        // contents must not change while the handle and anything retained from it are alive).
        unsafe { std::slice::from_raw_parts(self.base.cast::<u8>().add(self.start), self.len) }
    }
}
impl Drop for FileSpan {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        // SAFETY: exact base/length returned by mmap; no borrow of the slice outlives `self`.
        unsafe {
            let _ = rustix::mm::munmap(self.base, self.map_len);
        }
        #[cfg(windows)]
        // SAFETY: exact view base returned by `map_file_readonly`; no borrow of the slice outlives `self`.
        unsafe {
            let _ = leleka_libc_shim::unmap_file(self.base);
        }
    }
}

impl VerifiedGgufFile {
    /// Constructor is source-owned: arbitrary caller bytes cannot become a bank.
    pub(crate) fn load_resident_tensor(
        &mut self,
        tensor_number: usize,
        capacity_ceiling: usize,
    ) -> std::result::Result<ResidentTensor, ResidentLoadError> {
        let tensor = self.index.tensors.get(tensor_number).ok_or_else(|| {
            ResidentLoadError::Source("GGUF tensor index is out of bounds".into())
        })?;
        let length =
            usize::try_from(tensor.bytes).map_err(|e| ResidentLoadError::Source(e.into()))?;
        if length == 0 {
            return Err(ResidentLoadError::Source("resident tensor is empty".into()));
        }
        if length > capacity_ceiling {
            return Err(ResidentLoadError::Budget);
        }
        // Existing descriptor/source-size admission precedes allocation.
        self.stream_tensor(tensor_number, 0, 0, |_| Ok(()))
            .map_err(ResidentLoadError::Source)?;
        #[cfg(target_os = "linux")]
        if crate::huge_pages::mode() != crate::huge_pages::Mode::Off {
            // The same bytes in a huge-page mapping instead of the heap; refusals map as for the heap copy.
            let mut buffer = crate::huge_pages::HugeBuffer::allocate(length).map_err(|_| ResidentLoadError::Allocation)?;
            let charged_bytes = buffer.charged_len();
            if charged_bytes > capacity_ceiling {
                return Err(ResidentLoadError::Budget);
            }
            self.read_tensor_into(tensor_number, 0, buffer.as_mut_slice())
                .map_err(ResidentLoadError::Source)?;
            let source = match self.resident_source_id {
                Some(source) => source,
                None => {
                    let source = next_source_id().map_err(ResidentLoadError::Source)?;
                    self.resident_source_id = Some(source);
                    source
                }
            };
            return Ok(ResidentTensor {
                source,
                tensor_number,
                bytes: ResidentStorage::Huge(buffer),
                charged_bytes,
            });
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| ResidentLoadError::Allocation)?;
        let charged_bytes = bytes.capacity();
        if charged_bytes > capacity_ceiling {
            return Err(ResidentLoadError::Budget);
        }
        bytes.resize(length, 0);
        let bytes = self
            .read_tensor_owned(tensor_number, 0, bytes.into_boxed_slice())
            .map_err(ResidentLoadError::Source)?;
        // The immutable real source owns this identity; no default allocation.
        let source = match self.resident_source_id {
            Some(source) => source,
            None => {
                let source = next_source_id().map_err(ResidentLoadError::Source)?;
                self.resident_source_id = Some(source);
                source
            }
        };
        Ok(ResidentTensor {
            source,
            tensor_number,
            bytes: ResidentStorage::Owned(bytes),
            charged_bytes,
        })
    }
    /// The Original's `--mmap-experts` with the GGUF in place (`FileExpertSource::set_gguf`): the tensor's
    /// bytes are a read-only shared mapping of this verified file instead of a copy, so no RAM is committed
    /// for them; the OS file cache keeps what is read. Same descriptor, same indexed bounds and size checks
    /// as `load_resident_tensor`. `charged_bytes` is the mapped length (address space, not RAM).
    #[cfg(any(target_os = "linux", windows))]
    #[allow(unsafe_code)]
    pub(crate) fn map_resident_tensor(
        &mut self,
        tensor_number: usize,
    ) -> std::result::Result<ResidentTensor, ResidentLoadError> {
        let (tensor_offset, tensor_bytes) = {
            let tensor = self.index.tensors.get(tensor_number).ok_or_else(|| {
                ResidentLoadError::Source("GGUF tensor index is out of bounds".into())
            })?;
            (tensor.offset, tensor.bytes)
        };
        let length =
            usize::try_from(tensor_bytes).map_err(|e| ResidentLoadError::Source(e.into()))?;
        if length == 0 {
            return Err(ResidentLoadError::Source("resident tensor is empty".into()));
        }
        self.stream_tensor(tensor_number, 0, 0, |_| Ok(()))
            .map_err(ResidentLoadError::Source)?;
        let absolute = self
            .index
            .summary
            .data_start
            .checked_add(tensor_offset)
            .ok_or_else(|| ResidentLoadError::Source("GGUF tensor offset overflow".into()))?;
        if absolute
            .checked_add(tensor_bytes)
            .is_none_or(|end| end > self.index.summary.file_size)
        {
            return Err(ResidentLoadError::Source("GGUF tensor exceeds indexed file".into()));
        }
        #[cfg(target_os = "linux")]
        let page = rustix::param::page_size() as u64;
        #[cfg(windows)]
        let page = leleka_libc_shim::allocation_granularity();
        let map_offset = absolute & !(page - 1);
        let start = usize::try_from(absolute - map_offset)
            .map_err(|e| ResidentLoadError::Source(e.into()))?;
        let map_len = start
            .checked_add(length)
            .ok_or_else(|| ResidentLoadError::Source("mapping length overflow".into()))?;
        self.check_size().map_err(ResidentLoadError::Source)?;
        // SAFETY: a fresh read-only shared mapping of the retained verified descriptor at a page-aligned
        // offset inside the indexed file; the kernel picks the address. No existing memory is replaced.
        #[cfg(target_os = "linux")]
        let base = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                map_len,
                rustix::mm::ProtFlags::READ,
                rustix::mm::MapFlags::SHARED,
                &self.file,
                map_offset,
            )
        }
        .map_err(|e| ResidentLoadError::Source(Box::new(std::io::Error::from(e))))?;
        // Windows: CreateFileMapping + MapViewOfFile(FILE_MAP_READ) of the retained verified handle; the view offset is
        // a multiple of the 64 KiB allocation granularity (`page` above), the same layout as the Linux mapping.
        #[cfg(windows)]
        let base = {
            use std::os::windows::io::AsRawHandle;
            // SAFETY: a fresh read-only view of the retained verified handle at a granularity-aligned offset inside the indexed file.
            let view = unsafe { leleka_libc_shim::map_file_readonly(self.file.as_raw_handle().cast(), map_offset, map_len) };
            if view.is_null() {
                return Err(ResidentLoadError::Source(Box::new(std::io::Error::last_os_error())));
            }
            view
        };
        let span = FileSpan { base, map_len, start, len: length };
        self.check_size().map_err(ResidentLoadError::Source)?;
        let source = match self.resident_source_id {
            Some(source) => source,
            None => {
                let source = next_source_id().map_err(ResidentLoadError::Source)?;
                self.resident_source_id = Some(source);
                source
            }
        };
        Ok(ResidentTensor {
            source,
            tensor_number,
            bytes: ResidentStorage::Mapped(span),
            charged_bytes: length,
        })
    }
    /// Copies a real source-owned bank span, with unchanged indexed bounds and
    /// same-FD pre/post size checks. A hit intentionally does not seek/read FD.
    pub(crate) fn copy_resident_tensor(
        &self,
        resident: &ResidentTensor,
        offset: u64,
        mut output: Box<[u8]>,
    ) -> Result<Box<[u8]>> {
        if self.resident_source_id != Some(resident.source) {
            return Err("resident tensor source identity mismatch".into());
        }
        let tensor = self
            .index
            .tensors
            .get(resident.tensor_number)
            .ok_or("GGUF tensor index is out of bounds")?;
        let length = u64::try_from(output.len())?;
        if tensor.bytes == 0
            || resident.bytes.len() as u64 != tensor.bytes
            || offset
                .checked_add(length)
                .is_none_or(|end| end > tensor.bytes)
        {
            return Err("GGUF tensor byte range is out of bounds".into());
        }
        let absolute = self
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .and_then(|start| start.checked_add(offset))
            .ok_or("GGUF tensor offset overflow")?;
        if absolute
            .checked_add(length)
            .is_none_or(|end| end > self.index.summary.file_size)
        {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        let first = usize::try_from(offset)?;
        let end = first
            .checked_add(output.len())
            .ok_or("resident tensor offset overflow")?;
        let selected = resident
            .bytes
            .as_slice()
            .get(first..end)
            .ok_or("resident tensor extent")?;
        self.check_size()?;
        output.copy_from_slice(selected);
        self.check_size()?;
        Ok(output)
    }
}
impl GgufSourceFence<'_> {
    pub(crate) fn copy_resident_tensor(
        &self,
        tensor: &ResidentTensor,
        offset: u64,
        output: Box<[u8]>,
    ) -> Result<Box<[u8]>> {
        self.source.copy_resident_tensor(tensor, offset, output)
    }
}

#[cfg(test)]
#[path = "gguf_resident_sdet.rs"]
mod sdet;

impl VerifiedGgufFile {
    pub(crate) fn capture_source_identity(&mut self) -> Result<u64> {
        self.check_size()?;
        if let Some(source) = self.resident_source_id {
            return Ok(source);
        }
        let source = next_source_id()?;
        self.resident_source_id = Some(source);
        Ok(source)
    }
    pub(crate) fn admit_captured_tensor(
        &mut self,
        source: u64,
        tensor_number: usize,
        bytes: Box<[u8]>,
        charged_bytes: usize,
    ) -> Result<ResidentTensor> {
        if self.resident_source_id != Some(source)
            || self
                .index
                .tensors
                .get(tensor_number)
                .is_none_or(|tensor| tensor.bytes != bytes.len() as u64 || tensor.bytes == 0)
            || charged_bytes < bytes.len()
        {
            return Err("GGUF resident source identity mismatch".into());
        }
        self.stream_tensor(tensor_number, 0, 0, |_| Ok(()))?;
        Ok(ResidentTensor {
            source,
            tensor_number,
            bytes: ResidentStorage::Owned(bytes),
            charged_bytes,
        })
    }
}

impl VerifiedGgufFile {
    pub(crate) fn validate_capture_identity(&self, source: u64) -> Result<()> {
        if self.resident_source_id != Some(source) {
            return Err("GGUF resident source identity mismatch".into());
        }
        self.check_size()
    }
}

// Retains the initialized Box itself; Rc payload is only the small owner.
impl ResidentTensor {
    pub(crate) fn into_retained(self) -> std::rc::Rc<Self> {
        std::rc::Rc::new(self)
    }
    pub(crate) fn retained_bytes(&self) -> &[u8] {
        self.bytes.as_slice()
    }
    pub(crate) const fn retention_metadata_bytes() -> usize {
        std::mem::size_of::<Self>() + 2 * std::mem::size_of::<usize>()
    }
}
impl VerifiedGgufFile {
    pub(crate) fn validate_retained_tensor(&self, resident: &ResidentTensor) -> Result<()> {
        if self.resident_source_id != Some(resident.source) {
            return Err("resident tensor source identity mismatch".into());
        }
        let tensor = self
            .index
            .tensors
            .get(resident.tensor_number)
            .ok_or("GGUF tensor index is out of bounds")?;
        if tensor.bytes == 0
            || resident.bytes.len() as u64 != tensor.bytes
            || resident.charged_bytes < resident.bytes.len()
        {
            return Err("resident tensor extent".into());
        }
        let end = self
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .and_then(|start| start.checked_add(tensor.bytes))
            .ok_or("GGUF tensor offset overflow")?;
        if end > self.index.summary.file_size {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        self.check_size()
    }
}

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
