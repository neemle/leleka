//! Resident tensor loading from the verified GGUF file: heap or huge-page copies, read-only file mappings (Linux and
//! Windows), and copy-out of a resident span, all under the indexed bounds and same-descriptor size checks.

use super::{
    FileSpan, GgufSourceFence, ResidentLoadError, ResidentStorage, ResidentTensor, Result, VerifiedGgufFile,
    next_source_id,
};

type LoadResult<T> = std::result::Result<T, ResidentLoadError>;

impl VerifiedGgufFile {
    /// Constructor is source-owned: arbitrary caller bytes cannot become a bank.
    pub(crate) fn load_resident_tensor(
        &mut self,
        tensor_number: usize,
        capacity_ceiling: usize,
    ) -> std::result::Result<ResidentTensor, ResidentLoadError> {
        let (_, _, length) = self.resident_extent(tensor_number)?;
        if length > capacity_ceiling {
            return Err(ResidentLoadError::Budget);
        }
        // Existing descriptor/source-size admission precedes allocation.
        self.stream_tensor(tensor_number, 0, 0, |_| Ok(())).map_err(ResidentLoadError::Source)?;
        #[cfg(target_os = "linux")]
        if crate::huge_pages::mode() != crate::huge_pages::Mode::Off {
            return self.load_huge(tensor_number, length, capacity_ceiling);
        }
        self.load_heap(tensor_number, length, capacity_ceiling)
    }

    /// (offset, bytes, length) of an indexed, non-empty tensor that fits the address space.
    fn resident_extent(&self, tensor_number: usize) -> LoadResult<(u64, u64, usize)> {
        let tensor = self
            .index
            .tensors
            .get(tensor_number)
            .ok_or_else(|| ResidentLoadError::Source("GGUF tensor index is out of bounds".into()))?;
        let length = usize::try_from(tensor.bytes).map_err(|e| ResidentLoadError::Source(e.into()))?;
        if length == 0 {
            return Err(ResidentLoadError::Source("resident tensor is empty".into()));
        }
        Ok((tensor.offset, tensor.bytes, length))
    }

    /// The same bytes in a huge-page mapping instead of the heap; refusals map as for the heap copy.
    #[cfg(target_os = "linux")]
    fn load_huge(
        &mut self,
        tensor_number: usize,
        length: usize,
        capacity_ceiling: usize,
    ) -> LoadResult<ResidentTensor> {
        let mut buffer = crate::huge_pages::HugeBuffer::allocate(length).map_err(|_| ResidentLoadError::Allocation)?;
        let charged_bytes = buffer.charged_len();
        if charged_bytes > capacity_ceiling {
            return Err(ResidentLoadError::Budget);
        }
        self.read_tensor_into(tensor_number, 0, buffer.as_mut_slice()).map_err(ResidentLoadError::Source)?;
        let source = self.source_id().map_err(ResidentLoadError::Source)?;
        Ok(ResidentTensor { source, tensor_number, bytes: ResidentStorage::Huge(buffer), charged_bytes })
    }

    fn load_heap(
        &mut self,
        tensor_number: usize,
        length: usize,
        capacity_ceiling: usize,
    ) -> LoadResult<ResidentTensor> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(length).map_err(|_| ResidentLoadError::Allocation)?;
        let charged_bytes = bytes.capacity();
        if charged_bytes > capacity_ceiling {
            return Err(ResidentLoadError::Budget);
        }
        bytes.resize(length, 0);
        let bytes =
            self.read_tensor_owned(tensor_number, 0, bytes.into_boxed_slice()).map_err(ResidentLoadError::Source)?;
        // The immutable real source owns this identity; no default allocation.
        let source = self.source_id().map_err(ResidentLoadError::Source)?;
        Ok(ResidentTensor { source, tensor_number, bytes: ResidentStorage::Owned(bytes), charged_bytes })
    }

    /// The identity of this source, assigned on first use.
    fn source_id(&mut self) -> Result<u64> {
        if let Some(source) = self.resident_source_id {
            return Ok(source);
        }
        let source = next_source_id()?;
        self.resident_source_id = Some(source);
        Ok(source)
    }

    /// The Original's `--mmap-experts` with the GGUF in place (`FileExpertSource::set_gguf`): the tensor's
    /// bytes are a read-only shared mapping of this verified file instead of a copy, so no RAM is committed
    /// for them; the OS file cache keeps what is read. Same descriptor, same indexed bounds and size checks
    /// as `load_resident_tensor`. `charged_bytes` is the mapped length (address space, not RAM).
    #[cfg(any(target_os = "linux", windows))]
    pub(crate) fn map_resident_tensor(
        &mut self,
        tensor_number: usize,
    ) -> std::result::Result<ResidentTensor, ResidentLoadError> {
        let (tensor_offset, tensor_bytes, length) = self.resident_extent(tensor_number)?;
        self.stream_tensor(tensor_number, 0, 0, |_| Ok(())).map_err(ResidentLoadError::Source)?;
        let absolute = self.mapped_absolute(tensor_offset, tensor_bytes)?;
        let granularity = mapping_granularity();
        let map_offset = absolute & !(granularity - 1);
        let start = usize::try_from(absolute - map_offset).map_err(|e| ResidentLoadError::Source(e.into()))?;
        let map_len =
            start.checked_add(length).ok_or_else(|| ResidentLoadError::Source("mapping length overflow".into()))?;
        self.check_size().map_err(ResidentLoadError::Source)?;
        let base = self.map_view(map_offset, map_len)?;
        let span = FileSpan { base, map_len, start, len: length };
        self.check_size().map_err(ResidentLoadError::Source)?;
        let source = self.source_id().map_err(ResidentLoadError::Source)?;
        Ok(ResidentTensor { source, tensor_number, bytes: ResidentStorage::Mapped(span), charged_bytes: length })
    }

    /// The absolute file offset of a tensor, after the indexed-file bounds check.
    #[cfg(any(target_os = "linux", windows))]
    fn mapped_absolute(&self, tensor_offset: u64, tensor_bytes: u64) -> LoadResult<u64> {
        let absolute = self
            .index
            .summary
            .data_start
            .checked_add(tensor_offset)
            .ok_or_else(|| ResidentLoadError::Source("GGUF tensor offset overflow".into()))?;
        if absolute.checked_add(tensor_bytes).is_none_or(|end| end > self.index.summary.file_size) {
            return Err(ResidentLoadError::Source("GGUF tensor exceeds indexed file".into()));
        }
        Ok(absolute)
    }

    /// A fresh shared mapping of the retained verified descriptor, read-only for a file on disk.
    #[cfg(target_os = "linux")]
    #[allow(unsafe_code)]
    fn map_view(&self, map_offset: u64, map_len: usize) -> LoadResult<*mut std::ffi::c_void> {
        let protection = if self.writable_views {
            rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE
        } else {
            rustix::mm::ProtFlags::READ
        };
        // SAFETY: a fresh shared mapping of the retained verified descriptor at a page-aligned offset inside the
        // indexed file; the kernel picks the address. No existing memory is replaced. A writable view exists only of
        // a file this process generated, and only shared references to its bytes are ever handed out.
        unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                map_len,
                protection,
                rustix::mm::MapFlags::SHARED,
                &self.file,
                map_offset,
            )
        }
        .map_err(|e| ResidentLoadError::Source(Box::new(std::io::Error::from(e))))
    }

    /// Windows: CreateFileMapping + MapViewOfFile(FILE_MAP_READ) of the retained verified handle; the view offset is
    /// a multiple of the 64 KiB allocation granularity (`mapping_granularity`), the same layout as the Linux mapping.
    #[cfg(windows)]
    #[allow(unsafe_code)]
    fn map_view(&self, map_offset: u64, map_len: usize) -> LoadResult<*mut std::ffi::c_void> {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: a fresh read-only view of the retained verified handle at a granularity-aligned offset inside the
        // indexed file.
        let view =
            unsafe { leleka_libc_shim::map_file_readonly(self.file.as_raw_handle().cast(), map_offset, map_len) };
        if view.is_null() {
            return Err(ResidentLoadError::Source(Box::new(std::io::Error::last_os_error())));
        }
        Ok(view)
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
        let length = u64::try_from(output.len())?;
        self.check_resident_span(resident, offset, length)?;
        let first = usize::try_from(offset)?;
        let end = first.checked_add(output.len()).ok_or("resident tensor offset overflow")?;
        let selected = resident.bytes.as_slice().get(first..end).ok_or("resident tensor extent")?;
        self.check_size()?;
        output.copy_from_slice(selected);
        self.check_size()?;
        Ok(output)
    }

    /// The indexed tensor of `resident` holds exactly its bytes, and `length` bytes at `offset` lie inside it and the
    /// file.
    fn check_resident_span(&self, resident: &ResidentTensor, offset: u64, length: u64) -> Result<()> {
        let tensor = self.index.tensors.get(resident.tensor_number).ok_or("GGUF tensor index is out of bounds")?;
        if tensor.bytes == 0
            || resident.bytes.len() as u64 != tensor.bytes
            || offset.checked_add(length).is_none_or(|end| end > tensor.bytes)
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
        if absolute.checked_add(length).is_none_or(|end| end > self.index.summary.file_size) {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn mapping_granularity() -> u64 {
    rustix::param::page_size() as u64
}

#[cfg(windows)]
fn mapping_granularity() -> u64 {
    leleka_libc_shim::allocation_granularity()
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
