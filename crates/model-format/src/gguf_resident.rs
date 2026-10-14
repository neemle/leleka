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
    bytes: Box<[u8]>,
    charged_bytes: usize,
}
impl ResidentTensor {
    pub(crate) fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }
    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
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
            bytes,
            charged_bytes,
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
            bytes,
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
        &self.bytes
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
}
