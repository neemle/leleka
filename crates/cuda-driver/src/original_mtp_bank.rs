//! Device half of Original `MtpDrafter::load` (core/mtp.cpp:151-205): the dense
//! and expert banks of an RT directory placed on the device, then the nine-name
//! check, in the Original order and with the Original failure texts.
//!
//! Original uploads `dense.bin` as ONE allocation and keeps a name -> offset
//! table. The retained Rust consumers (`OriginalMtpRetainedScalarWeights`,
//! `OriginalMtpRetainedFullWeights`) accept only one exactly-sized, mutually
//! non-overlapping `DeviceBuffer` per role, so each indexed tensor is uploaded
//! as its own allocation from the same whole-file read. The allocations cover only the indexed tensors, so the
//! device total is `dense.bin` minus its inter-tensor alignment padding; `vram_bytes()` still reports the
//! Original's `vram_` (the whole `dense.bin` length, `WeightBankPlan::dense_file_bytes`, plus the experts). The expert
//! bank is the single `n_expert * BLOB` allocation, filled by the 64 MiB synchronous chunk loop.
//!
//! Nothing here claims numerical or role correctness beyond container facts:
//! role names, kinds and shapes are validated by the consumer that binds them.

use crate::original_mtp_loader::{EXPERT_READ_BYTES, LoaderError, REQUIRED_Q8_NAMES, WeightBankPlan};
use crate::original_mtp_rt::{self as rt, RtError, StreamError, TensorEntry};
use crate::{Context, DeviceBuffer, Error};
use std::{
    cell::RefCell,
    fmt,
    path::{Path, PathBuf},
    rc::Rc,
};

pub use crate::original_mtp_rt::OriginalMtpTensorKind;

/// A load refusal with the Original `err` string and, when a CUDA operation was
/// involved, its driver error (which may mean the context is poisoned).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OriginalMtpLoadFailure {
    message: String,
    cause: Option<Error>,
}
impl OriginalMtpLoadFailure {
    pub(crate) fn new(message: impl Into<String>, cause: Option<Error>) -> Self {
        Self { message: message.into(), cause }
    }
    pub fn message(&self) -> &str {
        &self.message
    }
    pub fn cause(&self) -> Option<&Error> {
        self.cause.as_ref()
    }
}
impl From<RtError> for OriginalMtpLoadFailure {
    fn from(error: RtError) -> Self {
        Self::new(error.message(), None)
    }
}
impl From<LoaderError> for OriginalMtpLoadFailure {
    fn from(error: LoaderError) -> Self {
        Self::new(error.message(), None)
    }
}
impl fmt::Display for OriginalMtpLoadFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.cause {
            Some(cause) => write!(f, "{} ({cause:?})", self.message),
            None => f.write_str(&self.message),
        }
    }
}
impl std::error::Error for OriginalMtpLoadFailure {}

/// One indexed `dense.bin` tensor, resident on the device.
pub struct OriginalMtpRtTensor<'ctx> {
    entry: TensorEntry,
    buffer: Rc<DeviceBuffer<'ctx>>,
}
impl<'ctx> OriginalMtpRtTensor<'ctx> {
    pub fn name(&self) -> &str {
        &self.entry.name
    }
    pub fn kind(&self) -> OriginalMtpTensorKind {
        self.entry.kind
    }
    pub fn rows(&self) -> usize {
        self.entry.rows as usize
    }
    pub fn columns(&self) -> usize {
        self.entry.columns as usize
    }
    pub fn bytes(&self) -> usize {
        self.buffer.len()
    }
    /// The retained allocation itself (shared ownership), never a copy.
    pub fn buffer(&self) -> Rc<DeviceBuffer<'ctx>> {
        Rc::clone(&self.buffer)
    }
}

/// The loaded RT directory: `dense_` / `experts_` of the Original drafter.
pub struct OriginalMtpRtBank<'ctx> {
    context: &'ctx Context<'ctx>,
    directory: PathBuf,
    tensors: Vec<OriginalMtpRtTensor<'ctx>>,
    experts: Rc<DeviceBuffer<'ctx>>,
    expert_count: usize,
    dense_file_bytes: u64,
    device: i32,
}
impl<'ctx> OriginalMtpRtBank<'ctx> {
    pub fn directory(&self) -> &Path {
        &self.directory
    }
    /// `cudaGetDevice` at load: the device the drafter lives on.
    pub fn device(&self) -> i32 {
        self.device
    }
    pub fn tensors(&self) -> &[OriginalMtpRtTensor<'ctx>] {
        &self.tensors
    }
    /// `f32()/bf16()/q8()`: the tensor with this name and exactly this kind.
    pub fn tensor(&self, name: &str, kind: OriginalMtpTensorKind) -> Option<&OriginalMtpRtTensor<'ctx>> {
        self.tensors.iter().find(|t| t.entry.name == name && t.entry.kind == kind)
    }
    pub fn experts(&self) -> Rc<DeviceBuffer<'ctx>> {
        Rc::clone(&self.experts)
    }
    pub fn expert_count(&self) -> usize {
        self.expert_count
    }
    /// Length of `dense.bin` as loaded.
    pub fn dense_file_bytes(&self) -> u64 {
        self.dense_file_bytes
    }
    /// `vram_` of the Original after the two banks: `dense.bin` + experts.
    pub fn vram_bytes(&self) -> u64 {
        self.dense_file_bytes + self.experts.len() as u64
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<(), Error> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let owned = self
            .tensors
            .iter()
            .map(|t| &*t.buffer)
            .chain(std::iter::once(&*self.experts))
            .all(|b| std::ptr::eq(b.context, c));
        if owned { Ok(()) } else { Err(Error::ContextMismatch) }
    }
}

impl<'ctx> Context<'ctx> {
    /// `MtpDrafter::load` steps `files` through the required-name check.
    /// Order: device capture, `dense.txt`, `dense.bin`, dense upload, `experts.bin`
    /// open, expert allocation, chunk loop, nine-name check. Host-only
    /// validation (extents, finiteness) runs before any CUDA allocation so a
    /// malformed pack never spends device memory.
    pub fn original_mtp_rt_bank(
        &'ctx self,
        directory: &Path,
        n_expert: usize,
    ) -> Result<OriginalMtpRtBank<'ctx>, OriginalMtpLoadFailure> {
        if self.is_poisoned() {
            return Err(OriginalMtpLoadFailure::new("mtp: the CUDA context is poisoned", Some(Error::ContextPoisoned)));
        }
        if n_expert == 0 {
            return Err(LoaderError::Geometry.into());
        }
        let device = self.device_ordinal();
        let (index, blob, plan) = self.read_dense_pack(directory, n_expert)?;
        let tensors = self.upload_dense(&index, &blob)?;
        // Original frees the host blob at the end of its dense block.
        drop(blob);
        let experts = self.stream_expert_bank(directory, n_expert)?;
        // Original checks the nine names only after both banks exist.
        index.check_required(REQUIRED_Q8_NAMES)?;
        let experts = expert_bank_present(experts)?;
        Ok(OriginalMtpRtBank {
            context: self,
            directory: directory.to_owned(),
            tensors,
            experts: Rc::new(experts),
            expert_count: n_expert,
            dense_file_bytes: plan.dense_file_bytes,
            device,
        })
    }

    /// Host-only reads and validation of the dense pack; the device budget is checked before anything is allocated.
    fn read_dense_pack(
        &self,
        directory: &Path,
        n_expert: usize,
    ) -> Result<(rt::DenseIndex, Vec<u8>, WeightBankPlan), OriginalMtpLoadFailure> {
        let index = rt::read_index(directory)?;
        let blob = rt::read_dense(directory)?;
        index.validate_extents(blob.len() as u64)?;
        index.validate_finite(&blob)?;
        let plan = WeightBankPlan::new(blob.len() as u64, n_expert as u64, &self.serving().draft_shape())?;
        let need = usize::try_from(plan.device_bytes).map_err(|_| LoaderError::Overflow)?;
        if self.allocated_bytes().checked_add(need).is_none_or(|total| total > self.budget_bytes()) {
            return Err(self.dense_failure(blob.len(), Error::BudgetExceeded));
        }
        Ok((index, blob, plan))
    }

    /// One device allocation per indexed tensor, filled from the whole-file read.
    fn upload_dense(
        &'ctx self,
        index: &rt::DenseIndex,
        blob: &[u8],
    ) -> Result<Vec<OriginalMtpRtTensor<'ctx>>, OriginalMtpLoadFailure> {
        let mut tensors = Vec::new();
        tensors.try_reserve_exact(index.tensors().len()).map_err(|_| RtError::Host)?;
        for entry in index.tensors() {
            let bytes = index.slice(entry, blob)?;
            let mut buffer = self.allocate(bytes.len()).map_err(|e| self.dense_failure(blob.len(), e))?;
            buffer
                .copy_from(bytes)
                .map_err(|e| OriginalMtpLoadFailure::new("mtp: dense weights upload failed", Some(e)))?;
            tensors.push(OriginalMtpRtTensor { entry: entry.clone(), buffer: Rc::new(buffer) });
        }
        Ok(tensors)
    }

    /// The expert bank: one allocation, filled by the synchronous chunk loop of the experts file.
    fn stream_expert_bank(
        &'ctx self,
        directory: &Path,
        n_expert: usize,
    ) -> Result<Option<DeviceBuffer<'ctx>>, OriginalMtpLoadFailure> {
        let blob = self.serving().draft_shape().expert_blob_bytes() as u64;
        let expert_bytes = rt::expert_bank_bytes(n_expert as u64, blob)?;
        let size = usize::try_from(expert_bytes).map_err(|_| LoaderError::Overflow)?;
        let experts: RefCell<Option<DeviceBuffer<'ctx>>> = RefCell::new(None);
        let streamed = rt::stream_experts(
            directory,
            expert_bytes,
            EXPERT_READ_BYTES as usize,
            || self.alloc_expert_bank(&experts, size, n_expert),
            |offset, chunk| write_expert_chunk(&experts, blob, (offset, chunk)),
        );
        match streamed {
            Ok(()) => {}
            Err(StreamError::Rt(error)) => return Err(error.into()),
            Err(StreamError::Sink(failure)) => return Err(failure),
        }
        Ok(experts.into_inner())
    }

    fn alloc_expert_bank(
        &'ctx self,
        slot: &RefCell<Option<DeviceBuffer<'ctx>>>,
        size: usize,
        n_expert: usize,
    ) -> Result<(), OriginalMtpLoadFailure> {
        let buffer = self.allocate(size).map_err(|e| {
            OriginalMtpLoadFailure::new(format!("mtp: the {n_expert} experts do not fit in VRAM"), Some(e))
        })?;
        *slot.borrow_mut() = Some(buffer);
        Ok(())
    }

    /// mtp.cpp:174-179 text, with the budget refusal playing `cudaMalloc`'s.
    fn dense_failure(&self, requested: usize, cause: Error) -> OriginalMtpLoadFailure {
        let free = match self.memory_info() {
            Ok((free, _)) => format!("{} MiB", free >> 20),
            Err(_) => "unknown".to_owned(),
        };
        OriginalMtpLoadFailure::new(
            format!(
                "mtp: dense weights allocation failed, requested {} MiB, CUDA{} free {free}",
                requested >> 20,
                self.device_ordinal()
            ),
            Some(cause),
        )
    }
}

fn write_expert_chunk(
    slot: &RefCell<Option<DeviceBuffer<'_>>>,
    blob: u64,
    (offset, chunk): (u64, &[u8]),
) -> Result<(), OriginalMtpLoadFailure> {
    if !rt::expert_scales_finite(offset, chunk, blob) {
        return Err(RtError::NonFinite("experts.bin".into()).into());
    }
    let mut slot = slot.borrow_mut();
    let buffer = slot
        .as_mut()
        .ok_or_else(|| OriginalMtpLoadFailure::new("mtp: expert bank is absent", Some(Error::ContextPoisoned)))?;
    let at = usize::try_from(offset).map_err(|_| LoaderError::Overflow)?;
    buffer
        .copy_from_range(at, chunk)
        .map_err(|e| OriginalMtpLoadFailure::new("mtp: experts.bin upload failed", Some(e)))
}

fn expert_bank_present(experts: Option<DeviceBuffer<'_>>) -> Result<DeviceBuffer<'_>, OriginalMtpLoadFailure> {
    experts.ok_or_else(|| OriginalMtpLoadFailure::new("mtp: expert bank is absent", Some(Error::ContextPoisoned)))
}

/// Size probe of `rt/draft_vocab.bin` for `bind_bytes` (`fopen` + `ftell`).
pub fn original_mtp_draft_vocab_bytes(directory: &Path) -> Option<u64> {
    rt::observed_draft_vocab_bytes(directory)
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod gpu_tests;
