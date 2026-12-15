//! Optional draft head of Original `MtpDrafter::bind` (core/mtp.cpp:393-410,
//! 345-355): the main native head's rows for the token subset in
//! `rt/draft_vocab.bin`, plus the id -> subset-index map the coupled sampler's
//! penalties and the retained full-forward owner need.
//!
//! Original gathers on the device with `gather_rows` (the verify kernel) and
//! builds the inverse map only inside `setup_coupled`. The retained
//! `OriginalMtpRetainedFullWeights` takes the subset as one (ids, inverse) pair,
//! so the inverse map is built whenever a subset exists (one vocabulary-sized
//! int32 allocation); it is a consumer of the same host id list, not an
//! independent source. The gather uses the sealed `verify_gather_rows_*`
//! kernels of `original_verify` (same source as the Original `gather_rows`).
//!
//! Fail-closed addition: every id must lie in the vocabulary before the kernel
//! may index head rows with it.

use crate::original_mtp_bank::OriginalMtpLoadFailure;
use crate::original_mtp_coupled::subset_inverse;
use crate::original_mtp_rt::{self as rt, DraftVocab};
use crate::original_verify::{
    abi::{Arg, Command},
    gather_rows_module,
};
use crate::{Context, DeviceBuffer, Error, NativeHeadDispatch, Result, combine};
use std::{path::Path, rc::Rc};

const GRID: u32 = 48 * 8;
const BLOCK: u32 = 256;

/// The loaded subset head. The three allocations are shared with the retained
/// weights through `Rc`; this struct adds no copy.
pub struct OriginalMtpDraftHead<'ctx> {
    rows: Rc<DeviceBuffer<'ctx>>,
    ids: Rc<DeviceBuffer<'ctx>>,
    inverse: Rc<DeviceBuffer<'ctx>>,
    count: usize,
    row_bytes: usize,
}
impl<'ctx> OriginalMtpDraftHead<'ctx> {
    /// `n_dvocab_`.
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }
    /// `dhead_`: `count` gathered native-head rows.
    pub fn rows(&self) -> Rc<DeviceBuffer<'ctx>> {
        Rc::clone(&self.rows)
    }
    /// `dvocab_`: the subset's token ids (`count` int32).
    pub fn ids(&self) -> Rc<DeviceBuffer<'ctx>> {
        Rc::clone(&self.ids)
    }
    /// `dinv_`: token id -> first subset index or -1 (vocabulary-sized int32).
    pub fn inverse(&self) -> Rc<DeviceBuffer<'ctx>> {
        Rc::clone(&self.inverse)
    }
    /// `(forward, inverse)` in the order `OriginalMtpRetainedFullWeights` wants.
    pub fn subset_pair(&self) -> (Rc<DeviceBuffer<'ctx>>, Rc<DeviceBuffer<'ctx>>) {
        (self.ids(), self.inverse())
    }
    pub fn vram_bytes(&self) -> u64 {
        (self.rows.len() + self.ids.len() + self.inverse.len()) as u64
    }
}

/// The main native head the draft head is gathered from: its `NativeHead::weights()` allocation, the quantisation
/// kind, the column count and the vocabulary rows.
#[derive(Clone, Copy)]
pub struct OriginalMainHead<'a, 'ctx> {
    pub weights: &'a DeviceBuffer<'ctx>,
    pub kind: u32,
    pub columns: usize,
    pub vocabulary: usize,
}

/// The draft head the retained full-forward weights bind: the head allocation with its quantisation kind, the head
/// rows and the token-id vocabulary, the optional (forward, inverse) vocabulary subset and the dispatch profile.
pub struct FullForwardHead<'ctx> {
    pub weights: Rc<DeviceBuffer<'ctx>>,
    pub kind: u32,
    pub rows: usize,
    pub id_vocabulary: usize,
    pub subset: Option<(Rc<DeviceBuffer<'ctx>>, Rc<DeviceBuffer<'ctx>>)>,
    pub dispatch: NativeHeadDispatch,
}

/// The three device buffers of one row gather: the source rows, the row ids and the destination rows.
struct GatherBuffers<'a> {
    source: &'a DeviceBuffer<'a>,
    ids: &'a DeviceBuffer<'a>,
    destination: &'a DeviceBuffer<'a>,
}

impl<'ctx> Context<'ctx> {
    /// Returns `Ok(None)` exactly where Original ignores the file. `main.weights` is the main
    /// `NativeHead::weights()` allocation (`vocabulary` rows of `columns` elements in `kind`).
    pub fn original_mtp_draft_head(
        &'ctx self,
        directory: &Path,
        main: OriginalMainHead<'_, 'ctx>,
    ) -> std::result::Result<Option<OriginalMtpDraftHead<'ctx>>, OriginalMtpLoadFailure> {
        let OriginalMainHead { weights: head, kind: head_kind, columns, vocabulary } = main;
        let ids = match rt::read_draft_vocab(directory)? {
            DraftVocab::Absent => return Ok(None),
            DraftVocab::Subset(ids) => ids,
        };
        rt::validate_subset(&ids, vocabulary)?;
        let row_bytes = self.draft_head_row_bytes(head, head_kind, columns, vocabulary)?;
        let (forward, rows) = self.gather_subset(head, &ids, row_bytes)?;
        let inverse_buffer = self.upload_inverse(vocabulary, &ids)?;
        Ok(Some(OriginalMtpDraftHead {
            rows: Rc::new(rows),
            ids: Rc::new(forward),
            inverse: Rc::new(inverse_buffer),
            count: ids.len(),
            row_bytes,
        }))
    }

    /// The row size of the main head when it can hold the subset gather.
    fn draft_head_row_bytes(
        &self,
        head: &DeviceBuffer<'ctx>,
        head_kind: u32,
        columns: usize,
        vocabulary: usize,
    ) -> std::result::Result<usize, OriginalMtpLoadFailure> {
        if !crate::native_head_supported(head_kind) {
            return Err(head_refusal(Error::UnsupportedQwenOperation));
        }
        let row_bytes = crate::native_head_row_bytes(head_kind, columns).map_err(head_refusal)?;
        let expected = row_bytes.checked_mul(vocabulary).ok_or_else(|| head_refusal(Error::InvalidSize))?;
        if !std::ptr::eq(head.context, self) {
            return Err(head_refusal(Error::ContextMismatch));
        }
        if head.len() != expected {
            return Err(head_refusal(Error::ShapeMismatch { expected, actual: head.len() }));
        }
        Ok(row_bytes)
    }

    /// Uploads the subset ids and gathers their rows of the main head; returns `(ids, rows)`.
    fn gather_subset(
        &'ctx self,
        head: &DeviceBuffer<'ctx>,
        ids: &[i32],
        row_bytes: usize,
    ) -> std::result::Result<(DeviceBuffer<'ctx>, DeviceBuffer<'ctx>), OriginalMtpLoadFailure> {
        let count = ids.len();
        let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let mut forward = self.allocate(id_bytes.len()).map_err(head_refusal)?;
        let rows = self
            .allocate(count.checked_mul(row_bytes).ok_or_else(|| head_refusal(Error::InvalidSize))?)
            .map_err(head_refusal)?;
        forward.copy_from(&id_bytes).map_err(head_refusal)?;
        self.gather_rows(GatherBuffers { source: head, ids: &forward, destination: &rows }, row_bytes, count)
            .map_err(|cause| OriginalMtpLoadFailure::new("mtp: the draft head gather failed", Some(cause)))?;
        Ok((forward, rows))
    }

    /// First-occurrence inverse map from the same host list that was uploaded.
    fn upload_inverse(
        &'ctx self,
        vocabulary: usize,
        ids: &[i32],
    ) -> std::result::Result<DeviceBuffer<'ctx>, OriginalMtpLoadFailure> {
        let inverse = subset_inverse(vocabulary, ids).map_err(|_| head_refusal(Error::HostAllocation))?;
        let inverse_bytes: Vec<u8> = inverse.iter().flat_map(|i| i.to_le_bytes()).collect();
        let mut inverse_buffer = self.allocate(inverse_bytes.len()).map_err(|cause| {
            OriginalMtpLoadFailure::new("mtp: the coupled draft sampler's token map does not fit", Some(cause))
        })?;
        inverse_buffer.copy_from(&inverse_bytes).map_err(head_refusal)?;
        Ok(inverse_buffer)
    }

    /// `strata::kernels::gather_rows(src, row_bytes, ids, n, dst, nullptr)` then
    /// `cudaDeviceSynchronize`: one launch on the legacy stream, completed
    /// before return. A launch or drain failure poisons the context.
    fn gather_rows(&self, buffers: GatherBuffers<'_>, row_bytes: usize, rows: usize) -> Result<()> {
        let GatherBuffers { source, ids, destination } = buffers;
        let (name, unit) = gather_kernel(row_bytes);
        let mut command = Command::new(
            name,
            [GRID, 1, 1],
            [BLOCK, 1, 1],
            0,
            vec![
                Arg::Address(buffer_address(source)?),
                Arg::I64(i64::try_from(row_bytes / unit).map_err(|_| Error::InvalidSize)?),
                Arg::Address(buffer_address(ids)?),
                Arg::I64(i64::try_from(rows).map_err(|_| Error::InvalidSize)?),
                Arg::Address(buffer_address(destination)?),
            ],
        )?;
        self.launch_gather(&mut command)
    }
    fn launch_gather(&self, command: &mut Command) -> Result<()> {
        let guard = self.enter()?;
        let operation = (|| {
            let module = gather_rows_module()?;
            let launched = module.launch(0, command);
            let drained = if launched.is_ok() { self.driver.api.synchronize() } else { Ok(()) };
            combine(combine(launched, drained), module.close())
        })();
        let pop = guard.finish();
        if operation.is_err() || pop.is_err() {
            self.poison();
            self.retain_driver();
        }
        combine(operation, pop)
    }
}

/// Kernel element width follows verify_kernels.cu: 16 / 4 / 1 byte copies.
fn gather_kernel(row_bytes: usize) -> (&'static str, usize) {
    if row_bytes.is_multiple_of(16) {
        ("verify_gather_rows_16", 16)
    } else if row_bytes.is_multiple_of(4) {
        ("verify_gather_rows_4", 4)
    } else {
        ("verify_gather_rows_1", 1)
    }
}

fn head_refusal(cause: Error) -> OriginalMtpLoadFailure {
    OriginalMtpLoadFailure::new("mtp: the draft head does not fit", Some(cause))
}

fn buffer_address(b: &DeviceBuffer<'_>) -> Result<u64> {
    Ok(b.handle.ok_or(Error::ContextPoisoned)?.qwen_address())
}
