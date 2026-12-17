//! One large parallel read for a run of resident tensors: the run is the largest group of the requested tensors
//! that are neighbours in the indexed file and fit the ceiling, and every block it reads is placed straight into
//! the memory its tensor keeps, so the payload is never held a second time and no file-sized buffer is copied out.
//! The ceiling admits the blocks the reader holds over the span as well as the tensors it keeps.

use super::{ResidentLoadError, ResidentStorage, ResidentTensor, VerifiedGgufFile};
use crate::bulk_read::{self, Plan};
use std::sync::Mutex;

type RunResult<T> = std::result::Result<T, ResidentLoadError>;

/// A maximal group of the requested tensors: neighbours in the indexed file, nothing else the index names in the
/// gaps between them, and at most `ceiling` tensor bytes all together.
struct Run {
    numbers: Vec<usize>,
    /// The first byte of the file the read covers.
    start: u64,
    /// Bytes of file the read covers, the gaps included.
    span: u64,
    /// Bytes the tensors keep, the gaps excluded.
    payload: usize,
    /// Whether the bulk reader runs over this span: `planned_run` sets it only when the blocks that reader holds
    /// fit in `ceiling` beside the payload. A run read without the reader holds no blocks at all.
    read_in_one_read: bool,
}

/// One tensor of a run: where its bytes are in the file, and the memory they are read into.
struct Slot {
    number: usize,
    start: u64,
    len: usize,
    charged: usize,
    storage: ResidentStorage,
}

/// Places each block of the run into the memory that keeps it, splitting a block that straddles two tensors.
struct Placement<'a> {
    /// The absolute start and the length of each destination, in the order the run reads them.
    table: Vec<(u64, usize)>,
    destinations: Vec<Mutex<&'a mut [u8]>>,
}

impl VerifiedGgufFile {
    /// Reads `numbers[from ..]` in as few large parallel reads as the file layout and `ceiling` allow, placing
    /// every block straight into the memory its tensor keeps, and advances `from` past the tensors it loaded.
    /// Every admission `load_resident_tensor` makes is made here too, once per tensor of the run, and a run read
    /// by the bulk reader is admitted for the blocks that reader holds over its span as well as for its tensors.
    pub(crate) fn load_resident_run(
        &mut self,
        numbers: &[usize],
        from: &mut usize,
        ceiling: usize,
    ) -> RunResult<Vec<ResidentTensor>> {
        // The whole span is read through the holder of the run's first tensor, so it is only sound where one
        // descriptor reaches every byte of it. The guard sits where the assumption is used, not only in the
        // caller that routes around it.
        if self.has_external_tensors() {
            return Err(ResidentLoadError::Source(
                "a resident run reads one file, and this source serves some tensors from files of their own".into(),
            ));
        }
        let plan = Plan::from_env();
        let run = self.planned_run(numbers, *from, ceiling, plan)?;
        let tensors = if run.read_in_one_read {
            self.load_run_in_one_read(&run, ceiling, plan)?
        } else {
            self.load_run_tensor_by_tensor(&run, ceiling)?
        };
        self.check_size().map_err(ResidentLoadError::Source)?;
        *from += run.numbers.len();
        Ok(tensors)
    }

    /// The run to read at `numbers[from]`, which always holds at least that tensor: the largest group of
    /// neighbours `ceiling` admits for its tensors, shortened to the largest group the bulk reader can hold once
    /// the blocks it holds are charged beside them. A group the reader cannot hold even for one tensor is kept
    /// whole and read without the reader, which holds no blocks; a ceiling too small for one tensor is refused by
    /// the allocation, as the tensor-by-tensor load refuses it.
    fn planned_run(&self, numbers: &[usize], from: usize, ceiling: usize, plan: Plan) -> RunResult<Run> {
        let mut run = Run { numbers: Vec::new(), start: 0, span: 0, payload: 0, read_in_one_read: false };
        // The longest prefix of the run the reader holds with its own blocks charged, as (tensors, span, payload):
        // room for the blocks is made by shortening the run, never by reading fewer bytes than were asked for.
        let mut held: Option<(usize, u64, usize)> = None;
        for &number in &numbers[from..] {
            let place = self.place(number).map_err(ResidentLoadError::Source)?;
            let Ok(bytes) = usize::try_from(place.bytes) else {
                return Err(ResidentLoadError::Source("resident tensor is too long for this address space".into()));
            };
            if bytes == 0 {
                return Err(ResidentLoadError::Source("resident tensor is empty".into()));
            }
            if !run.numbers.is_empty() && !self.run_extends(&run, place.start, bytes, ceiling) {
                break;
            }
            Self::extend_run(&mut run, number, place.start, bytes);
            if Self::reader_holds(&run, ceiling, plan) {
                held = Some((run.numbers.len(), run.span, run.payload));
            }
        }
        if run.numbers.is_empty() {
            return Err(ResidentLoadError::Source("no tensor is left for the resident run".into()));
        }
        if let Some((tensors, span, payload)) = held {
            run.numbers.truncate(tensors);
            run.span = span;
            run.payload = payload;
            run.read_in_one_read = true;
        }
        Ok(run)
    }

    /// Whether the tensor at `start .. start + bytes` joins `run`: it lies after it, the gap holds nothing else the
    /// index names, and the payload of the run stays inside the ceiling.
    fn run_extends(&self, run: &Run, start: u64, bytes: usize, ceiling: usize) -> bool {
        let end = run.start + run.span;
        start >= end
            && run.payload.checked_add(bytes).is_some_and(|payload| payload <= ceiling)
            && self.gap_is_free(end, start)
    }

    fn extend_run(run: &mut Run, number: usize, start: u64, bytes: usize) {
        if run.numbers.is_empty() {
            run.start = start;
        }
        run.span = start + bytes as u64 - run.start;
        run.payload += bytes;
        run.numbers.push(number);
    }

    /// Whether the bulk reader can run over this span inside `ceiling`: the span is worth the threads, and the
    /// tensors of the run fit beside the blocks that reader holds over it (`Plan::transient_bytes`).
    fn reader_holds(run: &Run, ceiling: usize, plan: Plan) -> bool {
        run.span >= bulk_read::MIN_PARALLEL_BYTES
            && run.payload.checked_add(plan.transient_bytes(run.span)).is_some_and(|bytes| bytes <= ceiling)
    }

    /// Whether no tensor the index names lies in `from .. to`, so reading the gap moves no payload the caller
    /// asked for. A gap the index cannot account for is not free. Every indexed tensor is looked at for every
    /// candidate, so the runs cost the square of the index size: noted rather than fixed, because the index is
    /// small beside the read it plans.
    fn gap_is_free(&self, from: u64, to: u64) -> bool {
        let base = self.index.summary.data_start;
        self.index.tensors.iter().all(|tensor| {
            let Some(start) = base.checked_add(tensor.offset) else { return false };
            let Some(end) = start.checked_add(tensor.bytes) else { return false };
            end <= from || start >= to
        })
    }

    /// The tensor-by-tensor read of a run the bulk reader does not run over: its span is too small to be worth the
    /// threads, or its blocks do not fit the ceiling beside its tensors. `load_resident_tensor` once per tensor,
    /// with the same reads and the same admissions, and no read block held at all.
    fn load_run_tensor_by_tensor(&mut self, run: &Run, ceiling: usize) -> RunResult<Vec<ResidentTensor>> {
        let mut left = ceiling;
        let mut tensors = Vec::new();
        for &number in &run.numbers {
            let tensor = self.load_resident_tensor(number, left)?;
            left = left.checked_sub(tensor.charged_bytes()).ok_or(ResidentLoadError::Budget)?;
            tensors.push(tensor);
        }
        Ok(tensors)
    }

    /// Allocates and admits every tensor of the run, then reads the whole span once and places each block as it
    /// arrives; nothing is read into a buffer that outlives the read. `plan` is the plan `planned_run` charged
    /// the read blocks against, so the read that runs is the read that was admitted.
    fn load_run_in_one_read(&mut self, run: &Run, ceiling: usize, plan: Plan) -> RunResult<Vec<ResidentTensor>> {
        self.check_size().map_err(ResidentLoadError::Source)?;
        let mut slots = self.allocate_run(run, ceiling)?;
        let table: Vec<(u64, usize)> = slots.iter().map(|slot| (slot.start, slot.len)).collect();
        let destinations: Vec<Mutex<&mut [u8]>> =
            slots.iter_mut().map(|slot| Mutex::new(slot.storage.as_mut_slice())).collect();
        let placement = Placement { table, destinations };
        let read =
            bulk_read::for_each_chunk(self.holder(run.numbers[0]), run.start, run.span, plan, |offset, bytes| {
                placement.write(offset, bytes)
            });
        read.map_err(|error| ResidentLoadError::Source(Box::new(error)))?;
        let source = self.source_id().map_err(ResidentLoadError::Source)?;
        Ok(slots
            .into_iter()
            .map(|slot| ResidentTensor {
                source,
                tensor_number: slot.number,
                bytes: slot.storage,
                charged_bytes: slot.charged,
            })
            .collect())
    }

    /// The memory of every tensor of the run, allocated and admitted before a byte is read.
    fn allocate_run(&mut self, run: &Run, ceiling: usize) -> RunResult<Vec<Slot>> {
        let mut left = ceiling;
        let mut slots = Vec::new();
        for &number in &run.numbers {
            let length = self.resident_extent(number)?;
            // The same descriptor and source-size admission the tensor-by-tensor load makes first.
            self.stream_tensor(number, 0, 0, |_| Ok(())).map_err(ResidentLoadError::Source)?;
            let (storage, charged) = super::allocate_resident(length, left)?;
            let (start, len) = (self.place(number).map_err(ResidentLoadError::Source)?.start, storage.len());
            left = left.checked_sub(charged).ok_or(ResidentLoadError::Budget)?;
            slots.push(Slot { number, start, len, charged, storage });
        }
        Ok(slots)
    }
}

impl Placement<'_> {
    /// Copies the block read from `offset` into every destination it overlaps. The padding between tensors belongs
    /// to no destination, and a block covering it simply drops those bytes.
    fn write(&self, offset: u64, bytes: &[u8]) -> std::io::Result<()> {
        let end = offset + bytes.len() as u64;
        for (index, (start, len)) in self.table.iter().enumerate() {
            let (slot_start, slot_end) = (*start, start + *len as u64);
            if slot_start >= end {
                break;
            }
            if slot_end <= offset {
                continue;
            }
            let (first, last) = (offset.max(slot_start), end.min(slot_end));
            let Some(source) = bytes.get((first - offset) as usize..(last - offset) as usize) else {
                return Err(std::io::Error::other("read block does not cover its tensor"));
            };
            self.fill(index, (first - slot_start) as usize, (last - slot_start) as usize, source)?;
        }
        Ok(())
    }

    fn fill(&self, index: usize, from: usize, to: usize, bytes: &[u8]) -> std::io::Result<()> {
        let mut destination =
            self.destinations[index].lock().map_err(|_| std::io::Error::other("resident destination lock poisoned"))?;
        let Some(piece) = destination.get_mut(from..to) else {
            return Err(std::io::Error::other("read block does not fit its destination"));
        };
        piece.copy_from_slice(bytes);
        Ok(())
    }
}
