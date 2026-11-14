//! The batched numerical guard of the MTP draft step (`LELEKA_DRAFT_CHECK_MERGE`, off by default): the host half.
//!
//! A draft step launches a finite check (`mtp_original_finite`, floats) or a Q8_1 scale check (`mtp_original_q8_guard`,
//! blocks) after almost every kernel, one launch per buffer. Where several of those launches are ADJACENT in the
//! program (no other kernel or copy between them) the buffers cannot change between the first and the last of them, so
//! the run can be checked by one launch of `mtp_original_check_batch` at the position of the run, each entry setting
//! the status word its own launch set. Nothing is moved across another command: the checked (buffer, moment) pairs and
//! the status words are the ones of the separate launches.
//!
//! This module holds the pure parts: the descriptor the kernel reads (`encode`, the layout of
//! `mtp_original_check_batch.cu`), the grouping of adjacent checks (`merge_adjacent`), and, in the tests, a reference
//! of the kernel and the proof that a merged schedule leaves the same status words as the separate one for a
//! non-finite value placed anywhere.
use crate::{Error, Result};

/// By-value words of the kernel parameter (the shape of the GrMulti parameter).
pub const BATCH_WORDS: usize = 114;
/// Words of one entry: buffer address, count and kind, status address, reserved.
pub const ENTRY_WORDS: usize = 4;
/// Entries one launch holds: word 0 is the count.
pub const MAX_ENTRIES: usize = (BATCH_WORDS - 1) / ENTRY_WORDS;
/// Threads per block of every check launch, single or batched.
pub const THREADS: u32 = 256;

/// What a check reads: f32 words, or the `half2` scale pair at the head of each 36-byte Q8_1 block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckKind {
    Finite,
    Q8Scale,
}

/// One check launch: `count` floats or blocks at `data`, a non-finite one sets bit 0 of the word at `flag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Check {
    pub kind: CheckKind,
    pub data: u64,
    pub count: u32,
    pub flag: u64,
}

impl Check {
    /// The grid of the separate launch of this check (block `THREADS`).
    pub fn single_grid(&self) -> u32 {
        self.count.div_ceil(THREADS)
    }
}

/// The descriptor words and the grid of one batched launch.
pub struct BatchLaunch {
    pub words: Box<[u64; BATCH_WORDS]>,
    pub grid: [u32; 3],
}

/// The launch that checks `checks` (1 to `MAX_ENTRIES`): grid.y is the entry, grid.x covers the longest one.
pub fn encode(checks: &[Check]) -> Result<BatchLaunch> {
    if checks.is_empty() || checks.len() > MAX_ENTRIES {
        return Err(Error::InvalidSize);
    }
    let mut words = Box::new([0u64; BATCH_WORDS]);
    words[0] = checks.len() as u64;
    for (e, check) in checks.iter().enumerate() {
        if check.count == 0 || check.count > i32::MAX as u32 || check.flag % 4 != 0 || check.data == 0 {
            return Err(Error::InvalidSize);
        }
        let kind = u64::from(check.kind == CheckKind::Q8Scale);
        words[1 + ENTRY_WORDS * e] = check.data;
        words[2 + ENTRY_WORDS * e] = u64::from(check.count) | kind << 32;
        words[3 + ENTRY_WORDS * e] = check.flag;
    }
    let x = checks.iter().map(Check::single_grid).max().unwrap_or(1);
    Ok(BatchLaunch { words, grid: [x, checks.len() as u32, 1] })
}

/// Replaces every maximal run of adjacent checks (as `view` sees them) by batches of at most `MAX_ENTRIES`; a run or
/// a chunk of one check, and every item before `keep`, stay as they are. Order and every other item are untouched.
pub fn merge_adjacent<T>(
    items: Vec<T>,
    keep: usize,
    view: impl Fn(&T) -> Option<Check>,
    mut batch: impl FnMut(&[Check]) -> Result<T>,
) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(items.len()).map_err(|_| Error::HostAllocation)?;
    let mut run: Vec<(T, Check)> = Vec::new();
    for (i, item) in items.into_iter().enumerate() {
        match view(&item).filter(|_| i >= keep) {
            Some(check) => run.push((item, check)),
            None => {
                flush_run(&mut run, &mut out, &mut batch)?;
                out.push(item);
            }
        }
    }
    flush_run(&mut run, &mut out, &mut batch)?;
    Ok(out)
}

fn flush_run<T>(
    run: &mut Vec<(T, Check)>,
    out: &mut Vec<T>,
    batch: &mut impl FnMut(&[Check]) -> Result<T>,
) -> Result<()> {
    let mut rest = std::mem::take(run);
    while !rest.is_empty() {
        let tail = rest.split_off(rest.len().min(MAX_ENTRIES));
        if rest.len() == 1 {
            out.extend(rest.drain(..).map(|(item, _)| item));
        } else {
            let checks: Vec<Check> = rest.iter().map(|(_, check)| *check).collect();
            out.push(batch(&checks)?);
        }
        rest = tail;
    }
    Ok(())
}

#[cfg(test)]
mod test_device_model;
#[cfg(test)]
mod tests;
