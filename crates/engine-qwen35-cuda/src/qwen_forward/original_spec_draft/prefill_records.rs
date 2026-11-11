//! The record geometry of the prompt prefill draft: tokens, steps and head positions per row, and its groups.

use super::{Error, MAX_T, Result};

/// Exact Original record geometry: token + step[4] + head positions[24].
/// These are scheduling inputs only; no typed readiness capability is created.
pub(crate) struct PrefillRecords {
    records: Box<[i32]>,
    rows: usize,
    cell0: i64,
}
impl PrefillRecords {
    pub(crate) fn new(next_tokens: &[i32], cell0: i64, vocabulary: u32) -> Result<Self> {
        let n = next_tokens.len();
        Self::check_geometry(n, cell0, vocabulary)?;
        if next_tokens.iter().any(|&v| v < 0 || v as u32 >= vocabulary) {
            return Err(Error::InvalidToken);
        }
        let rec = Self::build_records(next_tokens, cell0)?;
        Ok(Self { records: rec.into_boxed_slice(), rows: n, cell0 })
    }
    fn check_geometry(n: usize, cell0: i64, vocabulary: u32) -> Result<()> {
        if n == 0
            || (n as i64) > (crate::qwen_forward::contract::serving_cells() as i64)
            || cell0 < 0
            || cell0
                .checked_add(n as i64)
                .is_none_or(|end| end > (crate::qwen_forward::contract::serving_cells() as i64))
            || vocabulary == 0
            || vocabulary > 262144
        {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn build_records(next_tokens: &[i32], cell0: i64) -> Result<Vec<i32>> {
        let n = next_tokens.len();
        let count = n.checked_mul(29).ok_or(Error::Overflow)?;
        let mut rec = Vec::new();
        rec.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
        rec.resize(count, 0);
        rec[..n].copy_from_slice(next_tokens);
        for i in 0..n {
            Self::fill_row(&mut rec, n, i, cell0)?;
        }
        Ok(rec)
    }
    fn fill_row(rec: &mut [i32], n: usize, i: usize, cell0: i64) -> Result<()> {
        let cell =
            i32::try_from(cell0.checked_add(i as i64).ok_or(Error::Overflow)?).map_err(|_| Error::InvalidPosition)?;
        let next = cell.checked_add(1).ok_or(Error::Overflow)?;
        rec[n + i * 4..n + (i + 1) * 4].copy_from_slice(&[cell, next, next / 4, next]);
        rec[5 * n + i * 24..5 * n + (i + 1) * 24].fill(cell);
        Ok(())
    }
    pub(crate) fn tokens(&self) -> &[i32] {
        &self.records[..self.rows]
    }
    pub(crate) fn steps(&self) -> &[i32] {
        &self.records[self.rows..5 * self.rows]
    }
    pub(crate) fn positions(&self) -> &[i32] {
        &self.records[5 * self.rows..]
    }
    pub(crate) fn bytes(&self) -> usize {
        self.records.len() * 4
    }
    pub(crate) fn groups(&self, schedule: PrefillSchedule) -> Result<PrefillGroups> {
        let PrefillSchedule { max_t, cell0, window, prompt_len } = schedule;
        if !(1..=MAX_T).contains(&max_t)
            || cell0 != self.cell0
            || !(0..=(crate::qwen_forward::contract::serving_cells() as i64)).contains(&window)
            || !(0..=(crate::qwen_forward::contract::serving_cells() as i64)).contains(&prompt_len)
        {
            return Err(Error::InvalidDimension);
        }
        let first_needed = if window > 0 && prompt_len > 0 { prompt_len - window - 64 } else { 0 };
        Ok(PrefillGroups { next: 0, rows: self.rows, max_t, cell0, first_needed })
    }
}
/// How a prompt's draft prefill is grouped: rows per group, the first cell, the attention window and the prompt length.
#[derive(Clone, Copy)]
pub(crate) struct PrefillSchedule {
    pub(crate) max_t: usize,
    pub(crate) cell0: i64,
    pub(crate) window: i64,
    pub(crate) prompt_len: i64,
}
pub(crate) struct PrefillGroups {
    next: usize,
    rows: usize,
    max_t: usize,
    cell0: i64,
    first_needed: i64,
}
impl Iterator for PrefillGroups {
    type Item = (usize, usize);
    fn next(&mut self) -> Option<Self::Item> {
        while self.next < self.rows {
            let c = self.next;
            let t = self.max_t.min(self.rows - c);
            self.next += t;
            if self.cell0 + c as i64 + t as i64 <= self.first_needed {
                continue;
            }
            return Some((c, t));
        }
        None
    }
}
