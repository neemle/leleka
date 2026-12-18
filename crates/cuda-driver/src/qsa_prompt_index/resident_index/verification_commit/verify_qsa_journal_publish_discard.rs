//! End of a verifier window for the QSA journal: complete_commit publishes the K/V and index halves together,
//! discard_window undoes a refused window from the begin snapshots (index images, PLE history), and ownership return.

use super::original_verify_qsa_journal::check_armed_window;
use super::{
    Cell, Coverage, DeviceBuffer, Error, OriginalQsaOwners, OriginalQsaResidentIndex, OriginalVerifyBank,
    OriginalVerifyQsaJournal, Rc, Result,
};

impl<'ctx> OriginalVerifyQsaJournal<'ctx> {
    // Called only by the closed graph bridge after its actual commit receipt.
    pub(crate) fn complete_commit(&self, bank: &OriginalVerifyBank<'ctx>) -> Result<()> {
        self.validate_context(self.context)?;
        let mut live = self.live.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let staged = bank.staged_window()?;
        let keep = bank.staged_keep()?;
        check_armed_window(&live, staged, keep)?;
        let position = staged.1;
        let end = position.checked_add(keep).ok_or(Error::InvalidSize)?;
        self.check_all_in_flight()?;
        self.publish_window_kv(position, keep)?;
        self.publish_window_indices(position, end);
        live.armed = false;
        Ok(())
    }
    /// Every index is still in flight and unpublished.
    fn check_all_in_flight(&self) -> Result<()> {
        for layer in 0..self.layers() {
            let i = self.index(layer)?;
            if !i.in_flight || !i.unpublished {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    /// Advance every index to `end` and publish it.
    fn publish_window_indices(&self, position: usize, end: usize) {
        for layer in 0..self.layers() {
            let Ok(mut i) = self.index_mut(layer) else { continue };
            i.coverage.end.set(i.coverage.end.get().min(position));
            i.coverage = Rc::new(Coverage { end: Cell::new(end) });
            i.end = end;
            i.in_flight = false;
            i.unpublished = false;
        }
    }
    /// The window graph appended the actual K/V (resident pool and host copy) before the index images are made
    /// visible; publish that K/V half on the host here, after the commit drain, and only then the index half. Do not
    /// publish an index-only verifier state: every journal must stand at `position` and every one is advanced together.
    fn publish_window_kv(&self, position: usize, keep: usize) -> Result<()> {
        for layer in 0..self.layers() {
            if self.kv(layer)?.next_position() != position {
                return Err(Error::InvalidQwenShape);
            }
        }
        for layer in 0..self.layers() {
            self.kv_mut(layer)?.publish_window_rows(position, keep)?;
        }
        Ok(())
    }
    /// Switch on the per-window snapshots `discard_window` needs (the NaN guard, `LELEKA_ORIGINAL_SERVE_NAN_GUARD=on`).
    /// They cost one small device-to-host read per layer and one of the 360 KB PLE history at the start of every
    /// window, so they are off unless asked for.
    pub fn set_window_snapshots(&self, on: bool) {
        self.snapshots.set(on);
    }
    /// Whether this journal was ever armed for the per-window snapshots. A journal that was not cannot put a window
    /// back, and nothing in the serve path asks it to: only the NaN guard's retry does, and it arms them (STRA-507).
    pub(crate) fn window_snapshots_armed(&self) -> bool {
        self.snapshots.get()
    }
    /// The PLE history image as it stands when a window begins (called right after `begin_window`, device idle);
    /// nothing unless the snapshots are on.
    pub(crate) fn snapshot_ple(&self, ple: &DeviceBuffer<'ctx>) -> Result<()> {
        if !self.snapshots.get() {
            return Ok(());
        }
        let mut bytes = self.ple_snapshot.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        bytes.clear();
        bytes.try_reserve_exact(ple.len()).map_err(|_| Error::HostAllocation)?;
        bytes.resize(ple.len(), 0);
        ple.copy_to_range(0, &mut bytes)
    }
    /// Undo the armed window that completed on the GPU and that nothing was committed for (the serve loop's NaN guard
    /// refused it and wants the same rows run again). What a window disturbs in the index images and the
    /// accepted-prefix graph would not put back is the tail, `dead`, the pooled row of the block in progress and the
    /// block position (a checkpoint's four pieces; the rows read the spare and the tail from them, so the same rows
    /// staged again at the same position read different values if the window left its own), and the PLE history, which
    /// every window row advances and only the commit graph sets from the kept row's snapshot (the first live attempt
    /// that restored the index state alone got a rerun that differed from the refused window, deterministically, a
    /// different one each time): they are written back from the snapshots taken when the window began. Each index then
    /// stands at `position` again, published, and the journal can arm the next window. The K/V cells and pooled rows
    /// above the block in progress that the window wrote lie beyond every coverage, as after a rejected suffix, and the
    /// rerun writes them again before it reads them. The device is idle (the window drained). An error leaves the
    /// journal armed.
    pub(crate) fn discard_window(
        &self,
        bank: &OriginalVerifyBank<'ctx>,
        ple: Option<&DeviceBuffer<'ctx>>,
    ) -> Result<()> {
        self.validate_context(self.context)?;
        bank.validate_context(self.context)?;
        let staged = bank.staged_window()?;
        let snapshot = self.window_snapshot()?;
        self.check_discardable(staged)?;
        // the PLE history: the window advanced it row by row, and only the commit graph sets it (from the kept
        // row's snapshot)
        let ple_snapshot = self.ple_snapshot.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        Self::check_ple_snapshot(&ple_snapshot, ple)?;
        self.restore_window_state(&snapshot, ple.map(|ple| (ple, &ple_snapshot[..])))?;
        self.release_window()
    }
    /// The index snapshots taken when the window began.
    fn window_snapshot(&self) -> Result<std::cell::Ref<'_, Vec<u8>>> {
        let snapshot = self.snapshot.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        if !self.snapshots.get() || snapshot.len() != self.layers() * OriginalQsaResidentIndex::WINDOW_STATE_BYTES {
            return Err(Error::InvalidQwenShape);
        }
        Ok(snapshot)
    }
    /// Write the snapshots back: each index image, then the PLE history.
    fn restore_window_state(&self, snapshot: &[u8], ple: Option<(&DeviceBuffer<'ctx>, &[u8])>) -> Result<()> {
        let n = OriginalQsaResidentIndex::WINDOW_STATE_BYTES;
        for layer in 0..self.layers() {
            self.index_mut(layer)?.write_window_state(&snapshot[layer * n..(layer + 1) * n])?;
        }
        if let Some((ple, bytes)) = ple {
            ple.copy_from_range_shared(0, bytes)?;
        }
        Ok(())
    }
    /// The PLE history snapshot has the size of the image it restores.
    fn check_ple_snapshot(snapshot: &[u8], ple: Option<&DeviceBuffer<'ctx>>) -> Result<()> {
        match ple {
            Some(ple) if snapshot.len() != ple.len() => Err(Error::InvalidQwenShape),
            _ => Ok(()),
        }
    }
    /// The staged window is the armed one, and every index is still in flight and unpublished at its position.
    fn check_discardable(&self, (generation, position, rows): (u64, usize, usize)) -> Result<()> {
        let live = self.live.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        if !live.armed || live.generation != generation || live.position != position || live.rows != rows {
            return Err(Error::InvalidQwenShape);
        }
        self.check_in_flight_at(position)
    }
    fn check_in_flight_at(&self, position: usize) -> Result<()> {
        for layer in 0..self.layers() {
            let (i, m) = (self.index(layer)?, self.kv(layer)?);
            if !i.in_flight || !i.unpublished || i.end != position || m.next_position() != position {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    /// Publish every index at its restored position and disarm the journal.
    fn release_window(&self) -> Result<()> {
        let mut live = self.live.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        for layer in 0..self.layers() {
            let mut i = self.index_mut(layer)?;
            i.in_flight = false;
            i.unpublished = false;
        }
        live.armed = false;
        Ok(())
    }
    pub(crate) fn abandon_after_drain(&self) {
        self.failed.set(true);
        for layer in 0..self.layers() {
            if let Ok(mut i) = self.index_mut(layer) {
                i.in_flight = false;
                i.unpublished = true;
            }
        }
    }
    /// The real group can be returned only after all captured graphs release it;
    /// an abandoned image remains unpublished until genuine checkpoint restore.
    pub fn into_owners(owner: Rc<Self>) -> Result<OriginalQsaOwners<'ctx>> {
        match Rc::try_unwrap(owner) {
            Ok(s) => {
                if s.live.borrow().armed && !s.failed.get() {
                    return Err(Error::InvalidQwenShape);
                }
                let taken = (s.take_all(&s.indices)?, s.take_all(&s.mapped)?);
                Ok(taken)
            }
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
}
