//! The stages of the output workspace proof; the parent owns the tally, the proof driver and the test.
use super::{
    BindingIdentity, Cell, Context, DeviceBuffer, Error, GrScratch, Rc, ReadCandidate, RefCell, Result, Tally, block,
    check_handoff, coefficients, compare_outputs, download_f32, driver_error, fresh_inject, fresh_read,
    inject_cached_cuda, poison_all, read_cached_cuda, retained_handoff, streams, upload_bf16, upload_f32,
};

type Weights<'m, 'c> = &'m [DeviceBuffer<'c>; 4];

// What the cached read and injection of one pattern must reproduce: the six outputs, the block and its injection.
struct Fresh {
    expected: Vec<Vec<u8>>,
    block: Vec<f32>,
    injected: Box<[f32]>,
}

// The contexts and tags every stage of the proof uses.
pub(super) struct Stage<'c> {
    pub(super) context: &'c Context<'c>,
    pub(super) foreign: &'c Context<'c>,
    pub(super) binding: &'c BindingIdentity,
    pub(super) failed: &'c Rc<Cell<bool>>,
}

// The expectations every handoff round is compared with: the weights and the allocation before the proof.
#[derive(Clone, Copy)]
struct HandoffBaseline<'m, 'c> {
    weights: Weights<'m, 'c>,
    allocated_bytes_before: usize,
}

impl<'c> Stage<'c> {
    fn weights<'m>(matrices: &'m [DeviceBuffer<'c>]) -> Result<Weights<'m, 'c>> {
        matrices.try_into().map_err(|_| Error::InvalidDimension)
    }
    fn read_cached(&self, lease: &GrScratch<'c>, weights: Weights<'_, 'c>) -> Result<ReadCandidate> {
        read_cached_cuda(
            self.context,
            1e-6,
            true,
            lease,
            [Some(&weights[0]), Some(&weights[1]), Some(&weights[2]), Some(&weights[3])],
        )
    }

    // The fixed matrices: gamma, then the three BF16 weights.
    pub(super) fn upload_matrices(&self, matrices: &mut Vec<DeviceBuffer<'c>>) -> Result<()> {
        matrices.push(upload_f32(self.context, &vec![1.0; 10240])?);
        for (count, seed) in [(3276800, 0), (3276800, 1), (40960, 2)] {
            let values: Vec<u16> = (0..count).map(|i| if (i + seed) % 3 == 0 { 0x3b00 } else { 0xbb00 }).collect();
            matrices.push(upload_bf16(self.context, &values)?);
        }
        Ok(())
    }

    // One pattern: poison every retained byte, run the cached read and injection, compare them with fresh ones.
    pub(super) fn pattern_round(
        &self,
        cell: &RefCell<GrScratch<'c>>,
        matrices: &[DeviceBuffer<'c>],
        (pattern, charged): (usize, usize),
        tally: &mut Tally,
    ) -> Result<()> {
        let mut lease = cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        lease.write(self.binding, self.context, &streams(pattern))?;
        let weights = Self::weights(matrices)?;
        let fresh = self.fresh_expected(&lease, weights, pattern)?;
        // Poison every retained byte BEFORE candidate, proving all
        // six fixed outputs overwrite rather than reuse old results.
        poison_all(&lease)?;
        let actual = self.read_cached(&lease, weights)?;
        self.compare_cached(&lease, (&fresh.expected, actual), (&fresh.block, &fresh.injected), tally)?;
        if cell.try_borrow_mut().is_ok() || self.context.allocated_bytes() != charged {
            tally.differences += 1;
        }
        tally.guards += 1;
        // No finish/publication: dropping the genuine lease is abort.
        drop(lease);
        Ok(())
    }

    // The fresh (uncached) read and injection of a pattern, which the cached ones must reproduce.
    fn fresh_expected(&self, lease: &GrScratch<'c>, weights: Weights<'_, 'c>, pattern: usize) -> Result<Fresh> {
        let expected = fresh_read(self.context, lease.buffer(self.context)?, weights)?;
        let block = block(pattern);
        let injected = fresh_inject(self.context, lease.buffer(self.context)?, &block, &coefficients(&expected)?)?;
        Ok(Fresh { expected, block, injected })
    }

    // The six fixed outputs, the mixed values, the injection coefficients and the cached injection, bit for bit.
    fn compare_cached(
        &self,
        lease: &GrScratch<'c>,
        (expected, actual): (&[Vec<u8>], ReadCandidate),
        (block, expected_injected): (&[f32], &[f32]),
        tally: &mut Tally,
    ) -> Result<()> {
        let outputs = lease.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow();
        compare_outputs(&outputs, expected, tally)?;
        let mixed: Vec<u8> = actual.mixed.iter().flat_map(|v| v.to_le_bytes()).collect();
        if mixed != expected[5] {
            tally.differences += 1;
        }
        let injected: Vec<u8> =
            actual.inject.ok_or(Error::InvalidDimension)?.into_iter().flat_map(f32::to_le_bytes).collect();
        tally.differences += injected
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected[6].as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        tally.words += 4;
        let injected = inject_cached_cuda(self.context, lease, block, &actual.inject.ok_or(Error::InvalidDimension)?)?;
        tally.differences +=
            injected.iter().zip(expected_injected.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        tally.words += injected.len();
        Ok(())
    }

    // A rival tag or a foreign context is refused, and a held output lease refuses the cached read.
    fn identity_refusals(
        &self,
        lease: &mut GrScratch<'c>,
        matrices: &[DeviceBuffer<'c>],
        tally: &mut Tally,
    ) -> Result<()> {
        for (owner, ctx) in [(&BindingIdentity::test_identity(), self.context), (self.binding, self.foreign)] {
            if lease.write(owner, ctx, &streams(1)) != Err(Error::IdentityMismatch) {
                tally.differences += 1;
            }
            tally.guards += 1;
        }
        let weights = Self::weights(matrices)?;
        let held = lease.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow_mut();
        if self.read_cached(lease, weights).err() != Some(Error::IdentityMismatch) {
            tally.differences += 1;
        }
        tally.guards += 1;
        drop(held);
        Ok(())
    }

    // A late NaN in the gamma weights is refused and leaves the shared failure flag clear.
    fn nonfinite_gamma(
        &self,
        lease: &GrScratch<'c>,
        matrices: &mut [DeviceBuffer<'c>],
        tally: &mut Tally,
    ) -> Result<()> {
        let mut gamma = vec![1.0f32; 10240];
        gamma[10239] = f32::NAN;
        matrices[0].copy_from(&gamma.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).map_err(driver_error)?;
        let weights = Self::weights(matrices)?;
        if self.read_cached(lease, weights).err() != Some(Error::NonFinite) || self.failed.get() {
            tally.differences += 1;
        }
        tally.guards += 1;
        Ok(())
    }

    // After restoring gamma the same lease overwrites everything and recovers exactly.
    fn recovery(
        &self,
        lease: &mut GrScratch<'c>,
        matrices: &mut [DeviceBuffer<'c>],
        (before, tally): (usize, &mut Tally),
    ) -> Result<(Vec<Vec<u8>>, Vec<f32>)> {
        matrices[0].copy_from(&1.0f32.to_le_bytes().repeat(10240)).map_err(driver_error)?;
        let weights = Self::weights(matrices)?;
        lease.write(self.binding, self.context, &streams(3))?;
        let fresh = self.fresh_expected(lease, weights, 3)?;
        let recovered = self.read_cached(lease, weights)?;
        self.compare_recovered(lease, (&fresh.expected, recovered), (&fresh.block, &fresh.injected), tally)?;
        if self.context.allocated_bytes() != before {
            tally.differences += 1;
        }
        tally.guards += 1;
        Ok((fresh.expected, fresh.block))
    }

    fn compare_recovered(
        &self,
        lease: &GrScratch<'c>,
        (expected, recovered): (&[Vec<u8>], ReadCandidate),
        (block, expected_injected): (&[f32], &[f32]),
        tally: &mut Tally,
    ) -> Result<()> {
        let outputs = lease.outputs.as_ref().ok_or(Error::CudaExecution)?.borrow();
        compare_outputs(&outputs, expected, tally)?;
        let injection: Vec<u8> =
            recovered.inject.ok_or(Error::InvalidDimension)?.into_iter().flat_map(f32::to_le_bytes).collect();
        tally.differences += injection
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected[6].as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        tally.words += 4;
        drop(outputs);
        let actual_injected =
            inject_cached_cuda(self.context, lease, block, &recovered.inject.ok_or(Error::InvalidDimension)?)?;
        tally.differences +=
            actual_injected.iter().zip(expected_injected.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        tally.words += actual_injected.len();
        Ok(())
    }

    // Held read-inject and injection leases refuse their users; a short or non-finite block is refused untouched.
    fn lease_refusals(
        &self,
        lease: &mut GrScratch<'c>,
        weights: Weights<'_, 'c>,
        (expected, block): (&[Vec<u8>], &[f32]),
        tally: &mut Tally,
    ) -> Result<()> {
        let held = lease.read_inject.as_ref().ok_or(Error::CudaExecution)?.borrow_mut();
        if self.read_cached(lease, weights).err() != Some(Error::IdentityMismatch) {
            tally.differences += 1;
        }
        tally.guards += 1;
        drop(held);
        let held = lease.injection.as_ref().ok_or(Error::CudaExecution)?.borrow_mut();
        if inject_cached_cuda(self.context, lease, block, &coefficients(expected)?).err()
            != Some(Error::IdentityMismatch)
        {
            tally.differences += 1;
        }
        tally.guards += 1;
        drop(held);
        self.block_refusals(lease, (expected, block), tally)
    }

    // A short and a non-finite block are refused and leave the retained candidate untouched.
    fn block_refusals(
        &self,
        lease: &mut GrScratch<'c>,
        (expected, block): (&[Vec<u8>], &[f32]),
        tally: &mut Tally,
    ) -> Result<()> {
        let before_refusal = download_f32(&lease.injection.as_ref().ok_or(Error::CudaExecution)?.borrow()[2], 10240)?;
        if inject_cached_cuda(self.context, lease, &block[..2559], &coefficients(expected)?).err()
            != Some(Error::InvalidDimension)
        {
            tally.differences += 1;
        }
        tally.guards += 1;
        let mut invalid = block.to_vec();
        invalid[2559] = f32::NAN;
        if inject_cached_cuda(self.context, lease, &invalid, &coefficients(expected)?).err() != Some(Error::NonFinite)
            || self.failed.get()
        {
            tally.differences += 1;
        }
        tally.guards += 1;
        let after_refusal = download_f32(&lease.injection.as_ref().ok_or(Error::CudaExecution)?.borrow()[2], 10240)?;
        tally.differences +=
            before_refusal.iter().zip(after_refusal.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        Ok(())
    }

    // The retained-handoff replacement refuses a foreign context, a short block, a non-finite block and a
    // non-finite output, each leaving the actor input untouched.
    fn replace_refusals(&self, lease: &mut GrScratch<'c>, tally: &mut Tally) -> Result<()> {
        let sentinel = download_f32(lease.buffer(self.context)?, 10240)?;
        let input = streams(1);
        let block = self::block(1);
        let coefficients = [0.5, -0.25, 0.0, 1.0];
        for (ctx, current, expected) in [
            (self.foreign, &block[..], Error::IdentityMismatch),
            (self.context, &block[..2559], Error::InvalidDimension),
        ] {
            if retained_handoff::inject_replace_residual(lease, ctx, &input, current, &coefficients).err()
                != Some(expected)
            {
                tally.differences += 1;
            }
            tally.guards += 1;
        }
        let mut invalid = block.clone();
        invalid[2559] = f32::NAN;
        if retained_handoff::inject_replace_residual(lease, self.context, &input, &invalid, &coefficients).err()
            != Some(Error::NonFinite)
        {
            tally.differences += 1;
        }
        tally.guards += 1;
        let after = download_f32(lease.buffer(self.context)?, 10240)?;
        tally.differences += sentinel.iter().zip(&after).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        tally.words += 10240;
        self.overflow_refusal(lease, tally)
    }

    // Valid finite inputs producing a genuinely nonfinite output must
    // refuse BEFORE the residual swap; the current input remains.
    fn overflow_refusal(&self, lease: &mut GrScratch<'c>, tally: &mut Tally) -> Result<()> {
        let input = streams(1);
        let overflow = vec![f32::MAX; 2560];
        if retained_handoff::inject_replace_residual(lease, self.context, &input, &overflow, &[20.0; 4]).err()
            != Some(Error::NonFinite)
            || self.failed.get()
        {
            tally.differences += 1;
        }
        let after = download_f32(lease.buffer(self.context)?, 10240)?;
        tally.differences += input.iter().zip(&after).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        tally.words += 10240;
        tally.guards += 1;
        Ok(())
    }

    fn handoff_check(
        &self,
        lease: &mut GrScratch<'c>,
        weights: Weights<'_, 'c>,
        pattern: usize,
        tally: &mut Tally,
    ) -> Result<()> {
        let (checked, different) = check_handoff(lease, self.context, self.binding, weights, pattern)?;
        tally.words += checked;
        tally.differences += different;
        Ok(())
    }

    // The nominal stages after the patterns: refusals, recovery, the handoff rounds and the replacement refusals.
    pub(super) fn after_patterns(
        &self,
        cell: &RefCell<GrScratch<'c>>,
        matrices: &mut [DeviceBuffer<'c>],
        tally: &mut Tally,
    ) -> Result<()> {
        let mut lease = cell.borrow_mut();
        let before = self.context.allocated_bytes();
        let (expected, block) = self.refusal_phase(&mut lease, matrices, before, tally)?;
        let weights = Self::weights(matrices)?;
        self.lease_refusals(&mut lease, weights, (&expected, &block), tally)?;
        self.handoff_rounds(cell, &mut lease, HandoffBaseline { weights, allocated_bytes_before: before }, tally)?;
        self.replace_refusals(&mut lease, tally)?;
        // Abort exposes no readiness capability. Next actual call fully
        // overwrites the failed candidate and all FFN read outputs.
        drop(lease);
        let mut lease = cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        self.handoff_check(&mut lease, weights, 3, tally)?;
        if self.context.allocated_bytes() != before || self.failed.get() {
            tally.differences += 1;
        }
        tally.guards += 1;
        drop(lease);
        Ok(())
    }

    fn handoff_rounds(
        &self,
        cell: &RefCell<GrScratch<'c>>,
        lease: &mut GrScratch<'c>,
        baseline: HandoffBaseline<'_, 'c>,
        tally: &mut Tally,
    ) -> Result<()> {
        for pattern in [0, 1, 1, 2] {
            self.handoff_check(lease, baseline.weights, pattern, tally)?;
            if self.context.allocated_bytes() != baseline.allocated_bytes_before || cell.try_borrow_mut().is_ok() {
                tally.differences += 1;
            }
            tally.guards += 1;
        }
        Ok(())
    }

    fn refusal_phase(
        &self,
        lease: &mut GrScratch<'c>,
        matrices: &mut [DeviceBuffer<'c>],
        before: usize,
        tally: &mut Tally,
    ) -> Result<(Vec<Vec<u8>>, Vec<f32>)> {
        self.identity_refusals(lease, matrices, tally)?;
        self.nonfinite_gamma(lease, matrices, tally)?;
        self.recovery(lease, matrices, (before, tally))
    }
}
