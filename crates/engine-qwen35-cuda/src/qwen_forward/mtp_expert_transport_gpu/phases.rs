//! The phases of the retained MTP expert transport proof (one body per phase, STRA-338).

use super::{
    BLOB_BYTES, Cell, Context, DEVICE_PEAK, DeviceBuffer, Error, ExpertWeights, Fixture, IDS, K, N, ROUTE, Rc, Result,
    SelectedRoute, bytes, compose, original, refusal, unchanged,
};

/// One context, the shared failure bit, the refusal counter and the resident charge every phase works against.
pub(super) struct Env<'c> {
    pub(super) ctx: &'c Context<'c>,
    pub(super) failed: Rc<Cell<bool>>,
    pub(super) refusals: Cell<usize>,
    pub(super) charge: usize,
}

type Weights<'a, 'c> = [&'a DeviceBuffer<'c>; 4];

fn pair_mixed(zero: bool) -> Vec<f32> {
    (0..N).map(|i| if zero { if i % 2 == 0 { -0. } else { 0. } } else { ((i % 17) as f32 - 8.) / 2048. }).collect()
}

impl<'c> Env<'c> {
    fn refuse(&self, result: Result<Box<[f32]>>, error: Error, charge: usize) {
        refusal(result, error, self.ctx, charge, &self.refusals);
    }
    fn compose(
        &self,
        bank: &DeviceBuffer<'_>,
        w: Weights<'_, '_>,
        mixed: &[f32],
        (ids, route): ([u32; K], [f32; K]),
    ) -> Result<Box<[f32]>> {
        let route = SelectedRoute { ids, weights: route };
        compose(self.ctx, ExpertWeights { bank, shared: w }, mixed, route, self.failed.clone())
    }
    pub(super) fn pair_cases(&self, bank: &DeviceBuffer<'_>, w: Weights<'_, '_>) {
        let ctx = self.ctx;
        for zero in [false, true] {
            let mixed = pair_mixed(zero);
            let expected = original(ctx, bank, w, &mixed);
            assert_eq!(ctx.allocated_bytes(), self.charge);
            // DEV provides test-only observation of actual serving-produced finite
            // witnesses; no unverified host/device pair enters the serving path.
            self.compare_observed(bank, w, &mixed, &expected);
            assert_eq!(ctx.allocated_bytes(), self.charge);
            assert!(!self.failed.get());
            println!(
                "MTP_EXPERT_RETAINED PAIR zero={zero} observed_words=80001 returned_words=2560 unique_words=54401"
            );
        }
    }
    pub(super) fn input_refusals(&self, bank: &DeviceBuffer<'_>, w: Weights<'_, '_>, mixed: &[f32]) {
        let charge = self.charge;
        self.refuse(self.compose(bank, w, &mixed[..N - 1], (IDS, ROUTE)), Error::InvalidDimension, charge);
        let mut bad_mixed = mixed.to_vec();
        bad_mixed[N - 1] = f32::NAN;
        self.refuse(self.compose(bank, w, &bad_mixed, (IDS, ROUTE)), Error::NonFinite, charge);
        for (slot, id) in [(K - 1, 512), (K - 1, IDS[0])] {
            let mut bad = IDS;
            bad[slot] = id;
            self.refuse(self.compose(bank, w, mixed, (bad, ROUTE)), Error::InvalidExpert, charge);
        }
        for value in [f32::NAN, -0.01, 1.01] {
            let mut bad = ROUTE;
            bad[K - 1] = value;
            self.refuse(self.compose(bank, w, mixed, (IDS, bad)), Error::NonFinite, charge);
        }
    }
    pub(super) fn malformed_refusals(&self, bank: &DeviceBuffer<'_>, w: Weights<'_, '_>, mixed: &[f32]) {
        let malformed = bytes(self.ctx, &[0; 4]);
        let with_bad = self.ctx.allocated_bytes();
        self.refuse(self.compose(&malformed, w, mixed, (IDS, ROUTE)), Error::InvalidDimension, with_bad);
        let mut bad_w = w;
        bad_w[0] = &malformed;
        self.refuse(self.compose(bank, bad_w, mixed, (IDS, ROUTE)), Error::InvalidDimension, with_bad);
        malformed.release().unwrap();
    }
    /// Last routed expert's last Down scale refuses after earlier slots copied;
    /// failure must discard the invocation's partial actual packed destination.
    pub(super) fn corrupt_last_scale(
        &self,
        (bank, bank_bytes): (&mut DeviceBuffer<'_>, &mut [u8]),
        w: Weights<'_, '_>,
        mixed: &[f32],
    ) {
        let last = IDS[K - 1] as usize * BLOB_BYTES + 1_331_200 + (N * 10 - 1) * 2;
        let old = [bank_bytes[last], bank_bytes[last + 1]];
        bank_bytes[last..last + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
        bank.copy_from(bank_bytes).unwrap();
        self.refuse(self.compose(bank, w, mixed, (IDS, ROUTE)), Error::NonFinite, self.charge);
        bank_bytes[last..last + 2].copy_from_slice(&old);
        bank.copy_from(bank_bytes).unwrap();
    }
    /// Replaces shared weight `index` by `corrupt`ed bytes and expects the non-finite refusal.
    pub(super) fn corrupt_shared(
        &self,
        bank: &DeviceBuffer<'_>,
        (w, index): (Weights<'_, '_>, usize),
        (mixed, mut corrupted): (&[f32], Vec<u8>),
        word: (usize, [u8; 2]),
    ) {
        let end = corrupted.len();
        corrupted[end - word.0..end - word.0 + 2].copy_from_slice(&word.1);
        let bad = bytes(self.ctx, &corrupted);
        let mut bad_w = w;
        bad_w[index] = &bad;
        let with_bad = self.ctx.allocated_bytes();
        self.refuse(self.compose(bank, bad_w, mixed, (IDS, ROUTE)), Error::NonFinite, with_bad);
        bad.release().unwrap();
    }
    pub(super) fn foreign_and_low(
        &self,
        device: &leleka_cuda_driver::Device<'_>,
        bank: &DeviceBuffer<'_>,
        w: Weights<'_, '_>,
        mixed: &[f32],
    ) {
        let foreign = device.create_context(144 * 1024 * 1024).unwrap();
        let (weights, route) = (ExpertWeights { bank, shared: w }, SelectedRoute { ids: IDS, weights: ROUTE });
        let result = compose(&foreign, weights, mixed, route, Rc::new(Cell::new(false)));
        refusal(result, Error::IdentityMismatch, &foreign, 0, &self.refusals);
        foreign.close().unwrap();
        let low = device.create_context(DEVICE_PEAK - 1).unwrap();
        let result = compose(&low, weights, mixed, route, Rc::new(Cell::new(false)));
        refusal(result, Error::InputAllocation, &low, 0, &self.refusals);
        low.close().unwrap();
    }
    /// The inputs are byte-identical after every refusal; then the explicit shared failure policy fences the
    /// context and everything is released. Returns the number of refusals.
    pub(super) fn conclude(&self, fixture: Fixture<'c>, mixed: &[f32]) -> usize {
        let Fixture { bank_bytes, bank, shared_bytes, shared_buffers, charge } = fixture;
        let w = shared_buffers.each_ref();
        unchanged(&bank, &bank_bytes);
        for (buffer, expected) in shared_buffers.iter().zip(&shared_bytes) {
            unchanged(buffer, expected);
        }
        self.failed.set(true); // Explicit shared policy, not physical CUDA fault injection.
        self.refuse(self.compose(&bank, w, mixed, (IDS, ROUTE)), Error::CudaExecution, charge);
        for buffer in shared_buffers {
            buffer.release().unwrap();
        }
        bank.release().unwrap();
        assert!(self.failed.get());
        assert_eq!(self.ctx.allocated_bytes(), 0);
        assert_eq!(self.refusals.get(), 21);
        self.refusals.get()
    }
}
