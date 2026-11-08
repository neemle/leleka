//! Explicit integer-cache fixed draft MoE storage; original arithmetic/fences stay.
use super::{
    DEVICE_PEAK, Error, FF, K, N, Result, download, moe_driver_error, preflight, validate_route, validate_values,
};
use leleka_cuda_driver::{Context, DenseFormat, DeviceBuffer, ProjectionKind, ProjectionSpec};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    RoutedGu(usize, u32),
    RoutedHidden(usize, u32),
    RoutedDown(usize, u32),
    SharedGate,
    SharedUp,
    SharedHidden,
    SharedDown,
    Scalar,
    Scaled,
    Combined,
    #[cfg(test)]
    Packed,
    #[cfg(test)]
    InputScales,
    #[cfg(test)]
    HiddenScales,
}
#[cfg(test)]
type Observations = Vec<(Role, Box<[f32]>)>;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type ObservedOutput = (Box<[f32]>, Observations);
// An actual allocation and its sole full finite readback are joined by this
// private index, exact role and current invocation owner. No caller constructor.
struct Finite {
    index: usize,
    values: Box<[f32]>,
    role: Role,
    invocation: Rc<()>,
}
struct Transport<'lease, 'ctx> {
    storage: &'lease mut FixedBuffers<'ctx>,
    slots: Vec<Slot>,
    context: &'ctx Context<'ctx>,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
    invocation: Rc<()>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    observations: Option<Observations>,
}
struct Packed {
    index: usize,
    invocation: Rc<()>,
    ids: [u32; K],
    next: usize,
}

use super::super::{mtp::MtpFrame, session::QwenSession};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
const CHARGES: [usize; 17] =
    [10240, 102400, 2720, 320, 5120, 2560, 680, 80, 10240, 2560, 2560, 2560, 10240, 4, 10240, 40, 10240];
pub(in crate::qwen_forward) const ALLOCATED_BYTES: usize = 172804;
#[derive(Clone, Copy)]
#[repr(usize)]
enum Slot {
    Input,
    Packet,
    InputQ,
    InputScales,
    RoutedGu,
    RoutedHidden,
    HiddenQ,
    HiddenScales,
    RoutedDown,
    SharedGate,
    SharedUp,
    SharedHidden,
    SharedDown,
    Scalar,
    Scaled,
    Weights,
    Combined,
}
// Numeric storage only. Production access requires the enclosing binding/cache
// owner plus real current MtpFrame; test code cannot manufacture those proofs.
struct FixedBuffers<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 17],
    failed: bool,
}
pub(in crate::qwen_forward) struct MtpExpertWorkspace<'ctx> {
    binding: BindingIdentity,
    owner: Rc<()>,
    storage: FixedBuffers<'ctx>,
}
/// The draft frame, checked against the model binding and the target session before and after a composition.
pub(in crate::qwen_forward) struct FrameAnchor<'a, 'session> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) frame: &'a MtpFrame,
    pub(in crate::qwen_forward) session: &'a QwenSession<'session>,
}
/// The cache owner token and the device context that must be the ones this workspace was created for.
pub(in crate::qwen_forward) struct WorkspaceClaim<'a, 'ctx> {
    pub(in crate::qwen_forward) owner: &'a Rc<()>,
    pub(in crate::qwen_forward) context: &'a Context<'ctx>,
}
/// What one draft composition reads: the expert bank, the shared-expert matrices, the mixed hidden row and the
/// ids and weights of the ten routed experts.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ExpertInputs<'a, 'bank, 'shared> {
    pub(in crate::qwen_forward) bank: &'a DeviceBuffer<'bank>,
    pub(in crate::qwen_forward) shared: [&'a DeviceBuffer<'shared>; 4],
    pub(in crate::qwen_forward) mixed: &'a [f32],
    pub(in crate::qwen_forward) ids: [u32; K],
    pub(in crate::qwen_forward) weights: [f32; K],
}
/// The slot a routed expert occupies in the ten-expert route and the expert it selects.
#[derive(Clone, Copy)]
struct RouteSlot {
    slot: usize,
    expert: u32,
}
/// The transport indices of the quantized input values and their scales.
#[derive(Clone, Copy)]
struct QuantizedIndices {
    values: usize,
    scales: usize,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod fixed_workspace_gpu {
    use super::super::mtp_expert_transport::{ExpertWeights, FixedReference, SelectedRoute, fixed_reference};
    use super::*;
    use leleka_cuda_driver::Driver;
    const BANK_BYTES: usize = 707_788_800;
    const BLOB_BYTES: usize = 1_382_400;
    const IDS: [u32; K] = [511, 0, 257, 31, 7, 9, 255, 256, 3, 4];
    const ROUTE: [f32; K] = [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625];

    fn exact(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            assert_eq!(a.to_bits(), b.to_bits(), "word{i}");
        }
    }
    fn bytes<'ctx>(ctx: &'ctx Context<'ctx>, values: &[u8]) -> DeviceBuffer<'ctx> {
        let mut out = ctx.allocate(values.len()).unwrap();
        out.copy_from(values).unwrap();
        out
    }
    // Where one quantized matrix lives inside an expert blob: `rows` x `columns` codes at `codes`, `chunks` scales per
    // row at `scales`.
    struct BlobMatrix {
        rows: usize,
        columns: usize,
        codes: usize,
        scales: usize,
        chunks: usize,
    }
    fn bank_fixture() -> Vec<u8> {
        let mut bank = vec![0; BANK_BYTES];
        for expert in IDS {
            let base = expert as usize * BLOB_BYTES;
            fill_blob(&mut bank[base..base + BLOB_BYTES], expert as usize);
        }
        bank
    }
    fn fill_blob(blob: &mut [u8], expert: usize) {
        for (rows, columns, codes, scales, chunks) in
            [(1280, 640, 0, 1_228_800, 40), (2560, 160, 819_200, 1_331_200, 10)]
        {
            fill_blob_matrix(blob, expert, &BlobMatrix { rows, columns, codes, scales, chunks });
        }
    }
    fn fill_blob_matrix(blob: &mut [u8], expert: usize, matrix: &BlobMatrix) {
        let palette = [0xe4, 0x39, 0x4e, 0x93];
        for row in 0..matrix.rows {
            for col in 0..matrix.columns {
                blob[matrix.codes + row * matrix.columns + col] = palette[(expert + row * 3 + col * 5 + col / 8) % 4];
            }
            for chunk in 0..matrix.chunks {
                // Literal half 2^-10, alternating sign with distinct rows.
                let half = 0x1400u16 | if (row + chunk + expert).is_multiple_of(2) { 0 } else { 0x8000 };
                let at = matrix.scales + (row * matrix.chunks + chunk) * 2;
                blob[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
    }
    fn matrix(rows: usize, columns: usize, half: u16, seed: usize) -> Vec<u8> {
        let mut result = Vec::with_capacity(rows * columns / 32 * 34);
        for row in 0..rows {
            for block in 0..columns / 32 {
                result.extend_from_slice(&half.to_le_bytes());
                for lane in 0..32 {
                    result.push((((row + 3 * (block * 32 + lane) + seed) % 11) as i8 - 5) as u8);
                }
            }
        }
        result
    }
    fn scalar_matrix() -> Vec<u8> {
        (0..N)
            .flat_map(|i| {
                let v = ((i % 7) as f32 - 3.) / 1024.;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    fn reference_scales(ctx: &Context<'_>, input: &[f32], hidden: bool) -> Box<[f32]> {
        let mut x = ctx.allocate(input.len() * 4).unwrap();
        let raw: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        x.copy_from(&raw).unwrap();
        let mut q = ctx.allocate(if hidden { 680 } else { 2720 }).unwrap();
        let mut scales = ctx.allocate(if hidden { 80 } else { 320 }).unwrap();
        if hidden {
            ctx.mtp_quantize_scaled_640(&x, &mut q, &mut scales).unwrap();
        } else {
            ctx.mtp_quantize_scaled_2560(&x, &mut q, &mut scales).unwrap();
        }
        let values = download(&scales, if hidden { 20 } else { 80 }).unwrap();
        scales.release().unwrap();
        q.release().unwrap();
        x.release().unwrap();
        values
    }
    fn run_observed(
        storage: &mut FixedBuffers<'_>,
        bank: &DeviceBuffer<'_>,
        w: [&DeviceBuffer<'_>; 4],
        mixed: &[f32],
    ) -> Result<ObservedOutput> {
        let mut t = Transport::new(storage, Rc::new(Cell::new(false)))?;
        t.observations = Some(Vec::new());
        let result = compose_inner(&mut t, ExpertInputs { bank, shared: w, mixed, ids: IDS, weights: ROUTE });
        let observed = t.observations.take().ok_or(Error::IdentityMismatch)?;
        t.finish(result.map(|output| (output, observed)))
    }
    // The device operands of the proof: the bank, the shared gate/up/down matrices and the scalar, uploaded once.
    struct Rig<'ctx> {
        ctx: &'ctx Context<'ctx>,
        bank: DeviceBuffer<'ctx>,
        gate: DeviceBuffer<'ctx>,
        up: DeviceBuffer<'ctx>,
        down: DeviceBuffer<'ctx>,
        scalar: DeviceBuffer<'ctx>,
        base: usize,
    }
    impl<'ctx> Rig<'ctx> {
        fn upload(ctx: &'ctx Context<'ctx>, corpus: &[u8]) -> Self {
            let bank = bytes(ctx, corpus);
            let gate = bytes(ctx, &matrix(FF, N, 0x1400, 1));
            let up = bytes(ctx, &matrix(FF, N, 0x1400, 3));
            let down = bytes(ctx, &matrix(N, FF, 0x1400, 5));
            let scalar = bytes(ctx, &scalar_matrix());
            let base = ctx.allocated_bytes();
            Self { ctx, bank, gate, up, down, scalar, base }
        }
        fn w(&self) -> [&DeviceBuffer<'ctx>; 4] {
            [&self.gate, &self.up, &self.down, &self.scalar]
        }
        fn release(self) {
            self.scalar.release().unwrap();
            self.down.release().unwrap();
            self.up.release().unwrap();
            self.gate.release().unwrap();
            self.bank.release().unwrap();
        }
        // Both paths, original FIRST, on two input patterns; returns the words compared.
        fn repeat_patterns(&self, storage: &mut FixedBuffers<'ctx>) -> usize {
            let mut words = 0usize;
            for pattern in 0..2 {
                let mixed: Vec<f32> = (0..N).map(|i| ((i * 7 + pattern * 13) % 61) as f32 / 128. - 0.25).collect();
                words += self.compare_pattern(storage, &mixed);
                assert_eq!(self.ctx.allocated_bytes(), self.base + ALLOCATED_BYTES);
            }
            words
        }
        fn compare_pattern(&self, storage: &mut FixedBuffers<'ctx>, mixed: &[f32]) -> usize {
            // Original allocation path and its direct unchanged quantizers FIRST.
            let (expected, original) = self.reference(mixed).unwrap();
            let scales = reference_scale_sets(self.ctx, mixed, &original);
            assert_eq!(original.len(), 38);
            assert_eq!(scales.len(), 11);
            // Dirty every retained current slot; packet must be fully overwritten.
            for b in storage.buffers.iter_mut().flatten() {
                b.copy_from(&vec![0xff; b.len()]).unwrap();
            }
            let (actual, observed) = run_observed(storage, &self.bank, self.w(), mixed).unwrap();
            assert_eq!(observed.len(), 49);
            let mut words = compare_observed(&observed, &scales, &original);
            exact(&expected, &actual);
            words += actual.len();
            words
        }
        // Abort after actual Gate/Up readback; no device result can escape.
        fn abort_after_gate_up(&self, storage: &mut FixedBuffers<'ctx>, mixed: &[f32]) {
            let ctx = self.ctx;
            let bank = &self.bank;
            let mut t = Transport::new(storage, Rc::new(Cell::new(false))).unwrap();
            let input = t.upload(mixed, Slot::Input).unwrap();
            let (q, scales) = t.quantize(input, false).unwrap();
            let gu = t
                .produce(Role::RoutedGu(0, IDS[0]), |inputs, out| {
                    let input =
                        leleka_cuda_driver::MtpQuantizedInput { values: at(inputs, q)?, scales: at(inputs, scales)? };
                    ctx.mtp_s2_gate_up_full(
                        leleka_cuda_driver::MtpS2SelectedExpert { bank, expert: IDS[0] },
                        input,
                        out,
                    )
                    .map_err(moe_driver_error)
                })
                .unwrap();
            assert_eq!(t.validate(&gu, Role::RoutedGu(1, IDS[1])).err(), Some(Error::IdentityMismatch));
            t.release(gu.index).unwrap();
            assert_eq!(t.validate(&gu, Role::RoutedGu(0, IDS[0])).err(), Some(Error::IdentityMismatch));
            assert_eq!(t.finish::<()>(Err(Error::IdentityMismatch)), Err(Error::IdentityMismatch));
        }
        // Late actual expert GU nonfinite: both original and fixed must refuse.
        fn refuse_late_nonfinite(
            &mut self,
            storage: &mut FixedBuffers<'ctx>,
            corpus: &mut [u8],
            mixed: &[f32],
        ) -> usize {
            let at = IDS[9] as usize * BLOB_BYTES + 1_228_800 + (1279 * 40 + 39) * 2;
            let saved: [u8; 2] = corpus[at..at + 2].try_into().unwrap();
            corpus[at..at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
            self.bank.copy_from(corpus).unwrap();
            assert_eq!(self.reference(mixed).err(), Some(Error::NonFinite));
            assert_eq!(self.compose_with(storage, mixed, false).err(), Some(Error::NonFinite));
            storage.check().unwrap();
            corpus[at..at + 2].copy_from_slice(&saved);
            self.bank.copy_from(corpus).unwrap();
            let (expected, _) = self.reference(mixed).unwrap();
            let actual = self.compose_with(storage, mixed, false).unwrap();
            exact(&expected, &actual);
            actual.len()
        }
        /// The original-path reference composition over the bank and the fixed route.
        fn reference(&self, mixed: &[f32]) -> Result<FixedReference> {
            let weights = ExpertWeights { bank: &self.bank, shared: self.w() };
            fixed_reference(self.ctx, weights, mixed, SelectedRoute { ids: IDS, weights: ROUTE })
        }
        fn compose_with(&self, storage: &mut FixedBuffers<'ctx>, mixed: &[f32], failed: bool) -> Result<Box<[f32]>> {
            let inputs = ExpertInputs { bank: &self.bank, shared: self.w(), mixed, ids: IDS, weights: ROUTE };
            compose(storage, inputs, Rc::new(Cell::new(failed)))
        }
        fn refuse_bad_input_and_failed_flag(&self, storage: &mut FixedBuffers<'ctx>, mixed: &[f32]) {
            let mut bad = mixed.to_vec();
            bad[N - 1] = f32::NAN;
            assert_eq!(self.compose_with(storage, &bad, false).err(), Some(Error::NonFinite));
            assert_eq!(self.compose_with(storage, mixed, true).err(), Some(Error::CudaExecution));
        }
    }
    fn reference_scale_sets(ctx: &Context<'_>, mixed: &[f32], original: &[(String, Box<[f32]>)]) -> Vec<Box<[f32]>> {
        let mut scales = vec![reference_scales(ctx, mixed, false)];
        for (role, values) in original {
            if role.starts_with("RoutedHidden(") {
                scales.push(reference_scales(ctx, values, true));
            }
        }
        scales
    }
    // Every observed product equals the original's in order; returns the words compared.
    fn compare_observed(observed: &Observations, scales: &[Box<[f32]>], original: &[(String, Box<[f32]>)]) -> usize {
        let mut words = 0;
        let mut scalepos = 0;
        let mut productpos = 0;
        for (role, values) in observed {
            if matches!(role, Role::InputScales | Role::HiddenScales) {
                exact(&scales[scalepos], values);
                scalepos += 1;
            } else {
                let (oldrole, oldvalues) = &original[productpos];
                assert_eq!(*oldrole, format!("{role:?}"));
                exact(oldvalues, values);
                productpos += 1;
            }
            words += values.len();
        }
        assert_eq!(scalepos, 11);
        assert_eq!(productpos, 38);
        words
    }
    #[test]
    #[ignore = "Root sole GPU: one new original-first fixed draft MoE storage proof"]
    fn original_first_fixed_draft_moe_repeat_abort_and_cleanup() {
        assert_eq!(std::env::var("LELEKA_STRA169_RUN_FIXED_DRAFT_MOE").as_deref(), Ok("yes"));
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let ctx = device.create_context(1024 * 1024 * 1024).unwrap();
        let mut corpus = bank_fixture();
        let mut rig = Rig::upload(&ctx, &corpus);
        let mut storage = FixedBuffers::new(&ctx).unwrap();
        assert_eq!(ctx.allocated_bytes(), rig.base + ALLOCATED_BYTES);
        assert_eq!(CHARGES.into_iter().sum::<usize>(), ALLOCATED_BYTES);
        let mut words = rig.repeat_patterns(&mut storage);
        let mixed: Vec<f32> = (0..N).map(|i| (i % 23) as f32 / 256.).collect();
        rig.abort_after_gate_up(&mut storage, &mixed);
        storage.check().unwrap();
        words += rig.refuse_late_nonfinite(&mut storage, &mut corpus, &mixed);
        rig.refuse_bad_input_and_failed_flag(&mut storage, &mixed);
        storage.close_inner().unwrap();
        drop(storage);
        rig.release();
        assert_eq!(ctx.allocated_bytes(), 0);
        ctx.close().unwrap();
        assert_eq!(words, 168242);
        eprintln!("FIXED-DRAFT-MOE words={words} guards=6 allocated=0 production_frame_model_proof=false");
    }
}

#[path = "mtp_expert_workspace/impl_drop_for_transport.rs"]
mod impl_drop_for_transport;
#[path = "mtp_expert_workspace/impl_role.rs"]
mod impl_role;
#[allow(unused_imports)]
use impl_drop_for_transport::at;
#[allow(unused_imports)]
use impl_drop_for_transport::compose;
#[allow(unused_imports)]
use impl_drop_for_transport::compose_inner;
#[allow(unused_imports)]
use impl_drop_for_transport::routed;
#[allow(unused_imports)]
use impl_drop_for_transport::shared;
#[allow(unused_imports)]
use impl_drop_for_transport::shared_project;
#[path = "mtp_expert_workspace/impl_fixedbuffers.rs"]
mod impl_fixedbuffers;
