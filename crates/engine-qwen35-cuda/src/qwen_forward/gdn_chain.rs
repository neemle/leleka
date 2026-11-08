//! Step-local actual CUDA products; canonical finite host readbacks stay intact.
use super::{
    BindingIdentity, CHANNELS, Context, DeviceBuffer, Error, GdnLayerInput, GdnMatrixKind, GdnMatrixLayout,
    HISTORY_ELEMENTS, MirrorAuthority, ReadoutClaim, Result, TokenLayer, VALUES, allocate, dispatch_projection,
    download, driver_error, validate_values,
};
use leleka_cuda_driver::GdnRowQueue;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
// The fused T1 row of the chain (STRA-169): needs the private slot/epoch/operand machinery.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_chain_fused.rs"]
mod fused;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) use fused::FusedInputs;

// One physical whole QK owner. Only the original GdnQk kernel may write its
// first4096 words; the remaining6144 words stay initialized positive zero.
const QK_BYTES: usize = CHANNELS * 4;
const QK_RESERVE: usize = 128 * 1024 * 1024;
pub(in crate::qwen_forward) struct QkScratch<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    failed: Rc<Cell<bool>>,
    buffer: RefCell<Option<DeviceBuffer<'ctx>>>,
}
struct QkReturn<'ctx> {
    owner: Rc<QkScratch<'ctx>>,
    slot: usize,
    row: TokenLayer,
    epoch: Rc<()>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Role {
    Input,
    Qkv,
    History,
    Conv,
    NextHistory,
    Raw,
    H,
    Qk,
    Alpha,
    BetaRaw,
    Dt,
    A,
    Gate,
    Beta,
    Readout,
    Z,
    Gamma,
    Normalized,
    Out,
}
pub(super) struct Product {
    slot: usize,
    role: Role,
    epoch: Rc<()>,
    values: Box<[f32]>,
}
// A device-resident stage output that has been produced (or reserved to be
// produced) but NOT yet scanned. It carries no host values and NO finiteness
// claim: it is usable only as an operand of the one queued prefix, which scans
// it before any consumer reads it. `Chain::operand_buffer` refuses any stale
// epoch, wrong role or foreign chain, exactly like `Chain::buffer`.
pub(super) struct DeviceOperand {
    slot: usize,
    role: Role,
    epoch: Rc<()>,
}
// A completed device-resident stage output. It carries NO host values: its
// finiteness is the private receipt of a completed full device scan. Only
// `Chain::complete`, called by a producer after a clean complete drain, mints
// it from a pending `DeviceOperand`; `Chain::device_buffer` refuses any stale
// epoch, wrong role or foreign chain.
pub(super) struct DeviceProduct {
    slot: usize,
    role: Role,
    epoch: Rc<()>,
}
// Every operand of one queued row. The host-backed products (history, QKV) are
// the unchanged scalar-chain products; alpha, raw beta and Z stay on device.
pub(super) enum QkvInput<'a, 'ctx> {
    // The scalar chain's host-validated, uploaded QKV product.
    Host(&'a Product),
    // Row `row` of an actual retained batched projection output; the queue
    // scans that fixed range on device before any consumer reads it.
    Columns { buffer: &'a DeviceBuffer<'ctx>, row: usize },
}
pub(super) struct QueueInputs<'a, 'ctx> {
    pub history: &'a Product,
    pub qkv: QkvInput<'a, 'ctx>,
    pub alpha: &'a DeviceOperand,
    pub beta_raw: &'a DeviceOperand,
    pub z: &'a DeviceOperand,
    pub conv_weights: &'a DeviceBuffer<'ctx>,
    pub dt: &'a DeviceBuffer<'ctx>,
    pub a: &'a DeviceBuffer<'ctx>,
    pub gamma: &'a DeviceBuffer<'ctx>,
    pub state: &'a DeviceBuffer<'ctx>,
    pub next_state: &'a DeviceBuffer<'ctx>,
    pub epsilon: f32,
}
// Canonical next history is the only host product of the queued prefix; the
// normalized readout stays on device for the unchanged Out projection.
pub(super) struct QueuedRow {
    pub next_history: Product,
    pub normalized: DeviceProduct,
}
// Only this chain can create the consuming recurrence borrow. Both actual
// device owners and their mandatory finite host witnesses remain immutable
// until the synchronous recurrence/finite/readout consumer has completed.
pub(super) struct RecurrenceBorrow<'chain, 'ctx> {
    chain: &'chain Chain<'ctx>,
    products: [&'chain Product; 4], // QK, H, Gate, Beta: fixed full owners.
    row: Rc<()>,
    scope: Rc<()>,
}
type RecurrenceParts<'chain, 'ctx> = (Rc<()>, [&'chain DeviceBuffer<'ctx>; 4]);
// Exact scalar current-row loan. The immutable canonical prior and current
// transaction authenticate this path; it does not manufacture a chunk row.
pub(super) struct ScalarRecurrenceBorrow<'chain, 'ctx> {
    chain: &'chain Chain<'ctx>,
    products: [&'chain Product; 4],
    prior: super::GdnPrior,
    scope: Rc<()>,
}
pub(super) struct Chain<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    identity: TokenLayer,
    epoch: Rc<()>,
    failed: Rc<Cell<bool>>,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
    qk_workspace: Option<Rc<QkScratch<'ctx>>>,
    qk_return: Option<QkReturn<'ctx>>,
    verification_pool: Option<RefCell<super::verification::PoolRow<'ctx>>>,
    fixed_slots: Vec<(usize, Role)>,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_chain_reuse_gpu.rs"]
mod gpu_tests;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_row_queue_gpu.rs"]
mod row_queue_gpu_tests;

// Numerical transport proof only: real Context/whole buffers, no Binding or
// Session certificate. The authentic factory/row loan is reviewed separately.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod retained_qk_gpu {
    use super::*;
    use leleka_cuda_driver::Driver;

    fn raw_h<'ctx>(context: &'ctx Context<'ctx>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut h = context.allocate(bytes.len()).map_err(driver_error)?;
        if let Err(primary) = h.copy_from(&bytes).map_err(driver_error) {
            let _ = h.release();
            return Err(primary);
        }
        Ok(h)
    }
    fn original<'ctx>(context: &'ctx Context<'ctx>, h: &DeviceBuffer<'_>, bad_tail: bool) -> Result<Box<[f32]>> {
        let mut out = allocate(context, CHANNELS)?;
        let operation = (|| {
            let mut zeros = vec![0u8; QK_BYTES];
            if bad_tail {
                zeros[QK_BYTES - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
            }
            out.copy_from(&zeros).map_err(driver_error)?;
            context.gdn_qk_l2_f32(h, &mut out, 1e-6).map_err(driver_error)?;
            download(&out, CHANNELS)
        })();
        let cleanup = out.release().map_err(driver_error);
        match operation {
            Err(primary) => Err(primary),
            Ok(values) => cleanup.map(|()| values),
        }
    }
    struct Fixture<'c> {
        context: &'c Context<'c>,
        foreign: &'c Context<'c>,
        small: &'c Context<'c>,
    }
    fn bits_differ(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b.iter()).any(|(a, b)| a.to_bits() != b.to_bits())
    }
    fn proof_inputs() -> [Vec<f32>; 3] {
        let ordinary: Vec<f32> = (0..CHANNELS).map(|i| (i % 23) as f32 / 64. - 11. / 64.).collect();
        let mut signed = vec![0.; CHANNELS];
        for (i, value) in signed.iter_mut().enumerate() {
            if i % 2 == 0 {
                *value = -0.;
            }
        }
        let mut changed = ordinary.clone();
        changed[4095] = -0.75;
        [ordinary, signed, changed]
    }
    fn repeat_pair<'c>(
        context: &'c Context<'c>,
        h: &DeviceBuffer<'_>,
        retained: &mut Option<DeviceBuffer<'c>>,
    ) -> Result<usize> {
        // Original per-call allocation/zero/projection/readback FIRST.
        let expected = original(context, h, false)?;
        if retained.is_none() {
            *retained = Some(allocate_qk_slot(context)?);
        }
        let actual = normalize_retained_qk(context, h, retained.as_mut().ok_or(Error::IdentityMismatch)?, 1e-6)?;
        if expected.len() != actual.len() || bits_differ(&expected, &actual) {
            return Err(Error::IdentityMismatch);
        }
        Ok(actual.len())
    }
    fn repeat_input<'c>(
        context: &'c Context<'c>,
        input: &[f32],
        retained: &mut Option<DeviceBuffer<'c>>,
    ) -> Result<usize> {
        let h = raw_h(context, input)?;
        let pair = repeat_pair(context, &h, retained);
        let cleanup = h.release().map_err(driver_error);
        let words = pair?;
        cleanup?;
        Ok(words)
    }
    fn refuse_poisoned_tail(context: &Context<'_>, h: &DeviceBuffer<'_>, slot: &mut DeviceBuffer<'_>) -> Result<()> {
        // A private proof poisons the unused final tail word. The kernel
        // writes only4096 words, so the full finite boundary must refuse.
        slot.copy_from_range(QK_BYTES - 4, &f32::NAN.to_le_bytes()).map_err(driver_error)?;
        if !matches!(normalize_retained_qk(context, h, slot, 1e-6), Err(Error::NonFinite)) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn restore_tail<'c>(context: &'c Context<'c>, h: &DeviceBuffer<'_>, slot: &mut DeviceBuffer<'_>) -> Result<usize> {
        slot.copy_from_range(QK_BYTES - 4, &0f32.to_le_bytes()).map_err(driver_error)?;
        let expected = original(context, h, false)?;
        let actual = normalize_retained_qk(context, h, slot, 1e-6)?;
        if bits_differ(&expected, &actual) {
            return Err(Error::IdentityMismatch);
        }
        Ok(actual.len())
    }
    fn refuse_short<'c>(context: &'c Context<'c>, slot: &mut DeviceBuffer<'_>) -> Result<()> {
        let short = raw_h(context, &[0.; CHANNELS - 1])?;
        let refused = matches!(normalize_retained_qk(context, &short, slot, 1e-6), Err(Error::InvalidDimension));
        let cleanup = short.release().map_err(driver_error);
        if !refused {
            return Err(Error::IdentityMismatch);
        }
        cleanup
    }
    fn refuse_foreign(fixture: &Fixture<'_>, ordinary: &[f32], slot: &mut DeviceBuffer<'_>) -> Result<()> {
        let other = raw_h(fixture.foreign, ordinary)?;
        let refused = normalize_retained_qk(fixture.context, &other, slot, 1e-6).is_err();
        let cleanup = other.release().map_err(driver_error);
        if !refused {
            return Err(Error::IdentityMismatch);
        }
        cleanup
    }
    fn refuse_rivals(fixture: &Fixture<'_>, ordinary: &[f32], slot: &mut DeviceBuffer<'_>) -> Result<()> {
        let before = slot.copy_to_owned(QK_BYTES).map_err(driver_error)?;
        refuse_short(fixture.context, slot)?;
        refuse_foreign(fixture, ordinary, slot)?;
        let after = slot.copy_to_owned(QK_BYTES).map_err(driver_error)?;
        if before != after {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn fault_proof<'c>(
        fixture: &Fixture<'c>,
        ordinary: &[f32],
        h: &DeviceBuffer<'_>,
        retained: &mut Option<DeviceBuffer<'c>>,
    ) -> Result<(usize, usize)> {
        if !matches!(original(fixture.context, h, true), Err(Error::NonFinite)) {
            return Err(Error::IdentityMismatch);
        }
        let slot = retained.as_mut().ok_or(Error::IdentityMismatch)?;
        refuse_poisoned_tail(fixture.context, h, slot)?;
        let mut guards = 1;
        let words = restore_tail(fixture.context, h, slot)?;
        refuse_rivals(fixture, ordinary, slot)?;
        guards += 2;
        if !matches!(allocate_qk_slot(fixture.small), Err(Error::InputAllocation)) {
            return Err(Error::IdentityMismatch);
        }
        guards += 1;
        Ok((words, guards))
    }
    fn run_proof<'c>(fixture: &Fixture<'c>, retained: &mut Option<DeviceBuffer<'c>>) -> Result<(usize, usize)> {
        let [ordinary, signed, changed] = proof_inputs();
        let mut words = 0;
        for input in [&ordinary, &signed, &changed, &ordinary, &changed, &signed] {
            words += repeat_input(fixture.context, input, retained)?;
        }
        let h = raw_h(fixture.context, &ordinary)?;
        let faults = fault_proof(fixture, &ordinary, &h, retained);
        let cleanup = h.release().map_err(driver_error);
        let (fault_words, guards) = faults?;
        cleanup?;
        Ok((words + fault_words, guards))
    }
    #[test]
    #[ignore = "Root runs one changed retained QK transport boundary after current model terminal"]
    fn original_first_retained_whole_qk_repeat_tail_reset_guards_cleanup() {
        assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_QK_SLOT").as_deref(), Ok("yes"));
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(160 * 1024 * 1024).unwrap();
        let foreign = device.create_context(160 * 1024 * 1024).unwrap();
        let small = device.create_context(16 * 1024 * 1024).unwrap();
        let mut retained = None;
        let operation = run_proof(&Fixture { context: &context, foreign: &foreign, small: &small }, &mut retained);
        let release = retained.take().map(|buffer| buffer.release()).transpose();
        drop(retained);
        let allocated = [context.allocated_bytes(), foreign.allocated_bytes(), small.allocated_bytes()];
        let closes = [context.close(), foreign.close(), small.close()];
        // Every owned buffer and Context is closed before final proof assertions.
        assert!(release.is_ok());
        assert_eq!(allocated, [0; 3]);
        assert!(closes.into_iter().all(|result| result.is_ok()));
        assert_eq!(operation.unwrap(), (71680, 4));
        println!("GDN_QK_SLOT exact_words=71680 guards=4 allocated=0");
    }
}

#[path = "gdn_chain/allocate_qk_slot_fn.rs"]
mod allocate_qk_slot_fn;
#[allow(unused_imports)]
use allocate_qk_slot_fn::allocate_qk_slot;
#[allow(unused_imports)]
use allocate_qk_slot_fn::normalize_retained_qk;
#[path = "gdn_chain/impl_chain.rs"]
mod impl_chain;
#[path = "gdn_chain/impl_drop_for_chain.rs"]
mod impl_drop_for_chain;
