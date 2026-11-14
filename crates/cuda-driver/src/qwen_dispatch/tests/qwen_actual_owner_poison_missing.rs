//! Tests of tests by topic (moved out of the test file by STRA-338):
//! qwen_actual_owner_poison_missing_budget_refusal_and_retained_charge,
//! mtp_new_exact_dense_and_input_ranges_fail_closed, mtp_new_public_dense_preflight_preserves_owners_on_refusal,
//! mtp_new_pair_second_lookup_and_restore_failures_publish_nothing.

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
use super::full_s2_bank_extent::{platform_context, synthetic_buffer};
use super::{Backend, Cache, Error, Mock, Operation, ffi, prepare_pair, qwen_ffi, ranges_layout, ready};
use crate::MtpDenseKv;

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn qwen_actual_owner_poison_missing_budget_refusal_and_retained_charge() {
    use crate::Driver;
    let driver = Driver { api: Rc::new(ffi::Api), version: 0 };
    let context = platform_context(&driver, 100_000_000, 99);
    let other = platform_context(&driver, 100_000_000, 99);
    for op in OPERATIONS {
        let layout = op.layout();
        let asset = qwen_ffi::mock_asset(op);
        let mut storage: Vec<_> = (0..layout.count)
            .map(|i| synthetic_buffer(&context, 0x10000000 * (i as u64 + 1), layout.bytes[i]))
            .collect();
        let probe = AdmissionProbe { context: &context, op, layout, asset: &asset };
        let foreign = synthetic_buffer(&other, 0x6000000, layout.bytes[0]);
        probe.assert_gates_refuse(&storage, &foreign);
        probe.assert_epsilon_gate(&storage);
        assert_eq!(ready(&context.qwen_kernels), 0);
        assert_eq!(context.allocated.get(), 99);
        storage[0].handle = None;
        assert!(matches!(probe.call(&storage.iter().collect::<Vec<_>>(), true, 1e-6), Err(Error::ContextPoisoned)));
        context.poisoned.set(true);
        other.poisoned.set(true);
        let last = storage.pop().unwrap();
        assert_eq!(last.release(), Err(Error::ContextPoisoned));
        assert_eq!(context.allocated.get(), 99);
        drop(storage);
        drop(foreign);
        context.poisoned.set(false);
        other.poisoned.set(false);
    }
}

/// One operation of the fixed Qwen set admitted against a context: the context, its layout and its qualified asset.
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
struct AdmissionProbe<'a> {
    context: &'a Context<'a>,
    op: Operation,
    layout: qwen_ffi::Layout,
    asset: &'a Asset,
}

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl AdmissionProbe<'_> {
    fn call(&self, buffers: &[&DeviceBuffer<'_>], qualified: bool, epsilon: f32) -> Result<()> {
        admission(
            self.context,
            buffers,
            Admission {
                operation: self.op,
                layout: Ok(self.layout),
                asset: if qualified { Some(self.asset) } else { None },
                epsilon,
                in_place: false,
            },
        )
        .map(|_| ())
    }

    /// Qualified, unqualified, poisoned, foreign-owner and over-budget calls over the storage buffers.
    fn assert_gates_refuse(&self, storage: &[DeviceBuffer<'_>], foreign: &DeviceBuffer<'_>) {
        let refs: Vec<_> = storage.iter().collect();
        assert!(self.call(&refs, true, 1e-6).is_ok());
        assert!(matches!(self.call(&refs, false, 1e-6), Err(Error::UnsupportedQwenOperation)));
        self.context.poisoned.set(true);
        assert!(matches!(self.call(&refs, true, 1e-6), Err(Error::ContextPoisoned)));
        self.context.poisoned.set(false);
        let mut foreign_refs = refs.clone();
        foreign_refs[0] = foreign;
        assert!(matches!(self.call(&foreign_refs, true, 1e-6), Err(Error::ContextMismatch)));
        self.context.allocated.set(self.context.budget + 1);
        assert!(matches!(self.call(&refs, true, 1e-6), Err(Error::BudgetExceeded)));
        self.context.allocated.set(99);
    }

    /// The norm epsilon must be finite and non-negative; the other operations have no epsilon gate.
    fn assert_epsilon_gate(&self, storage: &[DeviceBuffer<'_>]) {
        if self.op != Operation::Norm {
            return;
        }
        let refs: Vec<_> = storage.iter().collect();
        for eps in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            assert!(matches!(self.call(&refs, true, eps), Err(Error::InvalidQwenShape)));
        }
        for eps in [0.0, -0.0, 1e-6] {
            assert!(self.call(&refs, true, eps).is_ok());
        }
    }
}

#[test]
fn mtp_new_exact_dense_and_input_ranges_fail_closed() {
    for operation in [
        Operation::MtpEmbeddingNorm,
        Operation::MtpHiddenNorm,
        Operation::MtpBroadcast,
        Operation::MtpDenseChunk,
        Operation::MtpDenseMerge,
    ] {
        let layout = if matches!(operation, Operation::MtpDenseChunk | Operation::MtpDenseMerge) {
            qwen_ffi::mtp_dense_layout(operation, 262143).unwrap()
        } else {
            operation.layout()
        };
        let handles = std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
        assert_eq!(ranges_layout(operation, layout, handles, layout.bytes, false), Ok(()));
        for i in 0..layout.count {
            let mut short = layout.bytes;
            short[i] -= 1;
            assert_eq!(ranges_layout(operation, layout, handles, short, false), Err(Error::InvalidQwenShape));
            let mut wrong = handles;
            wrong[i] = ffi::BufferHandle::synthetic(handles[i].qwen_address() + 1);
            assert_eq!(ranges_layout(operation, layout, wrong, layout.bytes, false), Err(Error::InvalidQwenShape));
        }
        let first_output = layout.outputs.trailing_zeros() as usize;
        let mut overlap = handles;
        overlap[first_output] = handles[0];
        assert_eq!(ranges_layout(operation, layout, overlap, layout.bytes, false), Err(Error::OutputAliasesInput));
    }
}

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn mtp_new_public_dense_preflight_preserves_owners_on_refusal() {
    use crate::Driver;
    let driver = Driver { api: Rc::new(ffi::Api), version: 0 };
    let context = platform_context(&driver, 100000, 99);
    let layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, 0).unwrap();
    let mut buffers: Vec<_> = [layout.bytes[0], layout.bytes[1], layout.bytes[2], 24576]
        .iter()
        .enumerate()
        .map(|(i, bytes)| synthetic_buffer(&context, 0x1000000 * (i as u64 + 1), *bytes))
        .collect();
    let (inputs, out) = buffers.split_at_mut(3);
    assert_dense_attend_refusals(&context, inputs, &mut out[0]);
    assert_eq!(context.allocated.get(), 99);
    assert!(!context.poisoned.get());
    assert_eq!(ready(&context.qwen_kernels), 0);
    for buffer in buffers.iter_mut() {
        buffer.handle = None;
    }
}

/// The public dense attend on `inputs` and `out` refuses an oversize context, a short output, an exceeded budget and
/// the unsupported platform, in that order, without touching the owner.
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
fn assert_dense_attend_refusals(context: &Context<'_>, inputs: &[DeviceBuffer<'_>], out: &mut DeviceBuffer<'_>) {
    let attend = |out: &mut DeviceBuffer<'_>, cells: u32| {
        context.mtp_dense_attend_f16(&inputs[0], MtpDenseKv { keys: &inputs[1], values: &inputs[2] }, out, cells)
    };
    assert_eq!(attend(out, crate::MAX_CONTEXT_CELLS as u32), Err(Error::InvalidQwenShape));
    let prior = out.bytes;
    out.bytes -= 4;
    assert_eq!(attend(out, 0), Err(Error::InvalidQwenShape));
    out.bytes = prior;
    context.allocated.set(99999);
    assert_eq!(attend(out, 0), Err(Error::BudgetExceeded));
    context.allocated.set(99);
    assert_eq!(attend(out, 0), Err(Error::UnsupportedPlatform));
}
#[test]
fn mtp_new_pair_second_lookup_and_restore_failures_publish_nothing() {
    let chunk = qwen_ffi::asset(Operation::MtpDenseChunk).unwrap();
    let merge = qwen_ffi::asset(Operation::MtpDenseMerge).unwrap();
    for faults in [&["lookup_merge"][..], &["lookup_merge", "unload"][..], &["restore"][..]] {
        let backend = Mock::fault(faults);
        let cache = Cache::new();
        assert!(prepare_pair(&backend, &cache, [chunk, merge]).is_err());
        assert_eq!(ready(&cache), 0);
        let trace = backend.trace.borrow();
        assert!(!trace.contains(&"launch"));
        assert!(!trace.contains(&"sync"));
        assert_eq!(trace.iter().filter(|&&v| v == "load").count(), 2);
        assert_eq!(trace.iter().filter(|&&v| v == "lookup").count(), 2);
        assert_eq!(trace.iter().filter(|&&v| v == "restore").count(), 1);
        if faults.len() == 1 && faults[0] == "lookup_merge" {
            assert_eq!(trace.iter().filter(|&&v| v == "unload").count(), 2);
            assert!(!backend.poisoned());
        } else {
            assert!(backend.poisoned());
            assert!(backend.retained.get() > 0);
        }
    }
    let backend = Mock::default();
    let cache = Cache::new();
    prepare_pair(&backend, &cache, [chunk, merge]).unwrap();
    assert_eq!(ready(&cache), 2);
    prepare_pair(&backend, &cache, [chunk, merge]).unwrap();
    assert_eq!(backend.trace.borrow().iter().filter(|&&v| v == "load").count(), 2);
}
