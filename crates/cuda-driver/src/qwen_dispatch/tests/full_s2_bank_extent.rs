//! Tests of `tests` by topic: full_s2_bank_extent_and_output_refusals,
//! mtp_new_ninth_output_and_scale_extent_refuse, kar_ple_qualified_receipt_corruption_refuses_before_mutation,
//! kar_ple_whole_spans_require_all_disjoint_allocations ....

use super::{Asset, Cache, Error, Mock, Operation, arguments, execute, ffi, qwen_ffi, ranges_layout, ready};

#[test]
fn full_s2_bank_extent_and_output_refusals() {
    for operation in [Operation::MtpS2GateUpFull, Operation::MtpS2DownFull] {
        let layout = qwen_ffi::mtp_s2_full_layout(operation, 511).unwrap();
        // Distinct synthetic ranges; no707MB host/device allocation.
        let handles = std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x1_0000_0000 * (i as u64 + 1)));
        ranges_layout(operation, layout, handles, layout.bytes, false).unwrap();
        for i in 0..layout.count {
            for difference in [-1i64, 1] {
                let mut bytes = layout.bytes;
                bytes[i] = (bytes[i] as i64 + difference) as usize;
                assert_eq!(ranges_layout(operation, layout, handles, bytes, false), Err(Error::InvalidQwenShape));
            }
            if i != 3 {
                let mut aliased = handles;
                aliased[3] = handles[i];
                assert_eq!(
                    ranges_layout(operation, layout, aliased, layout.bytes, false),
                    Err(Error::OutputAliasesInput)
                );
            }
        }
        // Full-bank slots are admitted only by their independent actual-GPU receipt.
        qwen_ffi::asset(operation).expect("qualified full S2 asset").validate(operation).unwrap();
    }
}

#[test]
fn mtp_new_ninth_output_and_scale_extent_refuse() {
    for operation in [
        Operation::MtpGrMlpDown,
        Operation::MtpGrMlpUp,
        Operation::MtpQuant2560,
        Operation::MtpQuant640,
        Operation::MtpS2GateUp,
        Operation::MtpS2Down,
        Operation::MtpS2Swiglu,
    ] {
        let layout = operation.layout();
        let handles = std::array::from_fn(|i| ffi::BufferHandle::synthetic((i as u64 + 1) * 0x1000000));
        ranges_layout(operation, layout, handles, layout.bytes, false).unwrap();
        for i in 0..layout.count {
            let mut short = layout.bytes;
            short[i] -= 1;
            assert_eq!(ranges_layout(operation, layout, handles, short, false), Err(Error::InvalidQwenShape));
            if layout.outputs & (1 << i) != 0 {
                let mut aliased = handles;
                aliased[i] = handles[0];
                assert_eq!(
                    ranges_layout(operation, layout, aliased, layout.bytes, false),
                    Err(Error::OutputAliasesInput)
                );
            }
        }
    }
}

#[test]
fn kar_ple_qualified_receipt_corruption_refuses_before_mutation() {
    for operation in [Operation::KarPleScatter, Operation::KarPleDecode] {
        let qualified = qwen_ffi::asset(operation).unwrap();
        qualified.validate(operation).unwrap();
        for change in 0..4 {
            let mut invalid = Asset { operation, ptx: qualified.ptx, receipt: qualified.receipt, pin: qualified.pin };
            match change {
                0 => invalid.receipt.source_sha256[0] ^= 1,
                1 => invalid.receipt.oracle_sha256[0] ^= 1,
                2 => invalid.receipt.ptx_sha256[0] ^= 1,
                _ => invalid.ptx = b"changed KAR PTX\0",
            }
            let backend = Mock::default();
            let cache = Cache::new();
            assert_eq!(execute(&backend, &cache, &invalid, arguments(operation)), Err(Error::UnsupportedQwenOperation));
            assert!(backend.trace.borrow().is_empty());
            assert_eq!(ready(&cache), 0);
        }
    }
}

/// Nine synthetic, distinct, 256 MiB-spaced buffer addresses; no real allocation.
fn disjoint_handles() -> [ffi::BufferHandle; 9] {
    std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)))
}

#[test]
fn kar_ple_whole_spans_require_all_disjoint_allocations() {
    for (operation, value) in [(Operation::KarPleScatter, 16), (Operation::KarPleDecode, 65_535)] {
        let layout = qwen_ffi::kar_ple_layout(operation, value).unwrap();
        let handles = disjoint_handles();
        assert_eq!(ranges_layout(operation, layout, handles, layout.bytes, false), Ok(()));
        for i in 0..layout.count {
            assert_kar_ple_span_refused(operation, layout, handles, i);
        }
        let mut overflow = handles;
        overflow[0] = ffi::BufferHandle::synthetic(u64::MAX - 63);
        assert_eq!(ranges_layout(operation, layout, overflow, layout.bytes, false), Err(Error::InvalidQwenShape));
        assert_eq!(ranges_layout(operation, layout, handles, layout.bytes, true), Err(Error::OutputAliasesInput));
    }
}

/// Span `i` too short, misaligned (when it needs alignment) and aliased by each later span is refused.
fn assert_kar_ple_span_refused(
    operation: Operation,
    layout: qwen_ffi::Layout,
    handles: [ffi::BufferHandle; 9],
    i: usize,
) {
    let mut short = layout.bytes;
    short[i] -= 1;
    assert_eq!(ranges_layout(operation, layout, handles, short, false), Err(Error::InvalidQwenShape));
    if layout.align[i] > 1 {
        let mut misaligned = handles;
        misaligned[i] = ffi::BufferHandle::synthetic(handles[i].qwen_address() + 1);
        assert_eq!(ranges_layout(operation, layout, misaligned, layout.bytes, false), Err(Error::InvalidQwenShape));
    }
    for j in i + 1..layout.count {
        let mut alias = handles;
        alias[j] = handles[i];
        assert_eq!(ranges_layout(operation, layout, alias, layout.bytes, false), Err(Error::OutputAliasesInput));
    }
}

/// A context over the unsupported-platform backend with `budget` bytes of which `allocated` are charged.
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(super) fn platform_context(driver: &crate::Driver, budget: usize, allocated: usize) -> Context<'_> {
    use crate::{FixedPairKernels, ProjectionKernels};
    Context {
        driver,
        handle: Some(ffi::ContextHandle::synthetic(1)),
        ordinal: 0,
        budget,
        allocated: Cell::new(allocated),
        poisoned: Cell::new(false),
        vector_add_kernel: Cell::new(None),
        matvec_kernel: Cell::new(None),
        q5_k_kernel: Cell::<Option<FixedPairKernels>>::new(None),
        q6_k_kernel: Cell::new(None),
        common_quantizer: Cell::new(None),
        projection_kernels: std::array::from_fn(|_| Cell::<Option<ProjectionKernels>>::new(None)),
        qwen_kernels: Cache::new(),
    }
}

/// A synthetic device buffer of `bytes` at `address` in `context`; it owns no CUDA allocation.
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(super) fn synthetic_buffer<'a>(context: &'a Context<'a>, address: u64, bytes: usize) -> DeviceBuffer<'a> {
    DeviceBuffer {
        context,
        handle: Some(ffi::BufferHandle::synthetic(address)),
        bytes,
        _thread: std::marker::PhantomData,
        borrowed: false,
    }
}

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn kar_ple_qualified_public_calls_refuse_unsupported_platform_preserve_owner_and_cache() {
    use crate::Driver;
    let driver = Driver { api: Rc::new(ffi::Api), version: 0 };
    let context = platform_context(&driver, 100_000_000, 67_119_176);
    let mut cache = synthetic_buffer(&context, 0x10000000, 67_108_864);
    let mut updates = synthetic_buffer(&context, 0x20000000, 56);
    let mut slots = synthetic_buffer(&context, 0x30000000, 64);
    let mut books = synthetic_buffer(&context, 0x40000000, 8);
    let mut out = synthetic_buffer(&context, 0x50000000, 10_240);
    assert_eq!(context.kar_ple_scatter(&mut cache, &updates, 1), Err(Error::UnsupportedPlatform));
    assert_eq!(context.kar_ple_decode(&cache, &slots, &books, &mut out), Err(Error::UnsupportedPlatform));
    assert_eq!(context.allocated.get(), 67_119_176);
    assert!(!context.poisoned.get());
    assert!(context.qwen_kernels.slots.iter().all(|slot| slot.get().is_none()));
    context.poisoned.set(true);
    assert_eq!(context.kar_ple_scatter(&mut cache, &updates, 1), Err(Error::ContextPoisoned));
    context.poisoned.set(false);
    // Synthetic buffers never own real device allocations.
    for b in [&mut cache, &mut updates, &mut slots, &mut books, &mut out] {
        b.handle = None;
    }
}

#[test]
fn qsa_new_preflight_checks_whole_spans_aliases_and_fixed_shared_memory() {
    for operation in qwen_ffi::QSA_OPERATIONS {
        let value = if operation == Operation::QsaAttend { 2051 } else { crate::MAX_CONTEXT_CELLS as u32 - 1 };
        let layout = qwen_ffi::qsa_layout(operation, value).unwrap();
        let handles = disjoint_handles();
        assert_eq!(ranges_layout(operation, layout, handles, layout.bytes, false), Ok(()));
        for output in (0..layout.count).filter(|i| layout.outputs & (1 << i) != 0) {
            assert_qsa_output_refused(operation, layout, handles, output);
        }
        let mut wrapped = handles;
        wrapped[0] = ffi::BufferHandle::synthetic(u64::MAX - 3);
        assert_eq!(ranges_layout(operation, layout, wrapped, layout.bytes, false), Err(Error::InvalidQwenShape));
        let mut malformed = layout;
        malformed.shared_bytes = if layout.shared_bytes == 0 { 8332 } else { 0 };
        assert_eq!(ranges_layout(operation, malformed, handles, layout.bytes, false), Err(Error::InvalidQwenShape));
        assert_eq!(ranges_layout(operation, layout, handles, layout.bytes, true), Err(Error::OutputAliasesInput));
        qwen_ffi::asset(operation).expect("qualified QSA component").validate(operation).unwrap();
    }
}

/// A short output span and an output aliased onto each other span are refused.
fn assert_qsa_output_refused(
    operation: Operation,
    layout: qwen_ffi::Layout,
    handles: [ffi::BufferHandle; 9],
    output: usize,
) {
    let mut short = layout.bytes;
    short[output] -= 1;
    assert_eq!(ranges_layout(operation, layout, handles, short, false), Err(Error::InvalidQwenShape));
    for input in 0..layout.count {
        if input == output {
            continue;
        }
        let mut alias = handles;
        alias[output] = handles[input];
        assert_eq!(ranges_layout(operation, layout, alias, layout.bytes, false), Err(Error::OutputAliasesInput));
    }
}
