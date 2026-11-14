//! Tests of tests by topic (moved out of the test file by STRA-338):
//! qsa_new_slots_keep_atomic_lookup_and_uncertain_completion_owners,
//! qsa_qualified_asset_receipts_refuse_corruption_before_cache_mutation,
//! moe_qualified_methods_refuse_unsupported_platform_without_mutation,
//! qsa_qualified_public_slots_refuse_platform_without_owner_mutation.

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
use super::full_s2_bank_extent::{platform_context, synthetic_buffer};
use super::{
    Asset, Cache, Cell, Error, Mock, Operation, Rc, arguments, error, execute, nested, qwen_ffi, ready, unload,
};
use crate::{QsaIndexAppendSource, QsaPackedKv, QsaPooledImage};

#[test]
fn qsa_new_slots_keep_atomic_lookup_and_uncertain_completion_owners() {
    for operation in qwen_ffi::QSA_OPERATIONS {
        let asset = qwen_ffi::mock_asset(operation);
        assert_second_execute_reuses_the_cached_slot(operation, &asset);
        assert_lookup_and_unload_faults_publish_nothing(operation, &asset);
        assert_uncertain_completion_keeps_owners_and_poison(operation, &asset);
    }
}

fn assert_second_execute_reuses_the_cached_slot(operation: Operation, asset: &Asset) {
    let backend = Mock::default();
    let cache = Cache::new();
    execute(&backend, &cache, asset, arguments(operation)).unwrap();
    execute(&backend, &cache, asset, arguments(operation)).unwrap();
    assert_eq!(
        *backend.trace.borrow(),
        ["push", "load", "lookup", "launch", "sync", "restore", "push", "launch", "sync", "restore"]
    );
    assert_eq!(ready(&cache), 1);
}

fn assert_lookup_and_unload_faults_publish_nothing(operation: Operation, asset: &Asset) {
    let failed = Mock::fault(&["lookup", "unload"]);
    let cache = Cache::new();
    assert_eq!(execute(&failed, &cache, asset, arguments(operation)), Err(nested(error("lookup"), error("unload"))));
    assert_eq!(ready(&cache), 0);
    assert!(failed.poison.get());
    assert_eq!(*failed.trace.borrow(), ["push", "load", "lookup", "unload", "restore"]);
}

fn assert_uncertain_completion_keeps_owners_and_poison(operation: Operation, asset: &Asset) {
    let failed = Mock::fault(&["launch", "sync", "restore"]);
    let cache = Cache::new();
    let drops = Rc::new(Cell::new(0));
    assert_eq!(
        execute(&failed, &cache, asset, arguments(operation).observe_drop(Rc::clone(&drops))),
        Err(nested(nested(error("launch"), error("sync")), error("restore")))
    );
    assert_eq!(drops.get(), 0);
    assert!(failed.poison.get());
    let before = failed.trace.borrow().clone();
    assert_eq!(execute(&failed, &cache, asset, arguments(operation)), Err(Error::ContextPoisoned));
    assert_eq!(*failed.trace.borrow(), before);
    unload(&failed, &cache).unwrap();
    assert_eq!(*failed.trace.borrow(), before);
    assert_eq!(ready(&cache), 0);
}

#[test]
fn qsa_qualified_asset_receipts_refuse_corruption_before_cache_mutation() {
    for operation in qwen_ffi::QSA_OPERATIONS {
        let asset = qwen_ffi::asset(operation).expect("thirteen qualified fixed entries");
        asset.validate(operation).unwrap();
        let original_bytes = asset.ptx;
        let mut invalid = Asset { operation, ptx: original_bytes, receipt: asset.receipt, pin: asset.pin };
        invalid.receipt.ptx_sha256[0] ^= 1;
        let backend = Mock::default();
        let cache = Cache::new();
        assert_eq!(execute(&backend, &cache, &invalid, arguments(operation)), Err(Error::UnsupportedQwenOperation));
        assert!(backend.trace.borrow().is_empty());
        assert_eq!(ready(&cache), 0);

        invalid.receipt = asset.receipt;
        invalid.ptx = b"changed PTX\0";
        assert_eq!(execute(&backend, &cache, &invalid, arguments(operation)), Err(Error::UnsupportedQwenOperation));
        assert!(backend.trace.borrow().is_empty());
        assert_eq!(ready(&cache), 0);

        // A real admitted pin still follows the inherited lookup/restore
        // failure path and cannot publish a partly resolved kernel.
        let failed = Mock::fault(&["lookup"]);
        assert!(execute(&failed, &cache, asset, arguments(operation)).is_err());
        assert_eq!(*failed.trace.borrow(), ["push", "load", "lookup", "unload", "restore"]);
        assert_eq!(ready(&cache), 0);
        assert!(!failed.poison.get());
    }
}

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn moe_qualified_methods_refuse_unsupported_platform_without_mutation() {
    use crate::Driver;
    let driver = Driver { api: Rc::new(ffi::Api), version: 0 };
    let context = platform_context(&driver, 1_000_000, 99);
    for operation in MOE_OPERATIONS {
        let layout = operation.layout();
        let mut buffers = synthetic_layout_buffers(&context, layout);
        let (inputs, outputs) = buffers.split_at_mut(layout.count - 1);
        let result = match operation {
            Operation::MoeSwiglu => context.moe_swiglu_f32(&inputs[0], &inputs[1], &mut outputs[0]),
            Operation::MoeSharedScalar => context.moe_shared_scalar_f32_bf16(&inputs[0], &inputs[1], &mut outputs[0]),
            Operation::MoeSharedScale => context.moe_shared_scale_f32(&inputs[0], &inputs[1], &mut outputs[0]),
            Operation::MoeCombine => context.moe_combine_f64(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0]),
            _ => unreachable!("four frozen MoE methods"),
        };
        assert_eq!(result, Err(Error::UnsupportedPlatform));
        assert_eq!(context.allocated.get(), 99);
        assert_eq!(ready(&context.qwen_kernels), 0);
        assert!(!context.poisoned.get());
        release_synthetic_layout_buffers(&mut buffers, layout);
    }
}

/// One synthetic buffer per layout entry, at `0x1000000 * (i + 1)`.
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
fn synthetic_layout_buffers<'a>(context: &'a Context<'a>, layout: qwen_ffi::Layout) -> Vec<DeviceBuffer<'a>> {
    (0..layout.count).map(|i| synthetic_buffer(context, 0x1000000 * (i as u64 + 1), layout.bytes[i])).collect()
}

/// Check that the buffers still hold their synthetic handles and sizes, then drop the handles (no allocation behind).
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
fn release_synthetic_layout_buffers(buffers: &mut [DeviceBuffer<'_>], layout: qwen_ffi::Layout) {
    for (i, buffer) in buffers.iter_mut().enumerate() {
        assert!(buffer.handle == Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1))));
        assert_eq!(buffer.bytes, layout.bytes[i]);
        // Synthetic owners have no CUDA allocation to free.
        buffer.handle = None;
    }
}

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[test]
fn qsa_qualified_public_slots_refuse_platform_without_owner_mutation() {
    use crate::Driver;
    let driver = Driver { api: Rc::new(ffi::Api), version: 0 };
    let context = platform_context(&driver, 1_000_000, 99);
    let other = platform_context(&driver, 1_000_000, 99);
    for operation in qwen_ffi::QSA_OPERATIONS {
        let layout = operation.layout();
        let mut buffers = synthetic_layout_buffers(&context, layout);
        let (inputs, outputs) = buffers.split_at_mut(layout.outputs.trailing_zeros() as usize);
        assert_eq!(call_qsa_method(&context, operation, inputs, outputs), Err(Error::UnsupportedPlatform));
        let mut foreign = synthetic_buffer(&other, 0x90000000, layout.bytes[0]);
        assert_eq!(context.qsa_call(operation, &[&foreign], 0), Err(Error::ContextMismatch));
        foreign.handle = None;
        context.poisoned.set(true);
        let refs: Vec<_> = buffers.iter().collect();
        assert_eq!(context.qsa_call(operation, &refs, 0), Err(Error::ContextPoisoned));
        context.poisoned.set(false);
        assert_eq!(context.allocated.get(), 99);
        assert_eq!(ready(&context.qwen_kernels), 0);
        assert!(!context.poisoned.get());
        release_synthetic_layout_buffers(&mut buffers, layout);
    }
}

/// The public method of `operation` called with the split input and output buffers.
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
fn call_qsa_method(
    context: &Context<'_>,
    operation: Operation,
    inputs: &[DeviceBuffer<'_>],
    outputs: &mut [DeviceBuffer<'_>],
) -> Result<()> {
    match operation {
        Operation::QsaSplit => {
            let (q, gate) = outputs.split_at_mut(1);
            context.qsa_split_q_gate(&inputs[0], &mut q[0], &mut gate[0])
        }
        Operation::QsaNormQ => context.qsa_norm_q(&inputs[0], &inputs[1], &mut outputs[0]),
        Operation::QsaNormK => context.qsa_norm_k(&inputs[0], &inputs[1], &mut outputs[0]),
        Operation::QsaNormIndexQ => context.qsa_norm_index_q(&inputs[0], &inputs[1], &mut outputs[0]),
        Operation::QsaRopeQ => context.qsa_rope_q(&inputs[0], 0, &mut outputs[0]),
        Operation::QsaRopeK => context.qsa_rope_k(&inputs[0], 0, &mut outputs[0]),
        Operation::QsaRopeIndexQ => context.qsa_rope_index_q(&inputs[0], 0, &mut outputs[0]),
        _ => call_qsa_index_method(context, operation, inputs, outputs),
    }
}

/// The public method of the index, pack, score, top-k, attend and gate operations.
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
fn call_qsa_index_method(
    context: &Context<'_>,
    operation: Operation,
    inputs: &[DeviceBuffer<'_>],
    outputs: &mut [DeviceBuffer<'_>],
) -> Result<()> {
    match operation {
        Operation::QsaIndexAppend => context.qsa_index_append(
            QsaIndexAppendSource { raw: &inputs[0], gamma: &inputs[1], prior: &inputs[2] },
            &mut outputs[0],
            0,
        ),
        Operation::QsaPackKv => {
            let (k, v) = outputs.split_at_mut(1);
            context.qsa_pack_kv(&inputs[0], &inputs[1], &mut k[0], &mut v[0])
        }
        Operation::QsaBlockScores => context.qsa_block_scores(
            QsaPooledImage { pooled: &inputs[0], dead: &inputs[1] },
            &inputs[2],
            &mut outputs[0],
            0,
        ),
        Operation::QsaBlockTopk => context.qsa_block_topk(&inputs[0], &mut outputs[0], 0),
        Operation::QsaAttend => {
            context.qsa_attend(&inputs[0], QsaPackedKv { key: &inputs[1], value: &inputs[2] }, &mut outputs[0], 1)
        }
        Operation::QsaGate => context.qsa_gate_f32(&inputs[0], &inputs[1], &mut outputs[0]),
        _ => unreachable!("exact thirteen QSA methods"),
    }
}
