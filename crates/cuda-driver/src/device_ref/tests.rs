//! Device proofs of the shared allocation handle. They need a CUDA device and run only with the enabling variable;
//! on every other host they are compile-checked, never executed (the handle is a thin `Rc` over a `DeviceBuffer`, which
//! cannot exist without a context, so there is nothing to build without a device).
use super::*;
use crate::{Driver, SlabAllocator, SlabPolicy};

const ENABLE: &str = "LELEKA_VERIFY_WINDOW_GPU";

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn a_released_owner_leaves_the_memory_to_the_last_holder() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(1 << 30).expect("context");
    let before = context.allocated_bytes();
    let owner = DeviceRef::from_buffer(context.allocate(4096).expect("buffer"));
    owner.copy_from_shared(&[7u8; 4096]).expect("upload through the shared handle");
    let held = owner.clone();
    assert!(owner.ptr_eq(&held));
    assert_eq!(owner.holders(), 2);
    assert_eq!(owner.len(), 4096);
    // the owner gives its handle up while the assembly still holds one: nothing is freed
    owner.release().expect("release with a holder left");
    assert_eq!(context.allocated_bytes(), before + 4096);
    assert_eq!(held.copy_to_owned(4096).expect("read back"), vec![7u8; 4096]);
    assert_eq!(held.holders(), 1);
    held.release().expect("the last holder frees");
    assert_eq!(context.allocated_bytes(), before);
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn a_handle_to_a_slab_range_keeps_the_slab_alive_after_the_allocator_released_it() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(1 << 30).expect("context");
    let before = context.allocated_bytes();
    let mut slabs = SlabAllocator::new(&context, SlabPolicy::DENSE).expect("slab allocator");
    let first = DeviceRef::from_slice(slabs.allocate(1024).expect("first range"));
    let second = DeviceRef::from_slice(slabs.allocate(2048).expect("second range"));
    assert!(!first.ptr_eq(&second));
    first.copy_from_shared(&[1u8; 1024]).expect("upload");
    second.copy_from_shared(&[2u8; 2048]).expect("upload");
    let held = second.clone();
    // the cache closes: its handles and the allocator go, one handle of an assembly is left
    first.release().expect("release first");
    second.release().expect("release second with a holder left");
    slabs.release().expect("release the allocator");
    assert!(context.allocated_bytes() > before, "the slab is still allocated");
    assert_eq!(held.copy_to_owned(2048).expect("read back"), vec![2u8; 2048]);
    held.release().expect("the last holder frees the slab");
    assert_eq!(context.allocated_bytes(), before);
}

/// The per-step path (a `run`: begin, enqueue, drain, commit) and the recorders read the handles through `Deref`
/// only. This guard keeps `.clone()` out of the modules that read the weight handles of a recorded window, so a
/// reference-count increment cannot slip into the loop unnoticed. The clones live in the assembly (the engine's caches
/// hand the handles out) and in `park` / `rearm`.
#[test]
fn the_window_and_journal_modules_never_clone_a_handle() {
    let window_ops = [
        include_str!("../original_verify/window_ops.rs"),
        include_str!("../original_verify/window_ops/gdn_stages.rs"),
        include_str!("../original_verify/window_ops/window_launches.rs"),
        include_str!("../original_verify/window_ops/qsa_prelude_ops.rs"),
        include_str!("../original_verify/window_ops/side_qsa_branches.rs"),
        include_str!("../original_verify/window_ops/side_shared_expert.rs"),
        include_str!("../original_verify/window_ops/window_ops_kernels_and_pcie_plan.rs"),
    ];
    let journals = [
        include_str!("../original_verify/original_verify_gdn_journal/verify_gdn_fused_step.rs"),
        include_str!("../original_verify/original_verify_gdn_journal/verify_gdn_journal_ladder_logits_scan.rs"),
        include_str!("../original_verify/original_verify_gdn_journal/verify_gdn_journal_stage_and_commit.rs"),
        include_str!("../original_verify/original_verify_gdn_journal/verify_gdn_journal_window_launches.rs"),
        include_str!("../qsa_prompt_index/resident_index/verification_commit/verify_qsa_journal_capture_commit.rs"),
        include_str!("../qsa_prompt_index/resident_index/verification_commit/verify_qsa_journal_index_image.rs"),
    ];
    for source in window_ops.iter().chain(journals.iter()) {
        let code = source.split("#[cfg(test)]").next().unwrap_or(source);
        assert!(!code.contains(".clone()"), "a window or journal module clones: handles are dereferenced there");
    }
}
