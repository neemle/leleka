//! Private sole new changed-path model gate; actual source identity/load preserved.
use super::combined_changed_boundary_proof::rig::{DEVICE_BUDGET, Owners, bind_pinned, require_opt_in};
use super::{Driver, EvaluationExecution, ModelBinding, PathBuf, Rc};
#[cfg(feature = "preview-path")]
use super::{MoeWeightCache, QwenForward};
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners;
use std::{env, panic::resume_unwind};

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).expect("missing operator-owned MMQ proof path")
}

/// The native-certified activation policy of the resident MMQ proofs.
fn native_resident_mmq<'ctx>(
    binding: &ModelBinding,
    context: &'ctx leleka_cuda_driver::Context<'ctx>,
) -> crate::qwen_forward::contract::Result<MoeWeightCache<'ctx>> {
    let execution = EvaluationExecution::ExperimentalNativeResidentMmq;
    match execution {
        EvaluationExecution::ExperimentalNativeResidentMmq => MoeWeightCache::new_native_mmq(binding, context),
        _ => panic!("native-certified activation policy required"),
    }
}
const NATIVE_MOE_REFUSAL: &str = "actual native-certified MoE/MTP device cache unavailable";

// New root-only phase: fresh real target owner; no repeated capture/prefix phases.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_layer0_native_first_mmq_diagnostic() {
    require_opt_in("LELEKA_STRA169_RUN_LAYER0_MMQ_DIAGNOSTIC");
    let (binding, inherited) = bind_pinned(required_path);
    let driver = Driver::load().expect("prefix CUDA driver load failed");
    let device = driver.device(0).expect("prefix CUDA device0 unavailable");
    let context = Rc::new(device.create_context(DEVICE_BUDGET).expect("bounded prefix Context unavailable"));
    let mut owners = Owners::load(&binding, context.as_ref(), (native_resident_mmq, NATIVE_MOE_REFUSAL));
    let numerical = owners.run(&binding, &context, |binding, session, output, kar, moe, dense| {
        QwenForward::test_layer0_pair_on_loaded(LoadedTargetOwners { binding, session, output, kar, moe, dense })
    });
    let mut teardown = owners.close(true);
    teardown.close_context(context);
    drop((binding, inherited));
    let report = match numerical {
        Ok(report) => report,
        Err(primary) => resume_unwind(primary),
    };
    teardown.assert_clean();
    let report = report.expect("same-source layer0 diagnostic refused");
    report
        .write_after_cleanup(&required_path("LELEKA_STRA169_LAYER0_DIR"))
        .expect("exclusive bounded layer0 diagnostic write failed");
    eprintln!(
        "layer0 diagnostic COMPLETE native-first same-four-rows actual-origins checked packed_down shared_scaled \
         final_products raw_words=256080 allocated_bytes=0 unpublished=true mtp=false head=false quality_pass=false \
         speed_claim=false"
    );
}
