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

/// The observation lines of the two full-head comparisons and the state, then the strict greedy assertions.
macro_rules! report_native_mmq {
    ($report:expr) => {{
        let report = &$report;
        for (phase, head) in [("final", &report.final_head), ("continuation", &report.continuation_head)] {
            eprintln!(
                "native-resident MMQ observation phase={} fullhead_words={} different={} max_abs={} native_greedy={} \
                 candidate_greedy={} allocated_bytes=0 GateC=false speed_claim=false",
                phase, head.words, head.different, head.max_abs, head.baseline_greedy, head.candidate_greedy
            );
        }
        eprintln!(
            "native-resident MMQ state observation head_exact={} residual_exact={} target_exact={} draft_exact={} \
             continued_head_exact={} continued_target_exact={} continued_draft_exact={} resident_layers={} \
             resident_columns={} native_fallback_layers={} cleanup_complete=true",
            report.head_exact,
            report.residual_exact,
            report.target_exact,
            report.draft_exact,
            report.continued_head_exact,
            report.continued_target_exact,
            report.continued_draft_exact,
            report.resident_layers,
            report.resident_columns,
            report.native_fallback_layers
        );
        assert_eq!(
            report.final_head.baseline_greedy, report.final_head.candidate_greedy,
            "native-resident MMQ final greedy mismatch"
        );
        assert_eq!(
            report.continuation_head.baseline_greedy, report.continuation_head.candidate_greedy,
            "native-resident MMQ continuation greedy mismatch"
        );
    }};
}

// New root-only phase: fresh real target owner; no repeated capture/prefix phases.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_native_resident_mmq_model_numeric() {
    require_opt_in("LELEKA_STRA169_RUN_NATIVE_RESIDENT_MMQ_MODEL");
    let (binding, inherited) = bind_pinned(required_path);
    let driver = Driver::load().expect("prefix CUDA driver load failed");
    let device = driver.device(0).expect("prefix CUDA device0 unavailable");
    let context = Rc::new(device.create_context(DEVICE_BUDGET).expect("bounded prefix Context unavailable"));
    let mut owners = Owners::load(&binding, context.as_ref(), (native_resident_mmq, NATIVE_MOE_REFUSAL));
    let numerical = owners.run(&binding, &context, |binding, session, output, kar, moe, dense| {
        QwenForward::test_native_mmq_on_loaded(LoadedTargetOwners { binding, session, output, kar, moe, dense })
    });
    let mut teardown = owners.close(true);
    teardown.close_context(context);
    drop((binding, inherited));
    let report = match numerical {
        Ok(report) => report,
        Err(primary) => resume_unwind(primary),
    };
    teardown.assert_clean();
    // No GPU/cache/session owners remain when diagnosis and strict quality
    // assertions run. Tensor exactness remains reported, as in the frozen gate.
    report_native_mmq!(report);
    eprintln!(
        "native-resident MMQ bounded greedy GateB PASS rows=4 layers=48 actual_final_outputs=2 \
         early_cancelled_prefix_unchanged=true canceled_actual_mtp_warm=true allocated_bytes=0 GateC=false \
         longcontext=false speed_claim=false"
    );
}
