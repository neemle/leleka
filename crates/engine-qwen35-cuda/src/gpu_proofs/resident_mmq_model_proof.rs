//! Private sole new changed-path model gate; actual source identity/load preserved.
use super::combined_changed_boundary_proof::rig::{
    DEVICE_BUDGET, MOE_REFUSAL, Owners, bind_pinned, fresh_owner_phase, require_opt_in,
};
use super::*;
use std::{env, panic::resume_unwind};

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).expect("missing operator-owned MMQ proof path")
}

// New root-only phase: fresh real target owner; no repeated capture/prefix phases.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_resident_mmq_model_numeric() {
    require_opt_in("LELEKA_STRA169_RUN_RESIDENT_MMQ_MODEL");
    let (binding, inherited) = bind_pinned(required_path);
    let driver = Driver::load().expect("prefix CUDA driver load failed");
    let device = driver.device(0).expect("prefix CUDA device0 unavailable");
    let context = Rc::new(device.create_context(DEVICE_BUDGET).expect("bounded prefix Context unavailable"));
    let mut owners = Owners::load(&binding, context.as_ref(), (MoeWeightCache::new_mmq, MOE_REFUSAL));
    let numerical = fresh_owner_phase(&binding, &context, |chunk| {
        let o = &mut owners;
        QwenForward::test_mmq_on_loaded(&binding, chunk, &o.output, &mut o.kar, &mut o.moe, &o.dense);
    });
    let mut teardown = owners.close(true);
    teardown.close_context(context);
    drop((binding, inherited));
    if let Err(primary) = numerical {
        resume_unwind(primary);
    }
    teardown.assert_clean();
    eprintln!("resident MMQ model proof teardown PASS allocated_bytes=0 context_closed=true");
}
