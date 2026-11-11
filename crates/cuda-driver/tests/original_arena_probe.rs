//! Temporary model-free probe (bring-up debugging): context -> original-formats workspace -> expert-group arena.
use leleka_cuda_driver::Driver;
#[test]
#[ignore = "GPU bring-up probe; no model"]
fn arena_probe() {
    let budget: usize = std::env::var("PROBE_BUDGET_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let capacity: u32 = std::env::var("PROBE_CAPACITY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(budget << 30).expect("context");
    eprintln!("PROBE context ok budget={budget}GiB");
    let mut workspace = context
        .native_integer_iq3_mmq_original_formats_workspace()
        .map_err(|e| {
            eprintln!("PROBE workspace err: {e:?}");
            e
        })
        .expect("workspace");
    eprintln!("PROBE workspace ok");
    match workspace.enable_original_expert_group_arena(capacity) {
        Ok(()) => eprintln!("PROBE arena ok capacity={capacity}"),
        Err(e) => {
            eprintln!("PROBE arena ERR: {e:?}");
            let _ = workspace.close();
            panic!("arena failed: {e:?}");
        }
    }
    let _ = workspace.close();
}
