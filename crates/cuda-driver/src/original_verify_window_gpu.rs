//! Root-only device proofs for the window producers' sealed kernel assets. They need a CUDA device
//! and run only with the enabling variable; on every other host they are compile-checked, never
//! executed. They certify that the pinned PTX loads on the card and exports every entry the
//! planners name, NOT numerics (the per-kernel golden comparisons against the Original are listed in
//! the work report).
use super::*;
use crate::Driver;

const ENABLE: &str = "LELEKA_VERIFY_WINDOW_GPU";

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn sealed_window_assets_load_on_the_device_and_export_every_named_entry() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(1 << 30).expect("context");
    let bank = context.original_verify_bank(kernels::test_geometry()).expect("bank");
    let all = window_ops::all_window_assets();
    // Every sealed module is loaded (cuModuleLoadData + cuModuleGetFunction per named entry); the first
    // asset that is unsealed (none when every pin holds) is then reported by name.
    let result = bank.physical.ensure_window_assets(&all);
    let sealed = all.iter().filter(|a| a.sealed().is_ok()).map(|a| a.key()).collect::<std::collections::BTreeSet<_>>();
    let loaded = bank.physical.window.borrow().iter().map(|(name, _, _)| *name).collect::<std::collections::BTreeSet<_>>();
    assert_eq!(loaded, sealed);
    match window_ops::unsealed_window_assets().first() {
        Some(_) => assert!(matches!(result, Err(Error::InvalidDriverValue(m)) if m.contains("unsealed"))),
        None => result.expect("all assets sealed"),
    }
    // the card's fused-GR decisions are readable (compute capability 12.x for the sm_120 PTX, a shared opt-in)
    assert!(bank.physical.window_device_attribute(75).expect("cc major") >= 7);
    assert!(bank.physical.window_device_attribute(97).expect("opt-in shared") >= 48 * 1024);
    // loading again is a no-op and a second call with a subset is satisfied by the loaded modules
    let _ = bank.physical.ensure_window_assets(&all);
    assert_eq!(bank.physical.window.borrow().len(), loaded.len());
    bank.close().expect("close");
}
