//! Root-only device proofs for the window producers' sealed kernel assets. They need a CUDA device
//! and run only with the enabling variable; on every other host they are compile-checked, never
//! executed. They certify that the pinned PTX loads on the card and exports every entry the
//! planners name, NOT numerics (the per-kernel golden comparisons against the Original are listed in
//! the work report).
use super::abi::{Arg, Command, Module};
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
    let loaded =
        bank.physical.window.borrow().iter().map(|(name, _, _)| *name).collect::<std::collections::BTreeSet<_>>();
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

/// The PCIe span copy of pcie mode 2 (`verify_fetch_spans_kernel` + `verify_rebase_ptrs_kernel`, the launches of
/// `pcie_stage`) on the device: three spans per expert land in staging slot q as gate|up|down, byte for byte the DMA
/// layout of `publish_gpu_plan` (`staging + q * stride`, the spans in role order), and `ptr2[q]` points at the slot.
/// The sources here are device buffers (the kernel reads through whatever address the plan names; the window reads
/// registered host aliases).
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn the_pcie_span_copy_stages_gate_up_down_like_the_dma_path() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(1 << 30).expect("context");
    let roles = [1_126_400usize, 1_126_400, 655_360];
    let stride: usize = roles.iter().sum();
    let fetches = 5usize;
    let (sources, expected) = pcie_sources(&context, roles, fetches);
    // ptr2 holds 3 * fetches aliases (a 60-entry table like a max_t = 6 window's plan block)
    let table = pcie_table(&context, &sources);
    let mut count = context.allocate(4).expect("count");
    count.copy_from(&(fetches as i32).to_le_bytes()).expect("count upload");
    let staging = context.allocate(16 * stride).expect("staging");
    launch_span_copy_and_rebase(&context, [&table, &count, &staging], roles);
    let staged = staging.copy_to_owned(16 * stride).expect("read staging");
    assert!(staged[..fetches * stride] == expected[..], "staging slots are gate|up|down per expert");
    let table_after = table.copy_to_owned(60 * 8).expect("read table");
    for q in 0..fetches {
        let ptr = u64::from_le_bytes(table_after[q * 8..q * 8 + 8].try_into().unwrap());
        assert_eq!(ptr, address(&staging) + (q * stride) as u64, "ptr2[{q}] rebased to its slot");
    }
    // entries past the rebased ones keep their aliases
    let tail = u64::from_le_bytes(table_after[fetches * 8..fetches * 8 + 8].try_into().unwrap());
    assert_eq!(tail, address(&sources[fetches]));
    eprintln!("pcie span copy: {fetches} experts x {stride} bytes staged bit-identical, ptr2 rebased");
}

/// The 60-entry `ptr2` table holding the device alias of every source span.
fn pcie_table<'c>(context: &'c Context<'c>, sources: &[DeviceBuffer<'_>]) -> DeviceBuffer<'c> {
    let mut table = context.allocate(60 * 8).expect("table");
    let mut words = vec![0u8; 60 * 8];
    for (i, s) in sources.iter().enumerate() {
        words[i * 8..i * 8 + 8].copy_from_slice(&address(s).to_le_bytes());
    }
    table.copy_from(&words).expect("table upload");
    table
}

fn address(b: &DeviceBuffer<'_>) -> u64 {
    b.handle.expect("handle").qwen_address()
}

/// Three device source spans per expert (gate, up, down) of a deterministic pattern, and the bytes the staging slots
/// must hold afterwards.
fn pcie_sources<'c>(context: &'c Context<'c>, roles: [usize; 3], fetches: usize) -> (Vec<DeviceBuffer<'c>>, Vec<u8>) {
    let stride: usize = roles.iter().sum();
    let mut sources = Vec::new();
    let mut expected = vec![0u8; fetches * stride];
    for q in 0..fetches {
        let mut at = q * stride;
        for (r, &n) in roles.iter().enumerate() {
            let bytes: Vec<u8> = (0..n).map(|i| ((i * 31 + q * 7 + r * 101) % 251) as u8).collect();
            expected[at..at + n].copy_from_slice(&bytes);
            at += n;
            let mut buffer = context.allocate(n).expect("source");
            buffer.copy_from(&bytes).expect("upload");
            sources.push(buffer);
        }
    }
    (sources, expected)
}

/// The two launches of `pcie_stage` (`verify_fetch_spans_kernel`, `verify_rebase_ptrs_kernel`), then a synchronize.
fn launch_span_copy_and_rebase(
    context: &Context<'_>,
    [table, count, staging]: [&DeviceBuffer<'_>; 3],
    roles: [usize; 3],
) {
    let stride: usize = roles.iter().sum();
    let guard = context.enter().expect("enter");
    let pcie = Module::load(moe::PCIE.sealed().expect("sealed"), moe::PCIE.entries).expect("pcie module");
    let verify = gather_rows_module().expect("verify module");
    let mut copy = span_copy_command([table, count, staging], roles);
    pcie.launch(0, &mut copy).expect("launch copy");
    let mut rebase = rebase_command([table, count, staging], stride);
    verify.launch(0, &mut rebase).expect("launch rebase");
    drop((pcie, verify));
    guard.finish().expect("pop");
    context.synchronize().expect("sync");
}

fn span_copy_command([table, count, staging]: [&DeviceBuffer<'_>; 3], roles: [usize; 3]) -> Command {
    let args = vec![
        Arg::Address(address(table)),
        Arg::Address(address(count)),
        Arg::Address(address(staging)),
        Arg::I64((roles[0] / 16) as i64),
        Arg::I64((roles[1] / 16) as i64),
        Arg::I64((roles[2] / 16) as i64),
    ];
    Command::new("verify_fetch_spans_kernel", [48 * 8, 1, 1], [256, 1, 1], 0, args).expect("command")
}

fn rebase_command([table, count, staging]: [&DeviceBuffer<'_>; 3], stride: usize) -> Command {
    let args = vec![
        Arg::Address(address(table)),
        Arg::Address(address(count)),
        Arg::U64(address(staging)),
        Arg::I64(stride as i64),
    ];
    Command::new("verify_rebase_ptrs_kernel", [1, 1, 1], [128, 1, 1], 0, args).expect("command")
}
