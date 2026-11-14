//! Tests of the GPU plan sink: DMA option defaults per platform, the plan block carve, empty and corrupt plans,
//! and when flag B waits for the PCIe staging copies.

use super::*;

fn words(bytes: &[u8]) -> Vec<i32> {
    bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn the_batch_copy_is_off_on_windows_and_wsl_and_the_switches_still_force_it() {
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| pairs.iter().find(|p| p.0 == name).map_or(String::new(), |p| p.1.to_string())
    };
    // (many, batch, flag B by stream write)
    assert_eq!(dma_options_for(false, false, env(&[])), (true, true, true), "Linux keeps everything on");
    assert_eq!(
        dma_options_for(false, true, env(&[])),
        (true, false, true),
        "native Windows: no batch, stream write kept"
    );
    assert_eq!(dma_options_for(true, false, env(&[])), (true, false, false), "WSL2: neither");
    assert_eq!(dma_options_for(false, true, env(&[("LELEKA_PCIE_DMA_BATCH", "on")])).1, true);
    assert_eq!(dma_options_for(true, false, env(&[("LELEKA_PCIE_FLAGB", "write")])).2, true);
    assert_eq!(
        dma_options_for(
            false,
            false,
            env(&[("LELEKA_PCIE_DMA_BATCH", "off"), ("LELEKA_PCIE_DMA_MANY", "off"), ("LELEKA_PCIE_FLAGB", "host")])
        ),
        (false, false, false)
    );
}

#[test]
fn the_block_is_the_literal_gpu_plan_sink_carve() {
    // a 3-row group of a max_t = 4 window: cap = 40, 30 entries
    let layout = PlanLayout::new(40);
    let vram: Vec<(u64, &[u16])> = vec![(0x1000, &[0, 13]), (0x2000, &[5])];
    let pcie: Vec<(u64, &[u16])> = vec![(0x9000, &[2, 21, 27]), (0x9800, &[29])];
    let w = words(&encode_plan_block(&layout, PlanEntryShape { cap: 40, k: 10, n_entries: 30 }, &vram, &pcie).unwrap());
    assert_eq!(w.len(), layout.words);
    assert_eq!(&w[..4], &[2, 7, 2, 0], "vram groups, gpu entries, pcie groups");
    assert_eq!(&w[layout.start..layout.start + 3], &[0, 2, 3]);
    assert_eq!(&w[layout.dst..layout.dst + 7], &[0, 13, 5, 2, 21, 27, 29]);
    assert_eq!(&w[layout.tok..layout.tok + 7], &[0, 1, 0, 0, 2, 2, 2]);
    let u64_at = |at: usize| (w[at] as u32 as u64) | ((w[at + 1] as u32 as u64) << 32);
    assert_eq!((u64_at(layout.ptr), u64_at(layout.ptr + 2)), (0x1000, 0x2000));
    assert_eq!((u64_at(layout.ptr2), u64_at(layout.ptr2 + 2)), (0x9000, 0x9800));
    assert_eq!(&w[layout.start2..layout.start2 + 3], &[3, 6, 7]);
}

#[test]
fn an_empty_plan_is_the_run_loops_empty_plan() {
    let layout = PlanLayout::new(80);
    let w = words(&encode_plan_block(&layout, PlanEntryShape { cap: 80, k: 10, n_entries: 80 }, &[], &[]).unwrap());
    assert!(w.iter().all(|&x| x == 0));
}

#[test]
fn a_corrupt_plan_is_refused_not_repaired() {
    let layout = PlanLayout::new(40);
    let one = |e: &'static [u16]| vec![(0x1000u64, e)];
    // entry outside the group's rows, repeated within and across groups, empty group, null pointer
    assert!(encode_plan_block(&layout, PlanEntryShape { cap: 40, k: 10, n_entries: 20 }, &one(&[20]), &[]).is_err());
    assert!(encode_plan_block(&layout, PlanEntryShape { cap: 40, k: 10, n_entries: 20 }, &one(&[3, 3]), &[]).is_err());
    assert!(
        encode_plan_block(&layout, PlanEntryShape { cap: 40, k: 10, n_entries: 20 }, &one(&[3]), &one(&[3])).is_err()
    );
    assert!(encode_plan_block(&layout, PlanEntryShape { cap: 40, k: 10, n_entries: 20 }, &one(&[]), &[]).is_err());
    assert!(encode_plan_block(&layout, PlanEntryShape { cap: 40, k: 10, n_entries: 20 }, &[(0, &[1])], &[]).is_err());
    // more entries than the block holds
    assert!(encode_plan_block(&layout, PlanEntryShape { cap: 40, k: 10, n_entries: 50 }, &[], &[]).is_err());
}

#[test]
fn flag_b_waits_for_the_staging_copies_only_for_a_dma_group_with_a_pcie_source() {
    use plan_phases::{FlagBRoute::*, flag_b_route};
    assert_eq!(flag_b_route(false, true), BehindStagingCopies, "DMA with a source: behind the copies");
    assert_eq!(flag_b_route(false, false), AtOnce, "no PCIe source: at once");
    assert_eq!(flag_b_route(true, true), AtOnce, "copy kernel: the graph stages, flag B at once");
    assert_eq!(flag_b_route(true, false), AtOnce);
}
