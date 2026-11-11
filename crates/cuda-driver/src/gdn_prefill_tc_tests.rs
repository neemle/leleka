//! Host tests of `gdn_prefill_tc`: layout, launch parameters, the dispatch decision table and the launch list.
//! No device.
use super::*;

fn device(cc_major: u32, multiprocessors: u32, shared_optin: u32) -> DeviceGeometry {
    DeviceGeometry { cc_major, multiprocessors, shared_optin }
}
/// The RTX 5090: compute capability 12.0, 170 SMs, 101,376 bytes of opt-in shared memory a block.
const RTX_5090: DeviceGeometry = DeviceGeometry { cc_major: 12, multiprocessors: 170, shared_optin: 101_376 };
/// The prompt device's dequantization scratch the scan runs in.
const SCRATCH: usize = 52_428_800;

fn handle(address: u64) -> BufferHandle {
    BufferHandle::synthetic(address)
}
fn io() -> RecurrenceIo {
    let [state_in, state_out, h, gate, beta, y, witness, scratch] =
        [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x1_0000_0000].map(handle);
    RecurrenceIo { state_in, state_out, h, gate, beta, y, witness, scratch }
}
fn address(arg: &BatchArg) -> u64 {
    match arg {
        BatchArg::Address(h) => h.qwen_address(),
        _ => panic!("not an address"),
    }
}
fn int(arg: &BatchArg) -> i64 {
    match arg {
        BatchArg::I64(x) => *x,
        BatchArg::I32(x) => i64::from(*x),
        _ => panic!("not an integer"),
    }
}

#[test]
fn the_shared_memory_and_scratch_plans_are_the_frozen_ones() {
    // kTcScanSmemSplit: 2 (4 GCH KP 2 + GCH 16) + GCH VP 4 + 4 GCH PP 2 + 16,
    // with KP = 136, VP = 132, PP = 40, GCH = 32
    assert_eq!(2 * (4 * 32 * 136 * 2 + 32 * 16) + 32 * 132 * 4 + 4 * 32 * 40 * 2 + 16, SCAN_SMEM as usize);
    assert_eq!(4 * 32 * 136 * 2 + 2 * 32 * 33 * 4, PREP_SMEM as usize);
    // the 99-KB opt-in of sm_86 / sm_89 / sm_120 holds the scan
    const { assert!(SCAN_SMEM <= 101_376 && PREP_SMEM <= 48 * 1024) };
    assert_eq!(SCRATCH_PER_CHUNK, 942_272);
    assert_eq!(SCRATCH_PER_CHUNK * UPSTREAM_CHUNKS, 60_305_408, "upstream's frozen scratch for HV 48 / HK 16");
    // cp.async copies 16-byte pieces: every part starts on a 16-byte boundary for any chunk count (the 4-byte scales
    // are 192 bytes a chunk)
    for chunks in 1..=UPSTREAM_CHUNKS {
        let mut offset = 0;
        for (i, bytes) in SCRATCH_PARTS.iter().enumerate() {
            assert_eq!(offset % 16, 0, "part {i} at {offset} with {chunks} chunks");
            offset += bytes * chunks;
        }
    }
}

#[test]
fn the_source_names_the_same_plans() {
    let source = include_str!("gdn_prefill_tc.cu");
    for needle in
        ["kTcScanSmemSplit == 97808", "kTcPrepSmem == 43264", "constexpr int S = 128, HK = 16, HV = 48, C = 10240"]
    {
        assert!(source.contains(needle), "gdn_prefill_tc.cu lacks {needle:?}");
    }
    for entry in ENTRIES {
        let name = entry.to_str().expect("ascii");
        assert!(source.contains(name), "gdn_prefill_tc.cu lacks the entry {name}");
    }
}

#[test]
fn the_dequantization_scratch_holds_55_chunks_so_the_scan_costs_no_extra_memory() {
    assert_eq!(chunks_fitting(SCRATCH), 55);
    assert_eq!(chunks_fitting(60_305_408), UPSTREAM_CHUNKS);
    assert_eq!(chunks_fitting(2 * 60_305_408), UPSTREAM_CHUNKS);
    assert_eq!(chunks_fitting(SCRATCH_PER_CHUNK - 1), 0);
    const { assert!(55 * SCRATCH_PER_CHUNK <= SCRATCH && 56 * SCRATCH_PER_CHUNK > SCRATCH) };
}

#[test]
fn the_decision_table_refuses_every_card_the_plan_does_not_fit() {
    let plan_of = |d, bytes| plan(true, d, bytes);
    assert_eq!(plan(false, RTX_5090, SCRATCH), Err(Refusal::NotRequested), "off unless asked");
    assert_eq!(
        plan_of(device(8, 170, 101_376), SCRATCH),
        Err(Refusal::ComputeCapability(8)),
        "sm_86 has no companion image"
    );
    assert_eq!(plan_of(device(11, 170, 101_376), SCRATCH), Err(Refusal::ComputeCapability(11)));
    assert_eq!(
        plan_of(device(12, 47, 101_376), SCRATCH),
        Err(Refusal::Multiprocessors(47)),
        "fewer SMs than value heads"
    );
    assert_eq!(plan_of(device(12, 170, SCAN_SMEM - 1), SCRATCH), Err(Refusal::SharedMemory(SCAN_SMEM - 1)));
    assert_eq!(plan_of(device(12, 170, 48 * 1024), SCRATCH), Err(Refusal::SharedMemory(48 * 1024)), "no opt-in");
    assert_eq!(plan_of(RTX_5090, SCRATCH_PER_CHUNK - 1), Err(Refusal::Scratch));
    assert!(plan_of(device(12, 48, SCAN_SMEM), SCRATCH).is_ok());
}

#[test]
fn two_value_tiles_a_head_from_96_multiprocessors() {
    let tiles = |sms| plan(true, device(12, sms, 101_376), SCRATCH).expect("plan").tiles();
    assert_eq!([tiles(48), tiles(84), tiles(95), tiles(96), tiles(110), tiles(170)], [1, 1, 1, 2, 2, 2]);
    let five_thousand_ninety = plan(true, RTX_5090, SCRATCH).expect("plan");
    assert_eq!((five_thousand_ninety.tiles(), five_thousand_ninety.chunks()), (2, 55));
    assert_eq!(five_thousand_ninety.scan_shape(), (96, 128), "96 blocks of 4 warps, one wave on 170 SMs");
    assert_eq!(plan(true, device(12, 84, 101_376), SCRATCH).expect("plan").scan_shape(), (48, 256));
}

#[test]
fn a_run_takes_the_scan_from_128_tokens_and_walks_super_blocks_of_the_scratch() {
    let p = plan(true, RTX_5090, SCRATCH).expect("plan");
    assert!(!p.takes(1) && !p.takes(127) && p.takes(128) && p.takes(8192));
    assert_eq!(p.super_blocks(128), [(0, 4)]);
    assert_eq!(p.super_blocks(129), [(0, 5)], "a partial chunk is a chunk");
    assert_eq!(p.super_blocks(1760), [(0, 55)]);
    assert_eq!(p.super_blocks(1761), [(0, 55), (1760, 1)]);
    let all = p.super_blocks(8192);
    assert_eq!(all.len(), 5);
    assert_eq!(all.iter().map(|b| b.1).sum::<usize>(), 256, "8192 tokens are 256 chunks");
    assert_eq!(all[4], (7040, 36));
    for t in [128usize, 200, 1759, 1760, 1761, 3520, 3521, 4099, 8191, 8192] {
        let blocks = p.super_blocks(t);
        assert_eq!(blocks[0].0, 0);
        for pair in blocks.windows(2) {
            assert_eq!(pair[1].0, pair[0].0 + pair[0].1 * CHUNK_TOKENS, "t={t}: contiguous");
        }
        let (last_t0, last) = *blocks.last().unwrap();
        assert!(last_t0 < t && last_t0 + last * CHUNK_TOKENS >= t && last_t0 + (last - 1) * CHUNK_TOKENS < t, "t={t}");
    }
}

#[test]
fn the_launch_list_orders_prep_and_scan_and_chains_the_state() {
    let p = plan(true, RTX_5090, SCRATCH).expect("plan");
    let io = io();
    let list = launches(&p, &io, (SCRATCH, 8192)).expect("launches");
    assert_eq!(list.len(), 10, "a prep and a scan for each of the 5 super-blocks");
    for (i, pair) in list.chunks(2).enumerate() {
        let (prep, scan) = (&pair[0], &pair[1]);
        assert_eq!((prep.entry, prep.block, prep.smem, prep.args.len()), (0, 256, PREP_SMEM, 10));
        assert_eq!(prep.grid as usize, [55, 55, 55, 55, 36][i] * 16, "a block a (chunk, key head)");
        assert_eq!((scan.entry, scan.grid, scan.block, scan.smem, scan.args.len()), (2, 96, 128, SCAN_SMEM, 13));
        // state: the first scan reads the prior state, the others what the scan before wrote; all write state_out
        assert_eq!(address(&scan.args[0]), if i == 0 { 0x1000 } else { 0x2000 });
        assert_eq!(address(&scan.args[1]), 0x2000);
        assert_eq!(int(&scan.args[9]), (i * 1760) as i64, "first token of the super-block");
        assert_eq!(int(&scan.args[10]), [55, 55, 55, 55, 36][i]);
        assert_eq!(int(&scan.args[11]), 8192, "tokens of the whole run");
        assert_eq!(address(&scan.args[12]), 0x7000, "the state witness word");
        assert_eq!(address(&scan.args[8]), 0x6000, "the readout buffer");
    }
}

#[test]
fn the_launch_list_stays_inside_the_scratch_and_refuses_what_does_not_fit() {
    let p = plan(true, RTX_5090, SCRATCH).expect("plan");
    let io = io();
    let list = launches(&p, &io, (SCRATCH, 4096)).expect("launches");
    let base = 0x1_0000_0000u64;
    let mut parts: Vec<(u64, usize)> = list[0].args[3..8].iter().map(address).map(|a| (a, 0)).collect();
    parts.iter_mut().zip(SCRATCH_PARTS).for_each(|(p, bytes)| p.1 = bytes * 55);
    assert_eq!(parts[0].0, base, "T images first");
    for pair in parts.windows(2) {
        assert_eq!(pair[1].0, pair[0].0 + pair[0].1 as u64, "parts follow each other");
    }
    let end = parts[4].0 + parts[4].1 as u64;
    assert!(end - base <= SCRATCH as u64, "the five parts end at {} of {SCRATCH}", end - base);
    assert!(launches(&p, &io, (SCRATCH, 0)).is_err(), "an empty run launches nothing");
    assert_eq!(
        launches(&p, &io, (SCRATCH, 1)).expect("one token").len(),
        2,
        "the kernels run any length; takes() is the dispatch"
    );
    assert!(launches(&p, &io, (SCRATCH - 1_000_000, 4096)).is_err(), "a scratch shorter than the plan's chunks");
}

#[test]
fn the_sealed_image_is_pinned_and_exports_the_three_entries() {
    assert!(admit().is_ok(), "gdn_prefill_tc.ptx must match PIN (scripts/gpu-bringup/reseal_own.py)");
    let ptx = std::str::from_utf8(&PTX[..PTX.len() - 1]).expect("ascii");
    assert!(ptx.lines().any(|l| l == ".target sm_120") && ptx.lines().any(|l| l == ".address_size 64"));
    for entry in ENTRIES {
        let name = entry.to_str().expect("ascii");
        assert!(ptx.contains(&format!(".visible .entry {name}(")), "{name}");
    }
    assert_eq!(ptx.matches(".entry ").count(), ENTRIES.len(), "no other kernel in the asset");
    assert!(!ptx.contains("UNSEALED"));
}

#[test]
fn small_super_blocks_chain_the_state_through_state_out() {
    let p = plan(true, RTX_5090, SCRATCH).expect("plan").with_chunks(3).with_tiles(1);
    assert_eq!(p.super_blocks(200), [(0, 3), (96, 3), (192, 1)]);
    let list = launches(&p, &io(), (SCRATCH, 200)).expect("launches");
    let scans: Vec<_> = list.iter().filter(|l| l.entry == 1).collect();
    assert_eq!(scans.len(), 3);
    assert_eq!(scans.iter().map(|l| (l.grid, l.block)).collect::<Vec<_>>(), [(48, 256); 3]);
    assert_eq!(scans.iter().map(|l| address(&l.args[0])).collect::<Vec<_>>(), [0x1000, 0x2000, 0x2000]);
    assert!(scans.iter().all(|l| address(&l.args[1]) == 0x2000), "every scan writes state_out");
}
