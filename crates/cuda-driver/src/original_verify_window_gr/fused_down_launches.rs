//! `LELEKA_SM120_GR_DOWN_FUSED` (`fused_down.rs`, `sm120_gr_down_fused.cu`): the plan, the decision, the asset and the
//! layout the kernel assumes.

use super::super::super::chain::{self, ChainFlags};
use super::super::fused_down::{
    E_GR_DOWN_FUSED, FusedDownDecision, GR_DOWN_FUSED, decide, fused_down_geometry, fused_down_max_shared,
    plan_hc_read_launches, shared_attributes,
};
use super::{
    GrConfig, GrVariant, HcHalf, Launch, Rows, arena, entry_declared, flash_hc, from_card, rows, sm120, test_geometry,
    tiled_down_geometry, weights, window, words,
};

const E_SPLIT_CHAIN: &str = "chain_gr_split";
const E_DOWN_TILED: &str = "chain_gr_down_t2w8_nb4";
const E_UP8: &str = "chain_gr_up8";

fn chain_gr() -> ChainFlags {
    ChainFlags { gr: true, ..ChainFlags::default() }
}
fn fused_card() -> GrConfig {
    sm120(GrVariant::Staged).with_fused_down(true)
}
fn launches(cfg: &GrConfig, half: HcHalf, apply: bool, r: Rows) -> Vec<Launch> {
    let m = arena();
    let g = test_geometry();
    plan_hc_read_launches(window(&m, &g, cfg), &weights(), half, apply, r).unwrap()
}
fn entries(l: &[Launch]) -> Vec<&'static str> {
    l.iter().map(|x| x.entry).collect()
}

#[test]
fn the_geometry_is_the_down_kernels_with_the_activations_of_two_tokens_in_shared_memory() {
    for tokens in 1..=8usize {
        let (grid, shared) = fused_down_geometry(flash_hc(), tokens);
        assert_eq!(grid, [41, tokens.div_ceil(2) as u32, 1]);
        assert_eq!(grid, tiled_down_geometry(flash_hc(), tokens).0, "same grid as chain_gr_down_t2w8_nb4");
        assert_eq!(shared, tokens.min(2) as u32 * 40_960);
    }
    assert_eq!(fused_down_max_shared(flash_hc()), 81_920);
    assert!(fused_down_max_shared(flash_hc()) <= sm120(GrVariant::Staged).usable_shared);
}

#[test]
fn the_switch_is_off_in_every_config_the_card_derives() {
    assert!(!sm120(GrVariant::Staged).down_fused);
    assert!(!from_card(GrVariant::Staged, (8, 6), 101_376, 49_152).down_fused);
    assert!(fused_card().down_fused && !fused_card().with_fused_down(false).down_fused);
    assert!(shared_attributes(&sm120(GrVariant::Staged)).is_empty());
}

#[test]
fn a_fused_read_is_the_fused_launch_then_the_unchanged_up_launch_with_the_same_struct() {
    let (off, on) = chain::with_flags(chain_gr(), || {
        let r = rows(0, 8, 0);
        (
            launches(&sm120(GrVariant::Staged), HcHalf::Attention, true, r),
            launches(&fused_card(), HcHalf::Attention, true, r),
        )
    });
    assert_eq!(entries(&off), [E_SPLIT_CHAIN, E_DOWN_TILED, E_UP8]);
    assert_eq!(entries(&on), [E_GR_DOWN_FUSED, E_UP8]);
    let fused = &on[0];
    assert!(std::ptr::eq(fused.asset, &GR_DOWN_FUSED));
    assert_eq!((fused.grid, fused.block, fused.shared), ([41, 4, 1], [256, 1, 1], 81_920));
    // the by-value struct is the one the split and the down kernel get, and the up launch is the same launch
    assert_eq!(words(fused), words(&off[0]));
    assert_eq!(words(fused), words(&off[1]));
    assert_eq!(on[1], off[2]);
}

#[test]
fn every_window_size_and_group_gets_its_rows_grid_and_shared_bytes() {
    chain::with_flags(chain_gr(), || {
        for t in 1..=8usize {
            let first = t.div_ceil(2);
            let groups = if t >= 2 { vec![(0, first), (first, t)] } else { vec![(0, t)] };
            for (gi, (b, e)) in groups.into_iter().enumerate() {
                let l = launches(&fused_card(), HcHalf::Ffn, false, rows(b, e, gi));
                let n = e - b;
                assert_eq!((l[0].grid, l[0].shared), fused_down_geometry(flash_hc(), n), "t={t}");
                assert_eq!(words(&l[0])[113], n as u64);
                assert_eq!(words(&l[1])[113], n as u64);
            }
        }
    });
}

#[test]
fn without_the_chain_pair_or_the_staged_variant_or_the_room_the_default_launches_run() {
    let default = |cfg: &GrConfig| launches(cfg, HcHalf::Attention, false, rows(0, 4, 0));
    // no chain group: the Original kernels, whatever the switch says
    assert_eq!(default(&fused_card()), default(&sm120(GrVariant::Staged)));
    chain::with_flags(chain_gr(), || {
        // the 8-row kernels of LELEKA_CHAIN_DOWN=w8 are not the pair this replaces
        chain::set_down_override(0);
        let w8 = default(&fused_card());
        chain::set_down_override(-1);
        assert!(!entries(&w8).contains(&E_GR_DOWN_FUSED));
        // the plain and split variants have no chain kernels
        for variant in [GrVariant::Plain, GrVariant::Split] {
            let l = default(&sm120(variant).with_fused_down(true));
            assert!(!entries(&l).contains(&E_GR_DOWN_FUSED), "{variant:?}");
        }
        // a card without 81,920 bytes
        let small = from_card(GrVariant::Staged, (12, 0), 49_152, 49_152).with_fused_down(true);
        assert!(!entries(&default(&small)).contains(&E_GR_DOWN_FUSED));
    });
}

#[test]
fn bad_rows_are_refused_as_before() {
    let m = arena();
    let g = test_geometry();
    let cfg = fused_card();
    chain::with_flags(chain_gr(), || {
        for bad in [rows(3, 3, 0), rows(0, 9, 0), rows(7, 9, 1)] {
            assert!(plan_hc_read_launches(window(&m, &g, &cfg), &weights(), HcHalf::Ffn, true, bad).is_err());
        }
    });
}

#[test]
fn the_switch_is_off_by_default_and_follows_its_own_variable_on_a_12_x_card_only() {
    use super::super::super::sm120::{DEFAULT_ON_GR_DOWN_FUSED, Sm120Switches};
    let resolve = |cc: (i32, i32), pairs: &'static [(&'static str, &'static str)]| {
        Sm120Switches::resolve(cc.0, cc.1, move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()))
    };
    const VAR: &str = "LELEKA_SM120_GR_DOWN_FUSED";
    assert!(!DEFAULT_ON_GR_DOWN_FUSED && !resolve((12, 0), &[]).gr_down_fused);
    assert!(resolve((12, 0), &[(VAR, "1")]).gr_down_fused && resolve((12, 1), &[(VAR, "on")]).gr_down_fused);
    assert!(!resolve((12, 0), &[(VAR, "0")]).gr_down_fused);
    // the kernel is sm_120 PTX: a card below 12.x never takes it
    assert!(!resolve((8, 6), &[(VAR, "1")]).gr_down_fused);
    // no other switch follows it, and it follows no other
    let only = resolve((12, 0), &[(VAR, "1")]);
    assert_eq!(Sm120Switches { gr_down_fused: false, ..only }, Sm120Switches::default());
    assert!(!resolve((12, 0), &[("LELEKA_SM120_FUSED_GDN", "1")]).gr_down_fused);
    assert!(!only.side_branches().any());
}

#[test]
fn the_decision_names_why_a_wanted_switch_does_nothing() {
    let staged = sm120(GrVariant::Staged);
    assert_eq!(decide(false, &staged, true), FusedDownDecision::Off);
    assert_eq!(decide(true, &staged, true), FusedDownDecision::On);
    assert!(matches!(decide(true, &staged, false), FusedDownDecision::Refused(why) if why.contains("chain")));
    assert!(matches!(decide(true, &sm120(GrVariant::Split), true), FusedDownDecision::Refused(_)));
    let small = from_card(GrVariant::Staged, (12, 0), 49_152, 49_152);
    assert!(matches!(decide(true, &small, true), FusedDownDecision::Refused(why) if why.contains("shared")));
}

#[test]
fn the_kernel_asks_the_driver_for_two_tokens_of_shared_memory() {
    let attrs = shared_attributes(&fused_card());
    assert_eq!(attrs.len(), 1);
    assert!(std::ptr::eq(attrs[0].0, &GR_DOWN_FUSED));
    assert_eq!((attrs[0].1, attrs[0].2), (E_GR_DOWN_FUSED, 81_920));
}

// ------------------------------------------------------------------------------------------------ the asset
fn fused_ptx() -> String {
    String::from_utf8_lossy(GR_DOWN_FUSED.ptx).into_owned()
}
fn entry_body<'a>(ptx: &'a str, entry: &str) -> &'a str {
    let from = ptx.find(&format!(".entry {entry}(")).expect("entry");
    let to = ptx[from + 1..].find(".entry ").map_or(ptx.len(), |i| from + 1 + i);
    &ptx[from..to]
}

#[test]
fn the_asset_is_sealed_exports_its_entry_and_takes_one_912_byte_struct() {
    GR_DOWN_FUSED.assert_sealed_and_fail_closed();
    let text = fused_ptx();
    assert!(entry_declared(&text, E_GR_DOWN_FUSED));
    assert!(text.contains(&format!("{E_GR_DOWN_FUSED}_param_0[912]")), "one GrMulti by value");
    assert!(text.contains(".target sm_120"));
    assert_eq!(text.matches(".entry ").count(), 1);
}

/// The chains of the split kernel's sum of squares as nvcc contracts them: `mul.f32 s, y, y`, then three
/// `fma.rn.f32 s', a, a, s` (`x * x`, `z * z`, `w * w` in that order).
fn square_chains(ptx: &str) -> usize {
    let words = |l: &str| -> Vec<String> {
        l.trim().trim_end_matches(';').split([' ', ',', '\t']).filter(|w| !w.is_empty()).map(String::from).collect()
    };
    let lines: Vec<Vec<String>> = ptx.lines().map(words).collect();
    let mut found = 0;
    for w in lines.windows(4) {
        if w[0].len() != 4 || w[0][0] != "mul.f32" || w[0][2] != w[0][3] {
            continue;
        }
        let mut prev = &w[0][1];
        let mut contracted = true;
        for fma in &w[1..] {
            contracted &= fma.len() == 5 && fma[0] == "fma.rn.f32" && fma[2] == fma[3] && fma[4] == *prev;
            prev = &fma[1];
        }
        found += usize::from(contracted);
    }
    found
}

#[test]
fn the_sum_of_squares_has_the_fma_chain_of_the_split_kernel() {
    let chain_ptx = String::from_utf8_lossy(chain::CHAIN.ptx).into_owned();
    // one chain per round of the split kernel's loop; the fused kernel has one for every round a thread can have in a
    // stream, for each of its two tokens
    assert_eq!(square_chains(entry_body(&chain_ptx, "chain_gr_split")), 10);
    let text = fused_ptx();
    assert!(square_chains(&text) >= 20, "{} chains", square_chains(&text));
    // the same single-precision operations around it: rsqrt.approx of (sum / 2560 + eps), the sigmoid and the silu
    assert_eq!(text.matches("rsqrt.approx.f32").count(), 1);
    assert!(text.contains("div.rn.f32") && text.contains("0f45200000"), "division by 2560, not a reciprocal multiply");
    assert!(!text.contains(".ftz") && !text.contains("div.full"), "no fast-math forms");
}

// ------------------------------------------------------------------------------ the layout the kernel assumes
/// `slot_of` of the kernel: where float4 number `f4` of a token sits in shared memory (the staging layout of
/// `chain_gr_down_t2w8_nb4`: the two float4 of a lane's eight columns 160 apart).
fn slot_of(f4: usize) -> usize {
    let (h, s4) = (f4 / 320, f4 % 320);
    h * 320 + (s4 & 1) * 160 + (s4 >> 1)
}

#[test]
fn the_shared_slots_are_a_permutation_and_a_lane_reads_its_eight_weight_columns() {
    let mut seen = vec![false; 2560];
    for f4 in 0..2560 {
        assert!(!std::mem::replace(&mut seen[slot_of(f4)], true), "slot of float4 {f4} used twice");
    }
    // the dot of tile h, chunk q, lane l reads slots h * 320 + j and h * 320 + 160 + j (j = l + 32 q) and multiplies
    // them with weight uint4 number h * 160 + j: columns 8 (h * 160 + j) .. + 8 of the row
    for (h, q, lane) in [(0usize, 0usize, 0usize), (3, 4, 31), (7, 2, 17), (5, 1, 9)] {
        let j = lane + 32 * q;
        let column = (h * 160 + j) * 8;
        assert_eq!(slot_of(column / 4), h * 320 + j, "first four columns");
        assert_eq!(slot_of(column / 4 + 1), h * 320 + 160 + j, "last four columns");
    }
}

#[test]
fn every_element_is_staged_once_in_the_stream_the_split_kernel_gives_it() {
    // thread t, round mm: elements 4 t + 1024 mm .. + 4, of stream (4 t + 1024 mm) / 2560; rounds ascend per thread
    let mut count = vec![0u8; 10_240];
    for t in 0..256usize {
        let mut last_round = [None::<usize>; 4];
        for mm in 0..10usize {
            let i = 4 * t + 1024 * mm;
            let c = i / 2560;
            assert_eq!((i + 3) / 2560, c, "four floats never straddle two streams");
            assert!(last_round[c].is_none_or(|p| p < mm));
            last_round[c] = Some(mm);
            for e in 0..4 {
                count[i + e] += 1;
            }
        }
    }
    assert!(count.iter().all(|&c| c == 1));
}
