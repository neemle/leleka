//! `LELEKA_SM120_HEAD_CHAIN_BATCH` (`head_chain.rs`, `sm120_head_chain.cu`): the plan, the decision, the asset and the
//! arithmetic the batched kernels share with the kernels they replace.

use super::super::super::sm120::{DEFAULT_ON_HEAD_CHAIN_BATCH, Sm120Switches};
use super::head_chain::{
    E_FINAL_WRITE_ROWS, E_HEAD_NORM_ROWS, E_HEAD_PRE_FINAL_ROWS, HEAD_CHAIN, assets as head_chain_assets,
};
use super::{
    A, AssetSpec, GR_NORM, GR_POST, GrConfig, GrVariant, HeadAddrs, Launch, Rows, arena, entry_declared, from_card,
    plan_final_write, plan_head_mix, rows, sm120, test_geometry, window,
};

const MIXED_BASE: u64 = 0x9999_0000;
const HEAD: HeadAddrs = HeadAddrs { norm: 0xA000, down: 0xB000, up: 0xC000 };

fn batch_card() -> GrConfig {
    sm120(GrVariant::Staged).with_head_chain_batch(true)
}
fn write_launches(cfg: &GrConfig, r: Rows) -> Vec<Launch> {
    let (m, g) = (arena(), test_geometry());
    plan_final_write(&m, &g, cfg, r).unwrap()
}
fn mix_launches(cfg: &GrConfig, rows: usize) -> Vec<Launch> {
    let (m, g) = (arena(), test_geometry());
    plan_head_mix(window(&m, &g, cfg), &HEAD, MIXED_BASE, rows).unwrap()
}
fn entries(l: &[Launch]) -> Vec<&'static str> {
    l.iter().map(|x| x.entry).collect()
}
/// The address argument `k` of a launch.
fn address(l: &Launch, k: usize) -> u64 {
    match l.args[k] {
        A::P(a) => a,
        ref other => panic!("argument {k} is {other:?}, not an address"),
    }
}

#[test]
fn the_switch_is_off_in_every_config_the_card_derives_and_loads_its_asset_only_when_on() {
    assert!(!sm120(GrVariant::Staged).head_chain_batch);
    assert!(!from_card(GrVariant::Staged, (8, 6), 101_376, 49_152).head_chain_batch);
    assert!(batch_card().head_chain_batch && !batch_card().with_head_chain_batch(false).head_chain_batch);
    assert!(head_chain_assets(false).is_empty());
    assert!(std::ptr::eq(head_chain_assets(true)[0], &HEAD_CHAIN));
}

#[test]
fn the_switch_is_off_by_default_follows_its_own_variable_and_no_other_switch_follows_it() {
    const VAR: &str = "LELEKA_SM120_HEAD_CHAIN_BATCH";
    let resolve = |major, minor, pairs: &'static [(&'static str, &'static str)]| {
        Sm120Switches::resolve(major, minor, move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()))
    };
    assert!(!DEFAULT_ON_HEAD_CHAIN_BATCH && !resolve(12, 0, &[]).head_chain_batch);
    assert!(resolve(12, 0, &[(VAR, "1")]).head_chain_batch);
    assert!(!resolve(12, 0, &[(VAR, "0")]).head_chain_batch);
    assert!(!resolve(8, 6, &[(VAR, "1")]).head_chain_batch, "below 12.x the sm_120 PTX is never taken");
    assert!(resolve(12, 0, &[("LELEKA_SM120_PERF", "0"), (VAR, "1")]).head_chain_batch);
    let only = Sm120Switches { head_chain_batch: true, ..Sm120Switches::default() };
    assert_eq!(resolve(12, 0, &[(VAR, "1")]), only);
}

#[test]
fn the_asset_is_sealed_and_exports_the_three_kernels() {
    HEAD_CHAIN.assert_sealed_and_fail_closed();
    assert_eq!(HEAD_CHAIN.entries, &[E_FINAL_WRITE_ROWS, E_HEAD_NORM_ROWS, E_HEAD_PRE_FINAL_ROWS]);
    let ptx = std::str::from_utf8(HEAD_CHAIN.ptx).unwrap();
    assert!(HEAD_CHAIN.entries.iter().all(|e| entry_declared(ptx, e)));
    assert!(ptx.contains(".target sm_120"));
}

#[test]
fn switch_off_is_the_literal_tail_six_launches_a_row() {
    for rows in 1..=8usize {
        let write = write_launches(&sm120(GrVariant::Staged), rows_of(0, rows));
        assert_eq!(entries(&write), vec!["mtp_full_native_write"; rows]);
        let mix = mix_launches(&sm120(GrVariant::Staged), rows);
        assert_eq!(mix.len(), 5 * rows);
        assert!(mix.iter().all(|l| !std::ptr::eq(l.asset, &HEAD_CHAIN)), "rows {rows}");
    }
}

#[test]
fn one_row_keeps_the_literal_launches_with_the_switch_on() {
    let off = (write_launches(&sm120(GrVariant::Staged), rows_of(0, 1)), mix_launches(&sm120(GrVariant::Staged), 1));
    let on = (write_launches(&batch_card(), rows_of(0, 1)), mix_launches(&batch_card(), 1));
    assert_eq!(off, on);
}

#[test]
fn the_residual_write_of_a_group_is_one_launch_with_the_row_as_grid_y() {
    for (begin, end) in [(0, 2), (0, 8), (3, 5), (1, 8)] {
        let l = write_launches(&batch_card(), rows_of(begin, end));
        assert_eq!(l.len(), 1);
        let n = end - begin;
        assert_eq!((l[0].entry, l[0].grid, l[0].block), (E_FINAL_WRITE_ROWS, [40, n as u32, 1], [256, 1, 1]));
        assert!(std::ptr::eq(l[0].asset, &HEAD_CHAIN));
        // the literal launches of the same rows, per row, against the batched base plus the row stride
        let literal = write_launches(&sm120(GrVariant::Staged), rows_of(begin, end));
        for (t, row) in literal.iter().enumerate() {
            for (k, stride) in [(0usize, 40_960u64), (1, 10_240), (2, 16)] {
                assert_eq!(address(row, k), address(&l[0], k) + t as u64 * stride, "rows {begin}..{end} t {t} arg {k}");
            }
            assert_eq!(address(row, 3), address(row, 0), "the literal write is in place");
        }
        let tail = [A::I32(2560), A::I32(4), A::F32(0.25), A::I64(10_240), A::I64(2560), A::I64(4)];
        assert_eq!(l[0].args[3..], tail);
    }
}

#[test]
fn the_head_mix_is_five_launches_whatever_the_window_width() {
    for rows in 2..=8usize {
        let l = mix_launches(&batch_card(), rows);
        let nt = if rows <= 4 { "ELi4EE" } else { "ELi8EE" };
        assert_eq!(l.len(), 5, "rows {rows}");
        assert_eq!((l[0].entry, l[0].grid, l[0].block), (E_HEAD_NORM_ROWS, [4, rows as u32, 1], [1024, 1, 1]));
        assert!(l[1].entry.contains("mmvf_multi_kernelILi256") && l[1].entry.contains(nt), "{}", l[1].entry);
        assert_eq!((l[1].grid, l[1].block), ([320, 1, 1], [256, 1, 1]));
        let silu_grid = [(rows as u32 * 320).div_ceil(256), 1, 1];
        assert_eq!((l[2].entry, l[2].grid, l[2].block), ("mtp_full_down_silu", silu_grid, [256, 1, 1]));
        assert!(l[3].entry.contains("mmvf_multi_kernelILi160") && l[3].entry.contains(nt), "{}", l[3].entry);
        assert_eq!((l[3].grid, l[3].block), ([10_240, 1, 1], [160, 1, 1]));
        assert_eq!((l[4].entry, l[4].grid, l[4].block), (E_HEAD_PRE_FINAL_ROWS, [10, rows as u32, 1], [256, 1, 1]));
    }
}

/// The addresses of the literal launches of row `t` equal the batched base plus `t` strides, stage by stage.
fn assert_row_addresses(k: &[Launch], batch: &[Launch], t: usize) {
    let step = |stride_bytes: u64| t as u64 * stride_bytes;
    // norm: R -> xn, gamma shared
    assert_eq!(address(&k[0], 0), address(&batch[0], 0) + step(40_960));
    assert_eq!(address(&k[0], 1), address(&batch[0], 1));
    assert_eq!(address(&k[0], 2), address(&batch[0], 2) + step(40_960));
    // down gemv: xn -> lo (multi kernel args: x, ldx, w, y, ldy, n_in, n_tok)
    assert_eq!(address(&k[1], 0), address(&batch[1], 0) + step(40_960));
    assert_eq!(address(&k[1], 1), address(&batch[1], 2));
    assert_eq!(address(&k[1], 2), address(&batch[1], 3) + step(1280));
    // down-silu over lo
    assert_eq!(address(&k[2], 0), address(&batch[2], 0) + step(1280));
    // up gemv: lo -> gated (a slot of `parts` each)
    assert_eq!(address(&k[3], 0), address(&batch[3], 0) + step(1280));
    assert_eq!(address(&k[3], 2), address(&batch[3], 3) + step(102_400));
    // pre-final: xn, gated -> mixed
    assert_eq!(address(&k[4], 0), address(&batch[4], 0) + step(40_960));
    assert_eq!(address(&k[4], 1), address(&batch[4], 1) + step(102_400));
    assert_eq!(address(&k[4], 2), address(&batch[4], 2) + step(10_240));
}

#[test]
fn every_row_has_the_addresses_the_literal_chain_gave_it() {
    for rows in 2..=8usize {
        let (literal, batch) = (mix_launches(&sm120(GrVariant::Staged), rows), mix_launches(&batch_card(), rows));
        for t in 0..rows {
            assert_row_addresses(&literal[t * 5..t * 5 + 5], &batch, t);
        }
    }
}

#[test]
fn the_strides_and_extents_are_the_row_pitches_of_the_arena() {
    for rows in 2..=8usize {
        let batch = mix_launches(&batch_card(), rows);
        let n = rows as i32;
        let ints = |l: &Launch| (l.args[1].clone(), l.args[4].clone(), l.args[5].clone(), l.args[6].clone());
        assert_eq!(ints(&batch[1]), (A::I64(10_240), A::I64(320), A::I32(10_240), A::I32(n)));
        assert_eq!(ints(&batch[3]), (A::I64(320), A::I64(25_600), A::I32(320), A::I32(n)));
        assert_eq!(batch[2].args[1..], [A::I32(n * 320), A::F32(0.25)]);
        let pre = [A::I32(2560), A::I32(4), A::F32(0.25), A::I64(10_240), A::I64(25_600), A::I64(2560)];
        assert_eq!(batch[4].args[3..], pre);
        assert_eq!(batch[0].args[3..], [A::I32(2560), A::F32(1e-6), A::I64(10_240), A::I64(10_240)]);
    }
}

#[test]
fn the_head_chain_refuses_what_the_literal_chain_refuses() {
    let (m, g) = (arena(), test_geometry());
    let cfg = batch_card();
    assert!(plan_head_mix(window(&m, &g, &cfg), &HEAD, MIXED_BASE, 9).is_err());
    assert!(plan_head_mix(window(&m, &g, &cfg), &HEAD, MIXED_BASE, 0).is_err());
    let non_native = GrConfig { native_mmvf: false, ..batch_card() };
    assert!(plan_head_mix(window(&m, &g, &non_native), &HEAD, MIXED_BASE, 3).is_err());
    assert!(plan_final_write(&m, &g, &non_native, rows_of(0, 3)).is_err());
    assert!(plan_final_write(&m, &g, &cfg, rows_of(0, 9)).is_err());
}

fn rows_of(begin: usize, end: usize) -> Rows {
    rows(begin, end, 0)
}

// ------------------------------------------------------------------------------------ arithmetic
/// The mnemonics of the floating point, shuffle, barrier and special-function instructions of one entry, in order.
fn float_ops(ptx: &[u8], entry: &str) -> Vec<String> {
    let text = std::str::from_utf8(ptx).unwrap();
    let start = text.find(&format!(".visible .entry {entry}(")).unwrap_or_else(|| panic!("{entry} missing"));
    let body = &text[start..];
    let body = &body[..body.find("\n}\n").unwrap()];
    let kinds = [".f32", "shfl", "bar.sync", "ex2", "rcp", "rsqrt", "sqrt"];
    let is_float = |op: &str| kinds.iter().any(|k| op.contains(k));
    let mut ops = Vec::new();
    for line in body.lines().map(str::trim) {
        let mut words = line.split_whitespace();
        let mut op = words.next().unwrap_or("");
        if op.starts_with('@') {
            op = words.next().unwrap_or("");
        }
        if !op.is_empty() && !op.starts_with(['.', '$', '/']) && is_float(op) {
            ops.push(op.to_string());
        }
    }
    ops
}

/// The three kernels run the floating point instructions of the kernels they batch, in the same order (the norm and
/// the residual write instruction for instruction; the pre-final mix per loop iteration, whose unrolling differs
/// between two compilations of the same source).
#[test]
fn the_batched_kernels_use_the_arithmetic_of_the_kernels_they_batch() {
    let ops = |a: &AssetSpec, e: &str| float_ops(a.ptx, e);
    assert_eq!(ops(&HEAD_CHAIN, E_FINAL_WRITE_ROWS), ops(&GR_POST, "mtp_full_native_write"));
    assert_eq!(ops(&HEAD_CHAIN, E_HEAD_NORM_ROWS), ops(&GR_NORM, "mtp_full_gr_norm"));
    let (new, old) = (ops(&HEAD_CHAIN, E_HEAD_PRE_FINAL_ROWS), ops(&GR_POST, "mtp_full_pre_final"));
    let iteration = |v: &[String]| v[..v.iter().position(|o| o == "selp.f32").unwrap() + 1].to_vec();
    assert_eq!(iteration(&new), iteration(&old));
    assert_eq!(new.last(), old.last());
    let distinct = |v: &[String]| v.iter().cloned().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(distinct(&new), distinct(&old));
    // the fast-math lowering of the originals, not the precise one
    for op in ["ex2.approx.ftz.f32", "rcp.approx.ftz.f32", "fma.rn.ftz.f32"] {
        assert!(new.iter().any(|o| o == op), "{op}");
    }
    assert!(ops(&HEAD_CHAIN, E_HEAD_NORM_ROWS).iter().any(|o| o.starts_with("rsqrt.approx")));
}
