//! Unit tests of `hits_combine.rs` and `plan_hits_combine.rs`: the asset is sealed and only loaded with the switch, the
//! PTX has the arithmetic shape of the two launches it replaces, the planned launch binds the Original cells, and a
//! host model of the kernel gives the bytes of `add_hits` followed by the combine (the GPU comparison is
//! `tools/decode-sm120/sm120_probe_hits.cpp`).

use super::*;
use crate::original_verify::kernels::{ArenaMap, LayoutMap, test_geometry};
use crate::original_verify::moe;

const BASE: u64 = 0x7000_0000_0000;
const HIT_ROWS: u64 = 0x1000;
const HIT_COUNT: u64 = 0x2000;

fn arena() -> LayoutMap {
    LayoutMap::new(BASE, test_geometry())
}
fn site(begin: usize, end: usize) -> HitsCombineSite {
    HitsCombineSite {
        rows: Rows { begin, end, group: 0 },
        native_combine: true,
        hit_rows: HIT_ROWS,
        hit_count: HIT_COUNT,
    }
}
fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
    BASE + (m.layout.span(name).unwrap().offset + offset) as u64
}
fn plan(m: &impl ArenaMap, site: HitsCombineSite) -> Option<Launch> {
    plan_hits_combine(m, &test_geometry(), site).unwrap()
}
/// An arena that shifts every span by a number of bytes (an unaligned allocation).
struct Skewed<'a>(&'a LayoutMap, u64);
impl ArenaMap for Skewed<'_> {
    fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        self.0.span(name, offset, bytes).map(|a| a + self.1)
    }
}
/// The text of one `.entry` of a PTX file (up to the next `.entry` or the end).
fn entry_text<'a>(ptx: &'a str, entry: &str) -> &'a str {
    let from = ptx.find(&format!(".entry {entry}(")).unwrap_or_else(|| panic!("{entry} missing"));
    let rest = &ptx[from + 1..];
    let to = rest.find(".entry ").map_or(ptx.len(), |i| from + 1 + i);
    &ptx[from..to]
}
fn count(text: &str, op: &str) -> usize {
    text.lines().filter(|l| l.trim_start().split_whitespace().next() == Some(op)).count()
}

#[test]
fn the_asset_is_loaded_only_with_the_switch() {
    assert!(assets(ffn::FfnSwitches::NONE).is_empty());
    let others = ffn::FfnSwitches { down_sub16: true, hits_in_combine: false, wait_m_rows: true };
    assert!(assets(others).is_empty());
    let on = assets(ffn::FfnSwitches { hits_in_combine: true, ..ffn::FfnSwitches::NONE });
    assert_eq!(on.len(), 1);
    assert!(std::ptr::eq(on[0], &HITS_COMBINE));
}

#[test]
fn the_folded_combine_asset_is_sealed_and_exports_its_entry() {
    HITS_COMBINE.assert_sealed_and_fail_closed();
    assert_eq!(HITS_COMBINE.entries, [E_COMBINE_HITS]);
}

/// `add_hits_kernel` is one rounded `add.f32` of `part + hit` (no fused multiply-add, no flush to zero); the folded
/// kernel adds the hit rows with `add.f32` in front of the multiply-add chain of `leleka_verify_combine_k10_vec4`.
#[test]
fn the_folded_kernel_has_the_arithmetic_shape_of_the_two_launches_it_replaces() {
    let s2 = std::str::from_utf8(moe::S2_HITS.ptx).unwrap();
    let add_hits = entry_text(s2, moe::S2_HITS.entries[0]);
    assert_eq!((count(add_hits, "add.f32"), count(add_hits, "fma.rn.f32"), count(add_hits, "mul.f32")), (1, 0, 0));
    assert!(!add_hits.contains(".ftz") && !add_hits.contains("approx"));
    let text = std::str::from_utf8(HITS_COMBINE.ptx).unwrap();
    let folded = entry_text(text, E_COMBINE_HITS);
    // four columns: four rounded first products, 9 x 4 fused multiply-adds, 10 x 4 hit adds, four shared adds
    assert_eq!((count(folded, "mul.f32"), count(folded, "fma.rn.f32"), count(folded, "add.f32")), (4, 36, 44));
    assert!(!folded.contains(".ftz") && !folded.contains("approx") && !folded.contains("div."));
    // the hit mask: an atomic or in shared memory between two barriers; float4 loads of ten parts rows, ten hit
    // rows and the shared row, one float4 store of the output
    assert_eq!((count(folded, "atom.shared.or.b32"), count(folded, "bar.sync")), (1, 2));
    assert_eq!(folded.matches("ld.global.nc.v4.b32").count(), 21);
    assert_eq!(folded.matches("st.global.v4.b32").count(), 1);
}

#[test]
fn a_group_is_one_launch_with_the_token_on_grid_y() {
    let m = arena();
    let l = plan(&m, site(0, 4)).unwrap();
    assert_eq!((l.entry, l.grid, l.block, l.shared), (E_COMBINE_HITS, [5, 4, 1], [128, 1, 1], 0));
    let (parts, hits) = (at(&m, "parts", 0), at(&m, "hit_out", 0));
    let (w, shared, bo) = (at(&m, "w", 0), at(&m, "shared", 0), at(&m, "bo", 0));
    let args =
        vec![A::P(parts), A::P(hits), A::P(HIT_ROWS), A::P(HIT_COUNT), A::P(w), A::P(shared), A::P(bo), A::I64(640)];
    assert_eq!(l.args, args);
    assert_eq!(plan(&m, site(0, 1)).unwrap().grid, [5, 1, 1], "a single row is one launch of one token");
}

#[test]
fn a_group_that_starts_late_binds_its_own_rows() {
    let m = arena();
    let l = plan(&m, site(2, 5)).unwrap();
    assert_eq!(l.grid, [5, 3, 1]);
    let row = 2 * 10 * 2560 * 4;
    let args = vec![
        A::P(at(&m, "parts", row)),
        A::P(at(&m, "hit_out", row)),
        A::P(HIT_ROWS),
        A::P(HIT_COUNT),
        A::P(at(&m, "w", 2 * 10 * 4)),
        A::P(at(&m, "shared", 2 * 2560 * 4)),
        A::P(at(&m, "bo", 2 * 2560 * 4)),
        A::I64(640),
    ];
    assert_eq!(l.args, args);
}

#[test]
fn what_does_not_fit_the_vector_kernel_keeps_add_hits_and_the_scalar_combine() {
    let m = arena();
    let not_native = HitsCombineSite { native_combine: false, ..site(0, 4) };
    assert!(plan(&m, not_native).is_none(), "the legacy double-precision combine is another kernel");
    let mut eight = test_geometry();
    eight.k = 8;
    assert!(plan_hits_combine(&m, &eight, site(0, 4)).unwrap().is_none());
    let mut odd = test_geometry();
    odd.n = 2562;
    assert!(plan_hits_combine(&m, &odd, site(0, 1)).unwrap().is_none());
    assert!(plan(&Skewed(&m, 4), site(0, 4)).is_none());
    assert!(plan(&Skewed(&m, 16), site(0, 4)).is_some());
}

#[test]
fn the_row_ranges_the_scalar_planners_refuse_are_refused() {
    let m = arena();
    let wrong_group = HitsCombineSite { rows: Rows { begin: 0, end: 2, group: 2 }, ..site(0, 2) };
    for bad in [site(2, 2), site(0, 9), site(4, 3), wrong_group] {
        assert_eq!(plan_hits_combine(&m, &test_geometry(), bad).unwrap_err(), Error::InvalidQwenShape);
    }
}
// ---- a host model of the kernel: the bytes of `add_hits` followed by the combine, element by element

const COLUMNS: usize = 4;
const EXPERTS: usize = 10;
type Rows10 = [[f32; COLUMNS]; EXPERTS];

/// `add_hits_kernel`: `parts[row] += hit_out[row]` in place for every listed row.
fn add_hits_in_place(parts: &mut Rows10, hit_out: &Rows10, list: &[i32]) {
    for &row in list {
        for c in 0..COLUMNS {
            parts[row as usize][c] += hit_out[row as usize][c];
        }
    }
}

/// The kernel's reading of the parts of token 0: a mask of the listed experts, `part + hit` for those in registers,
/// the part itself for every other expert, nothing written back.
fn parts_with_hits(parts: &Rows10, hit_out: &Rows10, list: &[i32]) -> Rows10 {
    let mask = list.iter().filter(|&&r| r >= 0 && r / 10 == 0).fold(0u32, |m, &r| m | 1 << (r % 10));
    let mut seen = *parts;
    for e in (0..EXPERTS).filter(|e| (mask >> e) & 1 == 1) {
        for c in 0..COLUMNS {
            seen[e][c] = parts[e][c] + hit_out[e][c];
        }
    }
    seen
}

/// The combine of one token: the first product rounded, nine fused multiply-adds in expert order, the shared add.
fn combine(parts: &Rows10, w: &[f32], shared: f32) -> Vec<f32> {
    (0..COLUMNS)
        .map(|c| {
            let sum = (1..EXPERTS).fold(parts[0][c] * w[0], |sum, e| parts[e][c].mul_add(w[e], sum));
            sum + shared
        })
        .collect()
}

fn same_bits(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// The same pseudo-random sequence of awkward values on every run.
struct Picker(u32);
impl Picker {
    const VALUES: [f32; 9] = [0.0, -0.0, 1e-40, -1e-40, 1.5, -2.25, 3e30, f32::INFINITY, -7.0e-3];
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        Self::VALUES[(self.0 >> 16) as usize % Self::VALUES.len()]
    }
    fn rows(&mut self) -> Rows10 {
        let mut rows = [[0.0f32; COLUMNS]; EXPERTS];
        rows.iter_mut().flatten().for_each(|v| *v = self.next());
        rows
    }
}

#[test]
fn the_model_of_the_kernel_gives_the_bytes_of_add_hits_and_the_combine() {
    let mut picker = Picker(12345);
    for case in 0..200 {
        let (mut parts, hits) = (picker.rows(), picker.rows());
        let list: Vec<i32> = (0..EXPERTS as i32).filter(|e| (case + e) % 3 == 0).collect();
        if case % 2 == 0 {
            // the CPU leg zeroes the listed rows (+0.0) before the hit is added
            list.iter().for_each(|&r| parts[r as usize] = [0.0; COLUMNS]);
        }
        let folded = parts_with_hits(&parts, &hits, &list);
        let mut old = parts;
        add_hits_in_place(&mut old, &hits, &list);
        for (a, b) in old.iter().flatten().zip(folded.iter().flatten()) {
            assert!(same_bits(*a, *b), "case {case}: part {a:e} vs {b:e}");
        }
        let w: Vec<f32> = (0..EXPERTS).map(|_| picker.next()).collect();
        let shared = picker.next();
        for (a, b) in combine(&old, &w, shared).iter().zip(combine(&folded, &w, shared)) {
            assert!(same_bits(*a, b), "case {case}: combine {a:e} vs {b:e}");
        }
    }
}

#[test]
fn signed_zeros_follow_the_add_of_add_hits_and_an_unlisted_row_is_not_touched() {
    let (mut parts, mut hits) = ([[0.0f32; COLUMNS]; EXPERTS], [[0.0f32; COLUMNS]; EXPERTS]);
    hits[3] = [-0.0; COLUMNS]; // listed, zeroed part: +0.0 + -0.0 = +0.0
    parts[5] = [-0.0; COLUMNS];
    hits[5] = [-0.0; COLUMNS]; // listed, part -0.0: -0.0 + -0.0 = -0.0
    parts[7] = [-0.0; COLUMNS]; // not listed: adding +0.0 would turn it into +0.0, so it stays -0.0
    let seen = parts_with_hits(&parts, &hits, &[3, 5]);
    assert_eq!(seen[3].map(f32::to_bits), [0.0f32.to_bits(); COLUMNS]);
    assert_eq!(seen[5].map(f32::to_bits), [(-0.0f32).to_bits(); COLUMNS]);
    assert_eq!(seen[7].map(f32::to_bits), [(-0.0f32).to_bits(); COLUMNS]);
    // a hit list entry of another token or a negative entry marks nothing of token 0
    assert_eq!(parts_with_hits(&parts, &hits, &[13, -1]), parts);
}
