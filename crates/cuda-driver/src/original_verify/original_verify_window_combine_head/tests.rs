//! Unit tests of `original_verify_window_combine_head.rs`: the switches resolve per variable, the asset is sealed, the
//! PTX has the arithmetic shape of the kernel it replaces, and the planned launches bind the Original cells.

use super::super::kernels::{ArenaMap, LayoutMap, test_geometry};
use super::*;

const BASE: u64 = 0x7000_0000_0000;

fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
}
fn arena() -> LayoutMap {
    LayoutMap::new(BASE, test_geometry())
}
fn site(begin: usize, end: usize, batched: bool) -> CombineSite {
    CombineSite { rows: Rows { begin, end, group: 0 }, batched, native_combine: true, source: "parts" }
}
fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
    BASE + (m.layout.span(name).unwrap().offset + offset) as u64
}
fn plan(m: &LayoutMap, site: CombineSite) -> Option<Vec<Launch>> {
    plan_combine_vec4(m, &test_geometry(), site).unwrap()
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
fn both_switches_are_off_by_default_and_follow_their_own_variables() {
    let on = |maj, min, e| CombineHeadKernels::from_switches(&Sm120Switches::resolve(maj, min, e));
    assert_eq!(on(12, 0, env(&[])), CombineHeadKernels::default());
    assert_eq!(on(12, 0, env(&[("LELEKA_SM120_PERF", "1")])), CombineHeadKernels::default());
    let vec4 = on(12, 0, env(&[("LELEKA_SM120_COMBINE_VEC4", "1")]));
    assert_eq!(vec4, CombineHeadKernels { combine_vec4: true, head_mix_multi: false });
    let head = on(12, 0, env(&[("LELEKA_SM120_HEAD_MIX_MULTI", "1")]));
    assert_eq!(head, CombineHeadKernels { combine_vec4: false, head_mix_multi: true });
    // an explicit off wins, a card below 12.x never takes either, and neither is a side-stream part
    assert_eq!(on(12, 0, env(&[("LELEKA_SM120_COMBINE_VEC4", "0")])), CombineHeadKernels::default());
    const BOTH: [(&str, &str); 2] = [("LELEKA_SM120_COMBINE_VEC4", "1"), ("LELEKA_SM120_HEAD_MIX_MULTI", "1")];
    assert_eq!(on(8, 6, env(&BOTH)), CombineHeadKernels::default());
    let both = Sm120Switches::resolve(12, 0, env(&BOTH));
    assert!(both.combine_vec4 && both.head_mix_multi && !both.side_branches().any());
    // no other switch follows them
    assert_eq!(Sm120Switches { combine_vec4: false, head_mix_multi: false, ..both }, Sm120Switches::default());
}

#[test]
fn only_the_vector_combine_needs_an_asset() {
    assert!(CombineHeadKernels::default().assets().is_empty());
    assert!(CombineHeadKernels { combine_vec4: false, head_mix_multi: true }.assets().is_empty());
    let assets = CombineHeadKernels { combine_vec4: true, head_mix_multi: false }.assets();
    assert_eq!(assets.len(), 1);
    assert!(std::ptr::eq(assets[0], &COMBINE_VEC4));
}

#[test]
fn the_vector_combine_asset_is_sealed_and_exports_its_entry() {
    COMBINE_VEC4.assert_sealed_and_fail_closed();
    assert_eq!(COMBINE_VEC4.entries, [E_COMBINE_VEC4]);
}

/// The Original column is `p0 * w0` rounded, nine fused multiply-adds in expert order, one add of the shared row
/// (mtp_original_full_combine.ptx, entry mtp_full_combine); the vector kernel is that, four columns at a time.
#[test]
fn the_vector_kernel_has_the_arithmetic_shape_of_the_scalar_one() {
    let original = std::str::from_utf8(super::super::moe::COMBINE.ptx).unwrap();
    let scalar = entry_text(original, "mtp_full_combine");
    assert_eq!((count(scalar, "mul.f32"), count(scalar, "add.f32")), (1, 1));
    assert!(count(scalar, "fma.rn.f32") >= 9, "the sealed scalar kernel fuses every product after the first");
    assert!(!scalar.contains(".ftz") && !scalar.contains("approx") && !scalar.contains("add.rn.f32"));
    let text = std::str::from_utf8(COMBINE_VEC4.ptx).unwrap();
    let vector = entry_text(text, E_COMBINE_VEC4);
    // four columns: four rounded first products, 9 x 4 fused multiply-adds, four adds of the shared row
    assert_eq!((count(vector, "mul.f32"), count(vector, "fma.rn.f32"), count(vector, "add.f32")), (4, 36, 4));
    assert!(!vector.contains(".ftz") && !vector.contains("approx") && !vector.contains("div."));
    // float4 loads of the ten parts rows and of the shared row, one float4 store
    assert_eq!(vector.matches("ld.global.nc.v4.b32").count(), 11);
    assert_eq!(vector.matches("st.global.v4.b32").count(), 1);
    // 36 distinct fused results: four independent chains of nine
    let results: std::collections::HashSet<&str> = vector
        .lines()
        .filter(|l| l.trim_start().starts_with("fma.rn.f32"))
        .map(|l| l.split_whitespace().nth(1).unwrap().trim_end_matches(','))
        .collect();
    assert_eq!(results.len(), 36);
}

#[test]
fn a_batched_group_is_one_launch_with_the_token_on_grid_y() {
    let m = arena();
    let launches = plan(&m, site(0, 4, true)).unwrap();
    assert_eq!(launches.len(), 1);
    let l = &launches[0];
    assert_eq!((l.entry, l.grid, l.block, l.shared), (E_COMBINE_VEC4, [5, 4, 1], [128, 1, 1], 0));
    let (parts, w) = (at(&m, "parts", 0), at(&m, "w", 0));
    let (shared, bo) = (at(&m, "shared", 0), at(&m, "bo", 0));
    assert_eq!(l.args, vec![A::P(parts), A::P(w), A::P(shared), A::P(bo), A::I64(640)]);
}

#[test]
fn a_resident_only_window_combines_from_hit_out() {
    let m = arena();
    let l = &plan(&m, CombineSite { source: "hit_out", ..site(2, 5, true) }).unwrap()[0];
    assert_eq!(l.args[0], A::P(at(&m, "hit_out", 2 * 10 * 2560 * 4)));
    assert_eq!(l.args[1], A::P(at(&m, "w", 2 * 10 * 4)));
}

#[test]
fn the_vector_combine_takes_the_routed_experts_of_the_image_the_active_set_loads() {
    let m = arena();
    // the Flash-Next window (top-10) under the q4_lite image (compiled for top-8): the scalar launches run
    let q4 = crate::arch_ptx::with_thread_kernel_set(&leleka_model_profile::QWEN4_35B, || plan(&m, site(0, 4, true)));
    assert!(q4.is_none());
    assert!(plan(&m, site(0, 4, true)).is_some());
}

#[test]
fn a_group_that_starts_late_binds_its_own_rows() {
    let m = arena();
    let l = &plan(&m, site(2, 5, true)).unwrap()[0];
    assert_eq!(l.grid, [5, 3, 1]);
    let args = vec![
        A::P(at(&m, "parts", 2 * 10 * 2560 * 4)),
        A::P(at(&m, "w", 2 * 10 * 4)),
        A::P(at(&m, "shared", 2 * 2560 * 4)),
        A::P(at(&m, "bo", 2 * 2560 * 4)),
        A::I64(640),
    ];
    assert_eq!(l.args, args);
}

#[test]
fn rows_not_batched_get_one_launch_each() {
    let m = arena();
    let launches = plan(&m, site(1, 4, false)).unwrap();
    assert_eq!(launches.len(), 3);
    for (i, l) in launches.iter().enumerate() {
        assert_eq!((l.grid, l.block), ([5, 1, 1], [128, 1, 1]));
        assert_eq!(l.args[3], A::P(at(&m, "bo", (1 + i) * 2560 * 4)));
    }
}

#[test]
fn what_does_not_fit_the_vector_kernel_keeps_the_scalar_launches() {
    let m = arena();
    let not_native = CombineSite { native_combine: false, ..site(0, 4, true) };
    assert!(plan(&m, not_native).is_none(), "the legacy double-precision combine is another kernel");
    let mut eight = test_geometry();
    eight.k = 8;
    assert!(plan_combine_vec4(&m, &eight, site(0, 4, true)).unwrap().is_none());
    let mut odd = test_geometry();
    odd.n = 2562;
    assert!(plan_combine_vec4(&m, &odd, site(0, 1, false)).unwrap().is_none());
    assert!(plan_combine_vec4(&Skewed(&m, 4), &test_geometry(), site(0, 4, true)).unwrap().is_none());
    assert!(plan_combine_vec4(&Skewed(&m, 16), &test_geometry(), site(0, 4, true)).unwrap().is_some());
}

#[test]
fn the_row_ranges_the_scalar_planner_refuses_are_refused() {
    let m = arena();
    let g = test_geometry();
    let wrong_group = CombineSite { rows: Rows { begin: 0, end: 2, group: 2 }, ..site(0, 2, true) };
    for bad in [site(2, 2, false), site(0, 9, true), site(3, 4, true), wrong_group] {
        assert!(plan_combine_vec4(&m, &g, bad).is_err(), "{bad:?}");
    }
}
