use super::*;
use crate::original_verify::sm120::{DEFAULT_ON_FUSED_GDN, DEFAULT_ON_GDN_AB_UNROLL};

const FUSED_PTX: &str = include_str!("../../sm120_gdn_fused.ptx");
const FUSED_CU: &str = include_str!("../../sm120_gdn_fused.cu");
const ORIGINAL_PTX: &str = include_str!("../../original_verify.ptx");
const CHAIN_PTX: &str = include_str!("../../chain_window.ptx");

fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
}
fn policy(major: i32, minor: i32, pairs: &'static [(&'static str, &'static str)]) -> GdnFusedPolicy {
    GdnFusedPolicy::from_switches(&Sm120Switches::resolve(major, minor, env(pairs)))
}

#[test]
fn both_switches_are_off_by_default() {
    const { assert!(!DEFAULT_ON_FUSED_GDN && !DEFAULT_ON_GDN_AB_UNROLL) };
    assert_eq!(policy(12, 0, &[]), GdnFusedPolicy::default());
    assert_eq!(policy(12, 0, &[("LELEKA_SM120_PERF", "0")]), GdnFusedPolicy::default());
    assert!(policy(12, 0, &[]).assets().is_empty());
}

#[test]
fn each_variable_turns_on_its_own_switch_and_nothing_else() {
    let fused = policy(12, 0, &[("LELEKA_SM120_FUSED_GDN", "1")]);
    assert_eq!(fused, GdnFusedPolicy { fused_step: true, ab_unroll: false });
    let unroll = policy(12, 0, &[("LELEKA_SM120_GDN_AB_UNROLL", "on")]);
    assert_eq!(unroll, GdnFusedPolicy { fused_step: false, ab_unroll: true });
    let both = policy(12, 1, &[("LELEKA_SM120_FUSED_GDN", "1"), ("LELEKA_SM120_GDN_AB_UNROLL", "1")]);
    assert_eq!(both, GdnFusedPolicy { fused_step: true, ab_unroll: true });
    assert!(!policy(12, 0, &[("LELEKA_SM120_FUSED_GDN", "0")]).fused_step);
    for p in [fused, unroll, both] {
        assert_eq!(p.assets().len(), 1);
        assert!(std::ptr::eq(p.assets()[0], &GDN_FUSED));
    }
}

#[test]
fn a_card_below_compute_capability_12_never_takes_a_switch() {
    let on = &[("LELEKA_SM120_FUSED_GDN", "1"), ("LELEKA_SM120_GDN_AB_UNROLL", "1")];
    assert_eq!(policy(8, 6, on), GdnFusedPolicy::default());
    assert_eq!(policy(9, 0, on), GdnFusedPolicy::default());
}

#[test]
fn the_asset_is_sealed_and_exports_every_entry() {
    GDN_FUSED.assert_sealed_and_fail_closed();
    assert_eq!(GDN_FUSED.entries.len(), 1 + E_AB_UNROLLED.len());
    assert!(GDN_FUSED.has_entry(E_FUSED_STEP));
}

#[test]
fn a_default_layer_records_the_original_three_kernels() {
    let off = GdnFusedPolicy::default();
    let stages = off.stages(false);
    let original = GdnStep::Original;
    assert_eq!(stages, GdnStages { conv: original, alpha_beta: original, recurrence: original });
    assert_eq!(stages.launches(), 3);
    // side-stream branch: the gates are another stream's launch, three kernels in all
    let side = off.stages(true);
    assert_eq!(side.alpha_beta, GdnStep::Skip);
    assert_eq!(side.launches() + 1, 3);
}

#[test]
fn the_fused_switch_records_one_launch_per_layer() {
    let on = GdnFusedPolicy { fused_step: true, ab_unroll: false };
    let stages = on.stages(false);
    assert_eq!(stages.conv, GdnStep::Skip);
    assert_eq!(stages.alpha_beta, GdnStep::Skip);
    assert_eq!(stages.recurrence, GdnStep::Fused(GateSource::InKernel));
    assert_eq!(stages.launches(), 1);
    // 36 layers: 108 launches against 36
    assert_eq!(36 * GdnFusedPolicy::default().stages(false).launches(), 108);
    assert_eq!(36 * stages.launches(), 36);
}

#[test]
fn with_the_side_branch_only_the_conv_is_fused() {
    let on = GdnFusedPolicy { fused_step: true, ab_unroll: false };
    let side = on.stages(true);
    assert_eq!(side.recurrence, GdnStep::Fused(GateSource::Joined));
    assert_eq!((side.conv, side.alpha_beta), (GdnStep::Skip, GdnStep::Skip));
    // the fused launch and the gates on side stream 0: two launches against the side branch's three
    assert_eq!(side.launches() + 1, 2);
    assert_eq!(GdnFusedPolicy::default().stages(true).launches() + 1, 3);
}

#[test]
fn the_unrolled_gates_replace_only_the_ab_kernel() {
    let on = GdnFusedPolicy { fused_step: false, ab_unroll: true };
    let stages = on.stages(false);
    assert_eq!(stages.alpha_beta, GdnStep::AbUnrolled);
    assert_eq!((stages.conv, stages.recurrence), (GdnStep::Original, GdnStep::Original));
    assert_eq!(stages.launches(), 3);
    // the side branch still issues the gates, as the unrolled kernel
    assert_eq!(on.stages(true).alpha_beta, GdnStep::Skip);
    assert_eq!(on.separate_ab(), GdnStep::AbUnrolled);
    assert_eq!(GdnFusedPolicy::default().separate_ab(), GdnStep::Original);
    // fused + unroll: the gates are inside the fused launch, the unrolled kernel is only for the side branch
    let both = GdnFusedPolicy { fused_step: true, ab_unroll: true };
    assert_eq!(both.stages(false).launches(), 1);
    assert_eq!(both.separate_ab(), GdnStep::AbUnrolled);
}

fn step(begin: usize, end: usize, gates: GdnGateOperands) -> FusedGdnStep {
    FusedGdnStep {
        buffers: FusedGdnBuffers {
            state: 0x100,
            hist: 0x200,
            qkv: 0x300,
            conv_w: 0x400,
            h: 0x500,
            gate: 0x600,
            beta: 0x700,
            z: 0x800,
            gamma: 0x900,
            y: 0xa00,
        },
        gates,
        rows: RowSpan { begin, end },
        eps: 1e-6,
    }
}
#[rustfmt::skip]
const KERNEL_ARGUMENT_MEMBERS: [&str; 18] = [
    "state", "hist", "qkv", "conv_w", "h", "gate", "beta", "z", "gamma", "y",
    "ab_x", "ab_alpha_w", "ab_beta_w", "ab_dt", "ab_a", "eps_bits", "t_begin", "t_end",
];
const GATES: GdnGateOperands = GdnGateOperands { x: 0xb00, alpha_w: 0xc00, beta_w: 0xd00, dt: 0xe00, a: 0xf00 };

#[test]
fn the_fused_launch_is_one_block_per_value_head_like_the_originals_step() {
    let launch = step(0, 4, GATES).launch().unwrap();
    assert_eq!((launch.grid, launch.block, launch.shared), ([48, 1, 1], [128, 4, 1], 0));
    assert_eq!(launch.entry, E_FUSED_STEP);
    assert!(std::ptr::eq(launch.asset, &GDN_FUSED));
    assert_eq!(launch.args.len(), 1);
}

#[test]
fn the_argument_words_follow_the_struct_of_the_kernel_source() {
    let words = step(2, 5, GATES).words();
    assert_eq!(
        words,
        vec![0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800, 0x900, 0xa00, 0xb00, 0xc00, 0xd00, 0xe00, 0xf00]
            .into_iter()
            .chain([u64::from(1e-6f32.to_bits()), 2, 5])
            .collect::<Vec<u64>>()
    );
    let (_, body) = FUSED_CU.split_once("struct FusedGdnArgs {").expect("struct in the source");
    let body = body.split_once("};").expect("end of the struct").0;
    let members: Vec<&str> = body
        .lines()
        .filter_map(|l| l.trim().strip_prefix("uint64_t "))
        .map(|l| l.split(';').next().unwrap().trim())
        .collect();
    assert_eq!(members, KERNEL_ARGUMENT_MEMBERS);
    assert_eq!(members.len(), words.len());
}

#[test]
fn the_fused_launch_writes_what_the_three_kernels_write() {
    // conv -> h, ab -> gate and beta, step -> y: the fused launch is given exactly these four (state and history are
    // read only: the window never writes them), and a joined launch carries no activation row, so it computes no gate
    let words = step(0, 3, GATES).words();
    assert_eq!([words[4], words[5], words[6], words[9]], [0x500, 0x600, 0x700, 0xa00]);
    assert_ne!(words[10], 0);
    let joined = step(0, 3, GdnGateOperands::JOINED).words();
    assert_eq!(joined[10..15], [0; 5]);
    assert_eq!(joined[..10], words[..10]);
}

#[test]
fn the_fused_launch_refuses_empty_and_oversized_row_ranges() {
    assert!(step(0, 8, GATES).launch().is_ok());
    assert!(step(7, 8, GATES).launch().is_ok());
    assert_eq!(step(3, 3, GATES).launch().unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(step(0, 9, GATES).launch().unwrap_err(), Error::InvalidQwenShape);
}

#[test]
fn the_unrolled_entry_follows_the_token_count_like_upstream() {
    for rows in 1..=6 {
        assert_eq!(AbUnrolledStep::entry(rows).unwrap(), format!("leleka_gdn_ab_unrolled_t{rows}"));
    }
    assert_eq!(AbUnrolledStep::entry(7).unwrap(), "leleka_gdn_ab_unrolled_t8");
    assert_eq!(AbUnrolledStep::entry(8).unwrap(), "leleka_gdn_ab_unrolled_t8");
    assert!(AbUnrolledStep::entry(0).is_err() && AbUnrolledStep::entry(9).is_err());
}

#[test]
fn the_unrolled_launch_takes_the_arguments_of_the_original_ab_kernel() {
    let unrolled = AbUnrolledStep { gates: GATES, gate: 0x1100, beta: 0x1200, rows: 4 };
    let launch = unrolled.launch().unwrap();
    // verify_gdn_ab_multi_kernel(x, wa, wb, dt, ssm_a, gate, beta, n = 2560, h_v = 48, T)
    assert_eq!(
        launch.args,
        vec![
            A::P(0xb00),
            A::P(0xc00),
            A::P(0xd00),
            A::P(0xe00),
            A::P(0xf00),
            A::P(0x1100),
            A::P(0x1200),
            A::I32(2560),
            A::I32(48),
            A::I32(4)
        ]
    );
    assert_eq!((launch.grid, launch.block), ([96, 1, 1], [32, 1, 1]));
    assert!(AbUnrolledStep { rows: 0, ..unrolled }.launch().is_err());
}

// ---- the sealed PTX against the Original's: same operations in the same order (CPU-side, no GPU) ----

/// The body of the `.entry` whose name is exactly `name`.
fn entry_body<'t>(ptx: &'t str, name: &str) -> &'t str {
    let start = ptx.find(&format!(".entry {name}(")).unwrap_or_else(|| panic!("no entry {name}"));
    let end = ptx[start..].find("\n}\n").map_or(ptx.len(), |e| start + e);
    &ptx[start..end]
}

/// Float arithmetic, shuffles and barriers of an entry, in program order (loads, stores, moves and address
/// arithmetic differ between a fused and a split producer).
fn numeric_sequence(body: &str) -> Vec<String> {
    let numeric = |op: &str| {
        let float = ["add", "sub", "mul", "fma", "div", "rcp", "rsqrt", "ex2"].iter().any(|p| op.starts_with(p));
        (float && op.contains(".f32")) || op.starts_with("shfl.") || op.starts_with("bar.sync")
    };
    body.lines()
        .map(str::trim)
        .map(|l| if l.starts_with('@') { l.split_once(' ').map_or("", |(_, rest)| rest.trim()) } else { l })
        .filter_map(|l| l.split_whitespace().next())
        .map(|op| op.trim_end_matches(';'))
        .filter(|op| numeric(op))
        .map(str::to_owned)
        .collect()
}

fn ops(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}
fn contains_run(hay: &[String], needle: &[String]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}
fn distinct(seq: &[String]) -> std::collections::BTreeSet<&str> {
    seq.iter().map(String::as_str).collect()
}

#[test]
fn the_fused_conv_is_the_originals_conv_instruction_for_instruction() {
    let original = numeric_sequence(entry_body(ORIGINAL_PTX, "verify_gdn_conv_l2_multi_kernel"));
    let fused = numeric_sequence(entry_body(FUSED_PTX, E_FUSED_STEP));
    // mul + 3 fma (the four taps), silu by div.rn, y * y, five butterfly adds, the barrier, the L2 sum, rsqrt, scale
    assert_eq!(original.len(), 26, "{original:?}");
    assert!(contains_run(&fused, &original), "the conv of the Original is not a run of the fused kernel");
}

#[test]
fn the_fused_step_keeps_the_originals_unfused_delta_and_its_output_tail() {
    let original = numeric_sequence(entry_body(ORIGINAL_PTX, "verify_gdn_step_norm_multi_kernel"));
    let fused = numeric_sequence(entry_body(FUSED_PTX, E_FUSED_STEP));
    // kv_col (three adds), then delta = beta * (v - g * kv): mul, sub, mul and no fma (ptxas contracts a plain
    // mul + sub into one FFMA at load time, in the Original and in this kernel alike)
    let delta = ops(&["add.f32", "add.f32", "add.f32", "mul.f32", "sub.f32", "mul.f32"]);
    assert!(contains_run(&original, &delta) && contains_run(&fused, &delta));
    // oc = sum * rsqrt(128) (evaluated at run time), the five butterfly adds, ss/128 + eps as one fma, rsqrt, three
    // multiplies, the sigmoid by rcp.rn
    #[rustfmt::skip]
    let tail = ops(&[
        "add.f32", "add.f32", "add.f32", "rsqrt.approx.f32", "mul.f32", "mul.f32",
        "shfl.sync.bfly.b32", "add.f32", "shfl.sync.bfly.b32", "add.f32", "shfl.sync.bfly.b32", "add.f32",
        "shfl.sync.bfly.b32", "add.f32", "shfl.sync.bfly.b32", "add.f32", "bar.sync",
        "add.f32", "add.f32", "add.f32", "fma.rn.f32", "rsqrt.approx.f32", "mul.f32", "mul.f32", "mul.f32",
        "ex2.approx.f32", "add.f32", "rcp.rn.f32", "mul.f32",
    ]);
    assert!(contains_run(&original, &tail), "the Original's tail changed");
    assert!(contains_run(&fused, &tail), "the fused output tail differs from the Original's");
}

#[test]
fn the_fused_kernel_has_no_flavour_the_original_kernels_do_not_have() {
    let mut union: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for name in ["verify_gdn_conv_l2_multi_kernel", "verify_gdn_ab_multi_kernel", "verify_gdn_step_norm_multi_kernel"] {
        union.extend(distinct(&numeric_sequence(entry_body(ORIGINAL_PTX, name))).into_iter().map(str::to_owned));
    }
    let fused = numeric_sequence(entry_body(FUSED_PTX, E_FUSED_STEP));
    let fused_set: std::collections::BTreeSet<String> = distinct(&fused).into_iter().map(str::to_owned).collect();
    assert_eq!(fused_set, union);
    // no explicit-rounding intrinsic, no flush to zero, no approximate division: plain contractible forms only
    assert!(fused.iter().all(|op| !op.contains(".ftz") && !op.contains("div.approx") && !op.contains("div.full")));
    assert!(fused.iter().all(|op| !matches!(op.as_str(), "add.rn.f32" | "mul.rn.f32" | "sub.rn.f32")));
}

#[test]
fn every_unrolled_ab_kernel_has_the_original_ab_kernels_flavours() {
    let original = numeric_sequence(entry_body(ORIGINAL_PTX, "verify_gdn_ab_multi_kernel"));
    let chain = numeric_sequence(entry_body(CHAIN_PTX, "chain_gdn_ab_multi_kernel"));
    assert_eq!(distinct(&original), distinct(&chain));
    for entry in E_AB_UNROLLED {
        let unrolled = numeric_sequence(entry_body(FUSED_PTX, entry));
        assert_eq!(distinct(&unrolled), distinct(&original), "{entry}");
        // the multiply-adds of the dot product: eight per weight word and token, ten passes
        let fmas = |seq: &[String]| seq.iter().filter(|op| *op == "fma.rn.f32").count();
        let tokens: usize = entry.rsplit('t').next().unwrap().parse().unwrap();
        assert!(fmas(&unrolled) >= 8 * 10 * tokens, "{entry}: {} fmas", fmas(&unrolled));
    }
}
