//! Tests that pin the prompt attention selection: smem sizes match the compiled structs, the decision tree per
//! architecture, pool and geometry, env switches, launch slicing, page-table rows, the entry table and FP16 rounding.

use super::*;

const AMPERE: DeviceCaps = DeviceCaps { cc_major: 8, cc_minor: 6, max_shared_optin: 101_376 };
const BLACKWELL: DeviceCaps = DeviceCaps { cc_major: 12, cc_minor: 0, max_shared_optin: 101_376 };
const TURING: DeviceCaps = DeviceCaps { cc_major: 7, cc_minor: 5, max_shared_optin: 65_536 };
const VOLTA: DeviceCaps = DeviceCaps { cc_major: 7, cc_minor: 0, max_shared_optin: 98_304 };
const NONE: SelectSwitches = SelectSwitches { qsa_warp_arm: false, prompt_attn_v1: false };

fn sel(cap: i64, has_ids_and_steps: bool) -> SelectionArrays {
    SelectionArrays { cap, has_ids_and_steps }
}

fn pick(p: PoolPresence, d: DeviceCaps, s: SelectSwitches) -> Option<PromptAttnKernel> {
    select(p, Shapes::QWEN, sel(2051, true), d, s)
}

#[test]
fn smem_sizes_match_the_compiled_structs() {
    // sizeof(Smem<0>), sizeof(Smem<1>), sizeof(Smem<3>) from clang on qsa_prompt_attention_variants.cu
    assert_eq!(smem_bytes(0), 54_288);
    assert_eq!(smem_bytes(1), 37_904);
    assert_eq!(smem_bytes(3), 46_096);
    // the sibling module's hard-coded dynamic size for the v2 kernel
    assert_eq!(smem2_bytes(), 45_584);
    assert_eq!(PromptAttnKernel::Int8V2.smem_bytes(), 45_584);
    // only the FP16 kernel needs the >48 KiB opt-in
    assert!(PromptAttnKernel::Fp16.smem_bytes() > DEFAULT_SHARED_LIMIT);
    assert!(PromptAttnKernel::Int8V1.smem_bytes() < DEFAULT_SHARED_LIMIT);
}

#[test]
fn selection_follows_the_original_decision_tree() {
    assert_architecture_arms();
    assert_pool_arms();
    assert_geometry_and_shared_arms();
}

fn assert_architecture_arms() {
    use PromptAttnKernel::*;
    assert_eq!(pick(PoolPresence::int8(), BLACKWELL, NONE), Some(Int8V2));
    assert_eq!(pick(PoolPresence::int8(), AMPERE, NONE), Some(Int8V2));
    // Turing has no cp.async: the v1 kernel
    assert_eq!(pick(PoolPresence::int8(), TURING, NONE), Some(Int8V1));
    // STRATA_PROMPT_ATTN_V1 (debug) on any card
    let v1 = SelectSwitches { prompt_attn_v1: true, ..NONE };
    assert_eq!(pick(PoolPresence::int8(), BLACKWELL, v1), Some(Int8V1));
    // LELEKA_QSA_WARP=1 forces cc 75 (the "RTX 20" arm)
    let warp = SelectSwitches { qsa_warp_arm: true, ..NONE };
    assert_eq!(pick(PoolPresence::int8(), BLACKWELL, warp), Some(Int8V1));
    // sm_70 has no m16n8k8: refused
    assert_eq!(pick(PoolPresence::int8(), VOLTA, NONE), None);
}

fn assert_pool_arms() {
    use PromptAttnKernel::*;
    assert_eq!(pick(PoolPresence::fp16(), BLACKWELL, NONE), Some(Fp16));
    assert_eq!(pick(PoolPresence::hybrid_k8v4(), BLACKWELL, NONE), Some(HybridK8V4));
    assert_eq!(pick(PoolPresence::hybrid_k8v4(), TURING, NONE), Some(HybridK8V4));
    // Q4_0 K and pools missing a member
    assert_eq!(pick(PoolPresence::q4(), BLACKWELL, NONE), None);
    for broken in [
        PoolPresence { v_q: false, ..PoolPresence::int8() },
        PoolPresence { k_scale: false, ..PoolPresence::int8() },
        PoolPresence { v_scale: false, ..PoolPresence::int8() },
        PoolPresence { k_pool: false, ..PoolPresence::fp16() },
        PoolPresence { v_pool: false, ..PoolPresence::fp16() },
        PoolPresence { k_scale: false, ..PoolPresence::hybrid_k8v4() },
        PoolPresence { page_table: false, ..PoolPresence::int8() },
    ] {
        assert_eq!(pick(broken, BLACKWELL, NONE), None, "{broken:?}");
    }
}

fn assert_geometry_and_shared_arms() {
    use PromptAttnKernel::*;
    // geometry and selection arrays
    let bad = Shapes { n_head: 24, n_head_kv: 4, head_dim: 256 };
    assert_eq!(select(PoolPresence::int8(), bad, sel(2051, true), BLACKWELL, NONE), None);
    let bad = Shapes { head_dim: 128, ..Shapes::QWEN };
    assert_eq!(select(PoolPresence::int8(), bad, sel(2051, true), BLACKWELL, NONE), None);
    assert_eq!(select(PoolPresence::int8(), Shapes::QWEN, sel(0, true), BLACKWELL, NONE), None);
    assert_eq!(select(PoolPresence::int8(), Shapes::QWEN, sel(2051, false), BLACKWELL, NONE), None);
    // the dynamic shared memory opt-in must cover the FP16 kernel's 54288 bytes
    let small = DeviceCaps { max_shared_optin: 49_152, ..BLACKWELL };
    assert_eq!(pick(PoolPresence::fp16(), small, NONE), None);
    assert_eq!(pick(PoolPresence::int8(), small, NONE), Some(Int8V2));
    // the AMD arm does not exist on CUDA
    assert!(!hip_wmma_usable());
}

#[test]
fn switches_read_the_original_environment_forms() {
    assert_eq!(
        SelectSwitches::from_values(Some("1"), None),
        SelectSwitches { qsa_warp_arm: true, prompt_attn_v1: false }
    );
    assert!(SelectSwitches::from_values(Some("attn"), None).qsa_warp_arm);
    assert!(!SelectSwitches::from_values(Some("0"), None).qsa_warp_arm);
    assert!(!SelectSwitches::from_values(Some(""), None).qsa_warp_arm);
    // getenv != nullptr: even an empty value selects v1
    assert!(SelectSwitches::from_values(None, Some("")).prompt_attn_v1);
    assert!(!SelectSwitches::from_values(None, None).prompt_attn_v1);
}

#[test]
fn launch_slicing_covers_every_query_once() {
    let s = launch_slices(PromptAttnKernel::Fp16, 65535 * 2 + 7, 2);
    assert_eq!(s.iter().map(|x| x.blocks_x as usize).collect::<Vec<_>>(), vec![65535, 65535, 7]);
    assert_eq!(s.iter().map(|x| x.q0).collect::<Vec<_>>(), vec![0, 65535, 131070]);
    assert!(s.iter().all(|x| x.blocks_y == 2 && x.threads == 128 && x.dynamic_shared == 54_288));
    assert_eq!(launch_slices(PromptAttnKernel::Int8V2, 1, 2).len(), 1);
    assert!(launch_slices(PromptAttnKernel::Int8V2, 0, 2).is_empty());
    assert_eq!(slice_offsets(65535, 24, 2051), (65535 * 24 * 256, 65535 * 2051, 65535 * 4, 65535 * 24 * 256));
    assert_eq!(scale_log2(), std::f32::consts::LOG2_E / 16.0);
}

#[test]
fn pool_rows_follow_the_page_table() {
    let table = [3, 1, -1];
    assert_eq!(pool_row(&table, 0, 4, 2, 0), Some((3 * 2) * 4));
    assert_eq!(pool_row(&table, 5, 4, 2, 1), Some(((2 + 1) * 4 + 1) as i64));
    assert_eq!(pool_row(&table, 9, 4, 2, 0), None);
    assert_eq!(pool_row(&table, 100, 4, 2, 0), None);
}

#[test]
fn entry_table_matches_the_cuda_source() {
    let source = driver_source!("src/qsa_prompt_attention_variants.cu");
    for kernel in [PromptAttnKernel::Int8V1, PromptAttnKernel::Fp16, PromptAttnKernel::HybridK8V4] {
        let name = kernel.entry().to_str().unwrap();
        assert!(source.contains(&format!("{name}(")), "{name}");
        assert_eq!(VARIANT_ENTRIES[kernel.variant_index().unwrap()], kernel.entry());
    }
    for needed in ["leleka_qsa_prompt_guard", "leleka_qsa_prompt_output_guard"] {
        assert!(source.contains(needed));
    }
    // constants shared with the source
    assert!(source.contains("constexpr int HD = 256;"));
    assert!(source.contains("constexpr int G = LK_HEADS_PER_KV;"));
    assert!(driver_source!("src/leleka_geometry.cuh").contains("#define LK_N_HEAD 24"));
    assert!(source.contains("constexpr int THREADS = 128;"));
    assert!(source.contains("#define D1_CH 32"));
    assert!(source.contains("constexpr int QS = HD + 8;"));
    // the v2 module's entry is the sibling file
    assert!(driver_source!("src/qsa_prompt_attention.cu").contains("leleka_qsa_prompt_attn("));
    assert_eq!(PromptAttnKernel::Int8V2.entry(), ENTRY_V2_INT8);
}

#[test]
fn f16_helpers_round_like_the_hardware() {
    for (x, hi) in [(1.0f32, 1.0f32), (0.1, 0.099975586), (65504.0, 65504.0), (65520.0, f32::INFINITY), (1e-8, 0.0)] {
        assert_eq!(f16_round(x), hi, "{x}");
    }
    // exact halfway case rounds to even: 1 + 2^-11 is halfway between 1 and 1 + 2^-10
    assert_eq!(f16_round(1.0 + 2f32.powi(-11)), 1.0);
    assert_eq!(f16_round(1.0 + 3.0 * 2f32.powi(-11)), 1.0 + 2f32.powi(-9));
    // subnormals
    assert_eq!(f16_round(2f32.powi(-24)), 2f32.powi(-24));
    assert_eq!(f16_round(2f32.powi(-25)), 0.0);
    let (hi, lo) = f16_hi_lo(0.1234567);
    assert!((hi + lo - 0.1234567).abs() < 2f32.powi(-22), "{}", hi + lo);
    // 22-bit claim of qsa_prompt_attn.hpp: hi + lo keeps ~22 bits of any scaled value in [2^-14, 2^14]
    for i in 1..2000 {
        let x = (i as f32) * 7.31 + 0.000123 * (i as f32);
        let (hi, lo) = f16_hi_lo(x);
        assert!(((hi + lo) - x).abs() <= x.abs() * 2f32.powi(-21), "{x}");
    }
}

#[test]
fn q_prescale_matches_frexpf_ldexpf() {
    let sl = scale_log2();
    let (qe, qup, qdown) = q_prescale(0.0, sl);
    assert_eq!((qe, qup, qdown), (0, 16384.0, sl / 16384.0));
    // qm in [2^(qe-1), 2^qe): qup * qm lies in [2^13, 2^14)
    for qm in [0.3f32, 1.0, 1.5, 3.99, 100.0, 12345.6, 1e-30] {
        let (qe, qup, _) = q_prescale(qm, sl);
        let scaled = qm * qup;
        assert!((8192.0..16384.0).contains(&scaled), "{qm} {qe} {scaled}");
    }
}

#[test]
fn reference_attention_has_the_softmax_properties() {
    // one cell: output == v; two equal cells: mean of v
    let q = vec![0.5f32; G * HD];
    let k0 = vec![0.25f32; HD];
    let v0: Vec<f32> = (0..HD).map(|d| d as f32).collect();
    let one = reference_attention_f64(&q, std::slice::from_ref(&k0), std::slice::from_ref(&v0), 1.0 / 16.0);
    for h in 0..G {
        assert_eq!(&one[h * HD..(h + 1) * HD], &v0[..]);
    }
    let v1: Vec<f32> = (0..HD).map(|d| 2.0 * d as f32 + 1.0).collect();
    let two = reference_attention_f64(&q, &[k0.clone(), k0], &[v0.clone(), v1.clone()], 1.0 / 16.0);
    for d in 0..HD {
        assert!((two[d] - 0.5 * (v0[d] + v1[d])).abs() < 1e-4);
    }
    assert!(reference_attention_f64(&q, &[], &[], 1.0).iter().all(|x| *x == 0.0));
}
