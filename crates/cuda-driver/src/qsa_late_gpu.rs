//! Model-free GPU proof of `qsa_late.cu` at real size: `leleka_qsa_topk_fast` writes the same ids (same order, same
//! unwritten tail) as the Original's `qsa_topk_ref`, and `leleka_qsa_score_scan_fast` raises the same flag as
//! `qsa_score_scan`, for rows at positions up to 262,000 with continuous, heavily tied, all-equal and non-finite
//! scores. Enable with `LELEKA_QSA_LATE_GPU=yes` (needs a CUDA device; no model).
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::{Context, DeviceBuffer, Driver};

const ENABLE: &str = "LELEKA_QSA_LATE_GPU";
const CAP: usize = 2051;

struct Rng(u64);

// ---------------------------------------------------------------------------------------------- selection kernels

/// The modules of the selection proof: the Original's top-k and score scan, and the late kernels.
struct SelectionRig<'a> {
    context: &'a Context<'a>,
    stream: usize,
    max_blocks: usize,
    select: KernelModule,
    index: KernelModule,
    late: KernelModule,
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn selection_kernels_equal_the_originals_at_long_positions() {
    with_gpu(|context, stream, max_blocks| {
        let guard = context.enter().expect("enter");
        let select =
            KernelModule::load(include_bytes!("qsa_prompt_select.ptx"), &[c"qsa_topk_ref"]).expect("select module");
        let index =
            KernelModule::load(include_bytes!("qsa_prompt_indexer.ptx"), &[c"qsa_score_scan"]).expect("index module");
        let late = KernelModule::load(PTX, ENTRIES).expect("late module");
        guard.finish().expect("finish");
        let mut rng = Rng(0x243f6a8885a308d3);
        let rig = SelectionRig { context, stream, max_blocks, select, index, late };
        // (first position of the tile, rows, score style)
        let cases: [(usize, usize, u8); 9] = [
            (180_000, 256, 0), // continuous
            (180_000, 256, 1), // 16 levels, zeros and ties everywhere
            (100_003, 64, 2),  // all equal
            (261_000, 128, 1),
            (5_000, 64, 0),
            (2_040, 64, 1), // the identity branch (n_kv <= width) for the first rows, selection after
            (100, 32, 0),   // identity everywhere
            (3_999, 40, 2), // n_kv = 4 * n_bid on some rows (empty last block)
            (65_536, 100, 1),
        ];
        for (case, c) in cases.into_iter().enumerate() {
            selection_case(&rig, &mut rng, case, c);
        }
    });
}

// ---------------------------------------------------------------------------------------------- top-k variants

/// The Original's top-k, the late variants and the decode cluster kernel.
struct BenchRig<'a> {
    context: &'a Context<'a>,
    stream: usize,
    max_blocks: usize,
    select: KernelModule,
    late: KernelModule,
    cluster: KernelModule,
}

type Run<'a> = Box<dyn Fn(&mut KernelArguments) + 'a>;

/// Row 2.5: every top-k variant (`leleka_qsa_topk_fast`, `_wide`, `_sample` + `_wide_failed`, and the decode cluster
/// kernel) writes the same ids as the Original's `qsa_topk_ref` (the whole output, tail included), on prompt-shaped
/// tiles (256 rows) and decode-shaped calls (1..5 rows) at positions up to 262,000, with continuous, heavy-tailed, tied
/// and all-equal scores; and the per-launch time of each variant (warm, 20 launches drained once) is printed as
/// `QSA-TOPK-BENCH`.
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn topk_variants_equal_the_original_and_are_timed() {
    with_gpu(|context, stream, max_blocks| {
        let guard = context.enter().expect("enter");
        let select =
            KernelModule::load(include_bytes!("qsa_prompt_select.ptx"), &[c"qsa_topk_ref"]).expect("select module");
        let late = KernelModule::load(PTX, ENTRIES).expect("late module");
        let cluster = KernelModule::load(crate::qsa_cluster::PTX, crate::qsa_cluster::ENTRIES).expect("cluster module");
        guard.finish().expect("finish");
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let rig = BenchRig { context, stream, max_blocks, select, late, cluster };
        let cases = bench_cases();
        for (case, c) in cases.into_iter().enumerate() {
            bench_case(&rig, &mut rng, case, c);
        }
    });
}

// ---------------------------------------------------------------------------------------------- decode scores

/// Timing only (row 2.5 follow-up): the decode window's block scores (`qsa_decode_scores`, the Original's multi-query
/// kernel, 256 CTAs) next to its top-k at the same shape, to see what the select costs per QSA layer at depth. Prints
/// `QSA-DECODE-SCORES`.
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn decode_scores_are_timed_next_to_the_topk() {
    with_gpu(|context, stream, max_blocks| {
        let guard = context.enter().expect("enter");
        let select =
            KernelModule::load(include_bytes!("qsa_prompt_select.ptx"), &[c"qsa_decode_scores", c"qsa_topk_ref"])
                .expect("select module");
        guard.finish().expect("finish");
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for (pos, nq) in [(131_072usize, 4usize), (245_000, 1), (245_000, 4), (245_000, 5)] {
            time_scores_and_topk(context, (&select, stream, max_blocks), &mut rng, (pos, nq));
        }
    });
}

#[path = "qsa_late_gpu/impl_rng.rs"]
mod impl_rng;
#[allow(unused_imports)]
use impl_rng::download;
#[allow(unused_imports)]
use impl_rng::f32_raw;
#[allow(unused_imports)]
use impl_rng::handle;
#[allow(unused_imports)]
use impl_rng::scan_flags_match_original;
#[allow(unused_imports)]
use impl_rng::scores_with_variant;
#[allow(unused_imports)]
use impl_rng::selection_case;
#[allow(unused_imports)]
use impl_rng::selection_scores;
#[allow(unused_imports)]
use impl_rng::step_bytes;
#[allow(unused_imports)]
use impl_rng::topk_args;
#[allow(unused_imports)]
use impl_rng::topk_matches_original;
#[allow(unused_imports)]
use impl_rng::upload;
#[allow(unused_imports)]
use impl_rng::with_gpu;
#[path = "qsa_late_gpu/scan_both_fn.rs"]
mod scan_both_fn;
#[allow(unused_imports)]
use scan_both_fn::bench_case;
#[allow(unused_imports)]
use scan_both_fn::bench_cases;
#[allow(unused_imports)]
use scan_both_fn::bench_scores;
#[allow(unused_imports)]
use scan_both_fn::decode_inputs;
#[allow(unused_imports)]
use scan_both_fn::scan_both;
#[allow(unused_imports)]
use scan_both_fn::time_variant;
#[allow(unused_imports)]
use scan_both_fn::topk_variants;
#[path = "qsa_late_gpu/time_scores_and_topk_fn.rs"]
mod time_scores_and_topk_fn;
#[allow(unused_imports)]
use time_scores_and_topk_fn::time_scores_and_topk;
#[allow(unused_imports)]
use time_scores_and_topk_fn::time_warm;
