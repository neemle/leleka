//! The batched input staging of a prompt chunk planned under each kernel set, with no device.

use super::{StageSpans, stage_commands};
use crate::Dims;
use crate::native_prompt_device::plan_fixtures::{handles, integers, launches, models};

/// `(hidden width, residual width, PLE row width)` as the two shapes state them.
const WIDTHS: [(usize, usize, usize); 2] = [(2560, 10240, 160), (2048, 8192, 128)];

fn spans(dims: Dims, t: usize, unique: usize, misses: usize) -> StageSpans {
    let [rh, eh, bh, cache_h, books_h, slots_h, index_h, updates_h, flags] = handles::<9>(0x1000_0000);
    let updates_h = (misses > 0).then_some(updates_h);
    StageSpans { t, unique, misses, parts: 3, rh, eh, bh, cache_h, books_h, slots_h, index_h, updates_h, flags, dims }
}

#[test]
fn the_decode_broadcast_and_scan_of_a_staged_chunk_cover_the_widths_of_the_model() {
    for ((name, dims), (n, d, ple)) in models().into_iter().zip(WIDTHS) {
        assert_eq!((dims.n, dims.hc_width(), dims.ple_width), (n, d, ple), "{name}");
        for t in [1usize, 7, 64, 513] {
            let list = stage_commands(&spans(dims, t, t, 5)).unwrap();
            let grids: Vec<u32> = launches(&list).into_iter().map(|(grid, _)| grid).collect();
            let expected = [
                (5 * 64usize).div_ceil(256),
                (t * 16 * ple).div_ceil(256),
                (t * n).div_ceil(256),
                (t * d).div_ceil(256),
            ];
            assert_eq!(grids, expected.map(|x| x as u32), "{name} t {t}");
            assert!(integers(&list).contains(&((t * 16) as i64)), "{name} t {t}: PLE rows to decode");
        }
    }
}

#[test]
fn a_chunk_with_no_cache_misses_launches_no_scatter() {
    for (_, dims) in models() {
        let list = stage_commands(&spans(dims, 7, 7, 0)).unwrap();
        assert_eq!(launches(&list).len(), 3);
    }
}
