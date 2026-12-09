//! One PLE sub-batch of a prompt chunk planned under each kernel set, with no device: the weight extents, the history
//! size, every GEMM and every grid are the widths of the model the plan was made for.

use super::{PleChunk, PleWeights, ple_commands};
use crate::native_prompt_device::plan_fixtures::{gemms, handles, integers, launches, models};
use crate::{Dims, OriginalHcShape};

/// What the two shapes state: hidden width, residual width, streams, history floats, and the byte extents of the key,
/// value, norm, conv and history buffers.
struct Shape {
    n: usize,
    d: usize,
    hc: usize,
    history_floats: usize,
    bytes: [usize; 5],
}

const SHAPES: [Shape; 2] = [
    Shape { n: 2560, d: 10240, hc: 4, history_floats: 92160, bytes: [52_428_800, 13_107_200, 40_960, 81_920, 368_640] },
    Shape { n: 2048, d: 8192, hc: 4, history_floats: 73728, bytes: [33_554_432, 8_388_608, 32_768, 65_536, 294_912] },
];

fn weights(dims: Dims) -> PleWeights {
    let [key, value, a, b, c, e] = handles::<6>(0x1000_0000);
    PleWeights { key, value, aux: [a, b, c, e], shape: OriginalHcShape::of(dims).unwrap() }
}

fn chunk(with_low: bool) -> PleChunk {
    let [rh, eh, flags, low] = handles::<4>(0x5000_0000);
    PleChunk { rh, eh, roles: handles::<6>(0x7000_0000), low: with_low.then_some(low), flags }
}

#[test]
fn the_weight_and_history_extents_are_those_of_the_model() {
    for ((name, dims), shape) in models().into_iter().zip(&SHAPES) {
        let pw = weights(dims);
        let [key, value, norm, conv, history] = shape.bytes;
        let sizes: Vec<usize> = pw.all().iter().map(|(_, bytes)| *bytes).collect();
        assert_eq!(sizes, [key, value, norm, norm, norm, conv], "{name}");
        assert_eq!((pw.history_bytes(), pw.history_floats()), (history, shape.history_floats), "{name}");
        assert_eq!(pw.widths(), (shape.n, shape.d, shape.hc), "{name}");
    }
}

#[test]
fn the_projections_and_grids_of_a_ple_sub_batch_have_the_widths_of_the_model() {
    for ((name, dims), shape) in models().into_iter().zip(&SHAPES) {
        let Shape { n, d, hc, history_floats, .. } = *shape;
        for t in [1usize, 7, 64, 513] {
            let list = ple_commands(&chunk(false), &weights(dims), handles::<1>(0x9000_0000)[0], t).unwrap();
            let expected = vec![(t as i32, d as i32, n as i32), (t as i32, n as i32, n as i32)];
            assert_eq!(gemms(&list), expected, "{name} t {t}");
            let allowed = [t * hc, (t * d).div_ceil(256), d.div_ceil(256), (t * n).div_ceil(256)]
                .into_iter()
                .chain([history_floats.div_ceil(256), (t * hc).div_ceil(256)])
                .map(|x| x as u32)
                .collect::<Vec<_>>();
            let grids = launches(&list);
            assert!(grids.iter().all(|(grid, _)| allowed.contains(grid)), "{name} t {t}: {grids:?} vs {allowed:?}");
            assert!(integers(&list).contains(&((t * n) as i64)), "{name} t {t}: packed embedding count");
            let low = ple_commands(&chunk(true), &weights(dims), handles::<1>(0x9000_0000)[0], t).unwrap();
            assert_eq!(gemms(&low).len(), 2 * expected.len(), "{name} t {t}");
        }
    }
}
