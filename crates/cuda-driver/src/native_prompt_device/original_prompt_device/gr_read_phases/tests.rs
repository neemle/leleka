//! The GR read of a prompt chunk planned under each kernel set, with no device: every GEMM, grid and extent is the
//! width of the model the plan was made for.

use super::GrReadPlan;
use crate::Dims;
use crate::native_prompt_device::C;
use crate::native_prompt_device::plan_fixtures::{gemms, handles, integers, launches, models};

/// `(low rank, residual width, hidden width, streams)` as the two shapes state them.
const WIDTHS: [(usize, usize, usize, usize); 2] = [(320, 10240, 2560, 4), (256, 8192, 2048, 4)];

fn commands(dims: Dims, t: usize, low_half: bool) -> Vec<C> {
    let [flags] = handles::<1>(0xa000_0000);
    let plan = GrReadPlan::new(handles::<15>(0x1000_0000), handles::<4>(0x9000_0000), flags, (t, low_half), dims);
    plan.commands(1e-6, false).unwrap()
}

#[test]
fn the_projections_of_a_gr_read_have_the_widths_of_the_model() {
    for ((name, dims), (lr, d, _, hc)) in models().into_iter().zip(WIDTHS) {
        assert_eq!((dims.hc_lr, dims.hc_width(), dims.hc), (lr, d, hc), "{name}");
        for t in [1usize, 7, 64, 513] {
            let (rows, lr, d) = (t as i32, lr as i32, d as i32);
            let expected = vec![(rows, lr, d), (rows, d, lr), (rows, 4, d)];
            assert_eq!(gemms(&commands(dims, t, false)), expected, "{name} t {t}");
            let both = gemms(&commands(dims, t, true));
            assert_eq!(both.len(), 2 * expected.len(), "{name} t {t}: a low half doubles every GEMM");
        }
    }
}

#[test]
fn every_grid_of_a_gr_read_covers_a_width_of_the_model_and_no_other() {
    for ((name, dims), (lr, d, n, hc)) in models().into_iter().zip(WIDTHS) {
        for t in [1usize, 7, 64, 513] {
            let list = commands(dims, t, false);
            let allowed: Vec<u32> = [t * hc, (t * d).div_ceil(256), (t * lr).div_ceil(256), (t * n).div_ceil(256)]
                .into_iter()
                .chain([(t * hc).div_ceil(256)])
                .map(|x| x as u32)
                .collect();
            let grids = launches(&list);
            assert!(grids.iter().all(|(grid, _)| allowed.contains(grid)), "{name} t {t}: {grids:?} vs {allowed:?}");
            // the SiLU of the low-rank activation and the mix of the hidden width
            assert!(grids.iter().any(|(grid, _)| *grid as usize == (t * lr).div_ceil(256)), "{name} t {t}");
            assert!(grids.iter().any(|(grid, _)| *grid as usize == (t * n).div_ceil(256)), "{name} t {t}");
            assert!(integers(&list).contains(&((t * lr) as i64)), "{name} t {t}: SiLU element count");
        }
    }
}
