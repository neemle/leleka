//! The GR injection of a prompt chunk planned under each kernel set, with no device.

use super::{FusedSpans, InjectSpans, inject_commands, inject_fused_commands};
use crate::Dims;
use crate::native_prompt_device::C;
use crate::native_prompt_device::plan_fixtures::{handles, integers, launches, models};

/// `(residual width, streams)` as the two shapes state them.
const WIDTHS: [(usize, usize); 2] = [(10240, 4), (8192, 4)];

fn spans(dims: Dims) -> InjectSpans {
    let [r, b, inj, flags] = handles::<4>(0x1000_0000);
    InjectSpans { r, b, inj, flags, dims }
}

fn fused() -> FusedSpans {
    let [w, rs, high, low] = handles::<4>(0x5000_0000);
    FusedSpans { w, rs, high, low: Some(low) }
}

fn check(name: &str, list: &[C], t: usize, (d, hc): (usize, usize)) {
    let allowed = [(t * d).div_ceil(256) as u32, (t * hc) as u32];
    let grids = launches(list);
    assert!(grids.iter().all(|(grid, _)| allowed.contains(grid)), "{name} t {t}: {grids:?} vs {allowed:?}");
    let ints = integers(list);
    assert!(ints.contains(&(hc as i64)), "{name} t {t}: the stream count is an argument: {ints:?}");
}

#[test]
fn the_injection_covers_the_residual_width_of_the_model() {
    for ((name, dims), widths) in models().into_iter().zip(WIDTHS) {
        assert_eq!((dims.hc_width(), dims.hc), widths, "{name}");
        for t in [1usize, 7, 64, 513] {
            check(name, &inject_commands(&spans(dims), t).unwrap(), t, widths);
            check(name, &inject_fused_commands(&spans(dims), &fused(), 1e-6, t).unwrap(), t, widths);
        }
    }
}
