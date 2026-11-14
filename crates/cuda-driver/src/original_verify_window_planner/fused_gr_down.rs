//! `LELEKA_SM120_GR_DOWN_FUSED` through the recorder: with the chain gr group the split and the tiled down launch of
//! every hc read become one launch; without it the switch changes nothing.

use super::super::super::chain::{self, ChainFlags};
use super::{GrConfig, PlanOps, Planner, WindowPolicy, geometry_and_fake, record, record_window, sm120, test_geometry};

const SPLIT: &str = "chain_gr_split";
const DOWN: &str = "chain_gr_down_t2w8_nb4";
const FUSED: &str = "leleka_gr_down_fused_t2w8";
const UP: &str = "chain_gr_up8";

fn record_with(fused: bool, t: usize, groups: usize) -> Vec<String> {
    let (m, fake) = geometry_and_fake(false);
    let cfg = GrConfig { down_fused: fused, ..sm120() };
    let planner = Planner::new(&m, test_geometry(), WindowPolicy::mode17(), cfg, &fake);
    let mut ops = PlanOps { planner, log: Vec::new(), t };
    record_window(&mut ops, &WindowPolicy::mode17(), t, groups, false).unwrap();
    ops.log
}
fn count(log: &[String], entry: &str) -> usize {
    log.iter().filter(|s| *s == entry).count()
}
fn chain_gr() -> ChainFlags {
    ChainFlags { gr: true, ..ChainFlags::default() }
}

#[test]
fn the_switch_replaces_the_split_and_the_down_launch_of_every_hc_read() {
    for groups in [1usize, 2] {
        for t in groups..=8 {
            let off = chain::with_flags(chain_gr(), || record_with(false, t, groups));
            let on = chain::with_flags(chain_gr(), || record_with(true, t, groups));
            let reads = 96 * groups;
            assert_eq!((count(&off, SPLIT), count(&off, DOWN), count(&off, FUSED)), (reads, reads, 0), "t={t}");
            assert_eq!((count(&on, SPLIT), count(&on, DOWN), count(&on, FUSED)), (0, 0, reads), "t={t}");
            assert_eq!((count(&on, UP), count(&off, UP)), (reads, reads), "the up projection is unchanged");
            // the launches that are not the split or the down kernel are the same, in the same order
            let rest = |l: &[String]| {
                l.iter().filter(|s| ![SPLIT, DOWN, FUSED].contains(&s.as_str())).cloned().collect::<Vec<_>>()
            };
            assert_eq!(rest(&on), rest(&off), "t={t}");
        }
    }
}

#[test]
fn the_switch_is_a_no_op_without_the_chain_pair_it_replaces() {
    for t in [1usize, 4, 8] {
        let base = record(t, 1, false);
        assert_eq!(record_with(true, t, 1), base, "no chain group: the Original kernels run");
        let w8 = chain::with_flags(chain_gr(), || record_with(false, t, 1));
        assert_eq!(count(&w8, FUSED), 0);
    }
}
