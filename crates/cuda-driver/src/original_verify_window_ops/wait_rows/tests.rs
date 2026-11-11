//! D3 `WAIT_M_ROWS`: the sealed asset, the one launch that replaces the wait + copy pair, and the deferral of the wait.

use super::*;

const PARTS: u64 = 0x7000_0000_0000;
const MAPPED: u64 = 0x7100_0000_0000;
const FLAG: u64 = 0x7200_0000_0000;
const HIT_ROWS: u64 = 0x7300_0000_0040;
const HIT_COUNT: u64 = 0x7300_0000_0100;

fn site(tokens: u32, ring: u32) -> WaitCopySite {
    WaitCopySite {
        parts: PARTS,
        mapped: MAPPED,
        flag: FLAG,
        hit_rows: HIT_ROWS,
        hit_count: HIT_COUNT,
        ring,
        row_blocks: tokens * 10,
        row_quads: 640,
    }
}

#[test]
fn the_asset_is_sealed_fail_closed_and_exports_its_one_entry() {
    WAIT_COPY_ROWS.assert_sealed_and_fail_closed();
    assert_eq!(WAIT_COPY_ROWS.entries, &[E_WAIT_COPY_ROWS]);
}

#[test]
fn the_asset_is_loaded_only_when_the_switch_is_on() {
    assert!(assets(FfnSwitches::NONE).is_empty());
    assert!(assets(FfnSwitches { down_sub16: true, hits_in_combine: true, wait_m_rows: false }).is_empty());
    let on = assets(FfnSwitches { wait_m_rows: true, ..FfnSwitches::NONE });
    assert_eq!(on.len(), 1);
    assert!(std::ptr::eq(on[0], &WAIT_COPY_ROWS));
}

#[test]
fn one_launch_has_the_grid_of_the_rows_copy_and_waits_for_the_ring_of_the_wait() {
    for tokens in 1..=8u32 {
        let launch = wait_copy_rows_launch(site(tokens, 7)).unwrap();
        assert_eq!(launch.entry, E_WAIT_COPY_ROWS);
        // the grid of `copy_hit_rows_command`: tokens x k blocks of 128 threads, no shared memory, no cluster
        let extent = (launch.grid, launch.block, launch.shared, launch.cluster);
        assert_eq!(extent, ([tokens * 10, 1, 1], [128, 1, 1], 0, 0));
        assert_eq!(
            launch.args,
            vec![
                A::P(PARTS),
                A::P(MAPPED),
                A::I64(640),
                A::P(HIT_ROWS),
                A::P(HIT_COUNT),
                A::P(FLAG),
                A::I32(7),
                A::I32(FOLLOWER_POLL_SLEEP_NS),
            ]
        );
    }
}

#[test]
fn the_copy_arguments_are_those_of_the_rows_kernel_it_replaces() {
    // `chain_copy_rows_from_mapped_kernel` / `verify_copy_rows_from_mapped_kernel` take (dst, src, row4, hit_rows,
    // count); the folded kernel takes the same five first, then the flag, its value and the follower sleep
    let args = wait_copy_rows_launch(site(3, 31)).unwrap().args;
    assert_eq!(args.len(), 8);
    assert_eq!(args[..5], [A::P(PARTS), A::P(MAPPED), A::I64(640), A::P(HIT_ROWS), A::P(HIT_COUNT)]);
    assert_eq!(args[5..7], [A::P(FLAG), A::I32(31)]);
}

#[test]
fn a_shape_the_row_kernel_cannot_copy_is_refused() {
    let refused = |site: WaitCopySite| wait_copy_rows_launch(site).unwrap_err();
    assert_eq!(refused(WaitCopySite { row_blocks: 0, ..site(1, 1) }), Error::InvalidQwenShape);
    assert_eq!(refused(WaitCopySite { row_quads: 0, ..site(1, 1) }), Error::InvalidQwenShape);
    for (parts, mapped) in [(PARTS + 8, MAPPED), (PARTS, MAPPED + 4)] {
        let misaligned = WaitCopySite { parts, mapped, ..site(1, 1) };
        assert_eq!(refused(misaligned), Error::InvalidQwenShape);
    }
}

#[test]
fn a_deferred_wait_is_consumed_by_exactly_one_copy() {
    let mut slot = None;
    assert_eq!(take_deferred(&mut slot), Err(Error::InvalidQwenShape), "a copy with no wait before it");
    defer(&mut slot, 5).unwrap();
    assert_eq!(defer(&mut slot, 6), Err(Error::InvalidQwenShape), "a second wait would lose the first");
    assert_eq!(take_deferred(&mut slot), Ok(5));
    assert_eq!(slot, None);
    defer(&mut slot, 6).unwrap();
    assert_eq!(take_deferred(&mut slot), Ok(6));
}

/// The ordering the `.cu` argues, read off the sealed PTX: the poll (`ld.volatile`), `membar.sys` and the block barrier
/// all come before the first load of a mapped row (`ld.global.v4`), and the poll sleeps with `nanosleep`.
#[test]
fn the_sealed_ptx_polls_fences_and_synchronizes_before_it_loads_the_rows() {
    let ptx = std::str::from_utf8(WAIT_COPY_ROWS.ptx).unwrap();
    let at = |needle: &str| ptx.find(needle).unwrap_or_else(|| panic!("{needle} missing from the PTX"));
    let order = [at("ld.volatile.global.b32"), at("nanosleep.u32"), at("membar.sys"), at("bar.red.or.pred")];
    assert!(order.windows(2).all(|w| w[0] < w[1]), "poll, sleep, fence, barrier: {order:?}");
    assert!(order[3] < at("ld.global.v4"), "the first row load comes after the barrier");
    assert_eq!(ptx.matches(".visible .entry").count(), 1);
    assert!(ptx.contains(".target sm_120"));
}
