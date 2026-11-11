//! Unit tests of `original_verify_window_down.rs`: the asset is sealed and exports its entries, the formats map to
//! their kernels, and the PTX has the reduction shape of the kernel it replaces (the byte-for-byte comparison itself
//! is the probe `tools/decode-sm120/sm120_probe.cpp down`, run on a GPU).

use super::super::moe::EXPERTS;
use super::*;

/// The text of one `.entry` of a PTX file (up to the closing brace at the start of a line).
fn entry_text<'a>(ptx: &'a str, entry: &str) -> &'a str {
    let from = ptx.find(&format!(".entry {entry}(")).unwrap_or_else(|| panic!("{entry} missing"));
    let to = ptx[from..].find("\n}\n").map_or(ptx.len(), |i| from + i);
    &ptx[from..to]
}
fn count(text: &str, op: &str) -> usize {
    text.lines().filter(|l| l.trim_start().split_whitespace().next() == Some(op)).count()
}
/// The xor distances of the warp shuffles of an entry, in order of appearance.
fn shuffle_distances(text: &str) -> Vec<u32> {
    let shuffle = |l: &str| -> Option<u32> {
        let mut words = l.trim_start().split_whitespace();
        (words.next()? == "shfl.sync.bfly.b32").then_some(())?;
        words.nth(2)?.trim_end_matches(',').parse().ok()
    };
    text.lines().filter_map(shuffle).collect()
}

#[test]
fn the_asset_is_sealed_and_exports_its_two_entries() {
    DOWN_SUB16.assert_sealed_and_fail_closed();
    assert_eq!(DOWN_SUB16.entries, ["sm120_moe_down_20", "sm120_moe_down_42"]);
    assert_eq!(DOWN_SUB16_TYPES.len(), E_DOWN_SUB16.len());
}

#[test]
fn only_the_two_window_formats_at_n_ff_640_have_a_sub_warp_kernel() {
    let iq4_nl = kernel_for(20, 640).unwrap();
    assert_eq!((iq4_nl.entry, iq4_nl.rows_per_block), ("sm120_moe_down_20", 32));
    let q2_0 = kernel_for(42, 640).unwrap();
    assert_eq!((q2_0.entry, q2_0.rows_per_block), ("sm120_moe_down_42", 16));
    // 256 threads: 8 lanes a row = 32 rows, 16 lanes a row = 16 rows
    assert_eq!(256 / 8, iq4_nl.rows_per_block);
    assert_eq!(256 / 16, q2_0.rows_per_block);
    for other in [23, 7, 8, 12, 0, 40] {
        assert_eq!(kernel_for(other, 640), None, "down type {other}");
    }
    assert_eq!(kernel_for(20, 1280), None);
    assert_eq!(kernel_for(42, 512), None);
}

#[test]
fn only_a_requested_switch_needs_the_asset() {
    assert!(assets(false).is_empty());
    let on = assets(true);
    assert_eq!(on.len(), 1);
    assert!(std::ptr::eq(on[0], &DOWN_SUB16));
    assert_eq!(PCIE_GROUP_ROWS, 4);
}

/// The literal kernel reduces over the whole warp (distances 16, 8, 4, 2, 1) for each of the four entries a pass takes;
/// the sub-warp rows reduce over 8 lanes (the 16-distance step of the 40 dots a row is folded into the sum, 4, 2, 1) or
/// over 16 lanes (8, 4, 2, 1), once for each entry of the one-to-four entry chunks (1 + 2 + 3 + 4 = 10 reductions).
#[test]
fn the_sub_warp_kernels_reduce_over_the_lanes_of_a_row() {
    let old = std::str::from_utf8(EXPERTS.ptx).unwrap();
    let new = std::str::from_utf8(DOWN_SUB16.ptx).unwrap();
    for (old_entry, new_entry, distances) in [
        ("window_moe_down_20", "sm120_moe_down_20", vec![4, 2, 1]),
        ("window_moe_down_42", "sm120_moe_down_42", vec![8, 4, 2, 1]),
    ] {
        let literal = shuffle_distances(entry_text(old, old_entry));
        assert_eq!(literal.len(), 20, "{old_entry}: five steps for each of the four columns");
        assert!(literal.iter().all(|d| [16, 8, 4, 2, 1].contains(d)), "{old_entry}");
        let sub = shuffle_distances(entry_text(new, new_entry));
        let want: Vec<u32> = (0..10).flat_map(|_| distances.clone()).collect();
        let mut sorted = sub.clone();
        sorted.sort_by(|a, b| b.cmp(a));
        let mut want_sorted = want.clone();
        want_sorted.sort_by(|a, b| b.cmp(a));
        assert_eq!(sorted, want_sorted, "{new_entry}: {} shuffles", sub.len());
    }
}

/// Plain IEEE operations only: no flush to zero, no approximate division, square root or reciprocal, no local memory,
/// one shared buffer of four entries' hidden activations (4 x 20 blocks x 36 bytes = 2880), two barriers a chunk.
#[test]
fn the_sub_warp_kernels_use_plain_ieee_arithmetic_and_one_staging_buffer() {
    let new = std::str::from_utf8(DOWN_SUB16.ptx).unwrap();
    for entry in E_DOWN_SUB16 {
        let text = entry_text(new, entry);
        assert!(!text.contains(".ftz") && !text.contains("approx") && !text.contains("div."), "{entry}");
        assert!(!text.contains(".local") && !text.contains("atom."), "{entry}");
        assert!(text.contains("[2880];"), "{entry}: the staged activations of GRP_NC = 4 entries");
        assert!(text.contains(".maxntid 256"), "{entry}");
        assert_eq!(count(text, "bar.sync"), 2, "{entry}");
        // the store is the sum times sd (1.0f without a tail), once for each of the ten entries of the four chunks
        assert_eq!(count(text, "st.global.b32") + count(text, "st.global.f32"), 10, "{entry}");
    }
}
