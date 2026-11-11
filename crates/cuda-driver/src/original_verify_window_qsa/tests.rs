//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::super::kernels::{LayoutMap, test_geometry};
use super::*;

const BASE: u64 = 0x7000_0000_0000;
const KV: OriginalVerifyQsaKvBinding = OriginalVerifyQsaKvBinding {
    resident: [0x1_0000_0000, 0x1_1000_0000, 0x1_2000_0000, 0x1_2100_0000],
    table: 0x1_3000_0000,
    host: [0x2_0000_0000, 0x2_1000_0000, 0x2_2000_0000, 0x2_2100_0000],
    resolver: [0x1_3000_0000, 0x1_3100_0000, 0x1_3200_0000, 0x1_3300_0000, 0x1_3400_0000, 0x1_3500_0000, 0x1_3600_0000],
    slots: 8192,
    pooled: 0x1_4000_0000,
    pooled_bytes: 1026 * 512,
    dead: 0x1_4100_0000,
    dead_bytes: 512,
};
const W: QsaWeightAddrs = QsaWeightAddrs {
    q_norm: 0x3_0000_0000,
    k_norm: 0x3_0001_0000,
    index_q_norm: 0x3_0002_0000,
    index_k_proj: 0x3_1000_0000,
    index_q_proj: 0x3_2000_0000,
};
fn layer() -> QsaLayerAddrs {
    QsaLayerAddrs { weights: W, kv: KV }
}
fn identity() -> QsaRope {
    QsaRope::new(0.7498942, 1.0, RopeCorrectionRange { low: 0.0, high: 0.0 }, 0.0, 1.0).unwrap()
}
fn rows(begin: usize, end: usize) -> Rows {
    Rows { begin, end, group: if begin == 0 { 0 } else { 1 } }
}
fn setup() -> (LayoutMap, OriginalVerifyGeometry) {
    let g = test_geometry();
    (LayoutMap::new(BASE, g), g)
}
fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
    BASE + m.layout.span(name).unwrap().offset as u64 + offset as u64
}
fn window(m: &LayoutMap, g: OriginalVerifyGeometry) -> QsaWindow<'_> {
    QsaWindow::new(m, g, OriginalVerifyQsaPolicy::mode17(), identity()).unwrap()
}

/// `.param` count the PTX declares for `entry`.
fn declared_params(ptx: &[u8], entry: &str) -> usize {
    let text = String::from_utf8_lossy(ptx);
    let head = format!(".entry {entry}(");
    let at = text.find(&head).unwrap_or_else(|| panic!("{entry} not declared"));
    let rest = &text[at..];
    let end = rest.find("\n)\n").expect("entry parameter list end");
    rest[..end].matches(".param").count()
}
fn assert_abi(l: &Launch) {
    assert_eq!(declared_params(l.asset.ptx, l.entry), l.args.len(), "{}", l.label());
}

fn rope_param_count() -> usize {
    match rope_abi().unwrap() {
        RopeAbi::Frozen => 6,
        RopeAbi::Extended => 11,
    }
}

#[path = "tests/q_path_per_token_splits.rs"]
mod q_path_per_token_splits;
#[path = "tests/sealed_assets_are_pinned.rs"]
mod sealed_assets_are_pinned;
#[path = "tests/weight_sizes_are_the_original.rs"]
mod weight_sizes_are_the_original;
