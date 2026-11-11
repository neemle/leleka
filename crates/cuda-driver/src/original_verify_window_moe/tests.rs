//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::super::kernels::{LayoutMap, test_geometry};
use super::*;

const BASE: u64 = 0x2000_0000;

fn map() -> LayoutMap {
    LayoutMap::new(BASE, test_geometry())
}
fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
    m.span(name, offset, 4).unwrap()
}
fn rows(begin: usize, end: usize, group: usize) -> Rows {
    Rows { begin, end, group }
}
fn weights() -> MoeLayerAddrs {
    MoeLayerAddrs {
        router: 0x9000_0000,
        gate_inp_shexp: 0x9100_0000,
        gate_shexp: NativeWeight { ty: 8, data: 0x9200_0000 },
        up_shexp: NativeWeight { ty: 8, data: 0x9300_0000 },
        down_shexp: NativeWeight { ty: 8, data: 0x9400_0000 },
    }
}
fn formats() -> OriginalVerifyExpertFormats {
    OriginalVerifyExpertFormats::new([(16, 20); WINDOW_LAYERS], 2560, 640).unwrap()
}
fn entries(l: &[Launch]) -> Vec<&'static str> {
    l.iter().map(|x| x.entry).collect()
}

// ---- assets ------------------------------------------------------------------------------

fn entry_declared(ptx: &str, e: &str) -> bool {
    ptx.contains(&format!(".entry {e}("))
}

/// `.param` type tokens of an entry's parameter list (the first token after `.param`).
fn param_types(ptx: &str, entry: &str) -> Vec<String> {
    let head = format!(".entry {entry}(");
    let start = ptx.find(&head).unwrap_or_else(|| panic!("{entry} missing")) + head.len();
    let rest = &ptx[start..];
    let end = rest.find("\n)").expect("parameter list end");
    rest[..end]
        .lines()
        .filter(|l| l.contains(".param"))
        .map(|l| l.split_whitespace().nth(1).unwrap().to_string())
        .collect()
}
fn expected_type(a: &A) -> &'static str {
    match a {
        A::P(_) | A::I64(_) | A::U64(_) => ".u64",
        A::I32(_) => ".u32",
        A::F32(_) => ".f32",
        A::Words(_) => ".align",
    }
}

/// The ABI check: every launch of a SEALED asset names an entry whose `.param` list has exactly the
/// recorded argument count and widths.
fn assert_abi(launches: &[Launch]) {
    for l in launches {
        let text = String::from_utf8_lossy(l.asset.ptx);
        let types = param_types(&text, l.entry);
        let want: Vec<&str> = l.args.iter().map(expected_type).collect();
        assert_eq!(types, want, "{}", l.label());
    }
}

#[path = "tests/alternative_pcie_staging_copy.rs"]
mod alternative_pcie_staging_copy;
#[path = "tests/down_sub16_plan.rs"]
mod down_sub16_plan;
#[path = "tests/hit_add_scans_the_cpu.rs"]
mod hit_add_scans_the_cpu;
#[path = "tests/shared_gate_without_native_bf16.rs"]
mod shared_gate_without_native_bf16;
