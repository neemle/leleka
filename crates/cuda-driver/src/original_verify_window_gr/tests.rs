//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::super::kernels::{LayoutMap, test_geometry};
use super::*;

const BASE: u64 = 0x7000_0000_0000;

fn arena() -> LayoutMap {
    LayoutMap::new(BASE, test_geometry())
}
fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
    BASE + (m.layout.span(name).unwrap().offset + offset) as u64
}
fn weights() -> HcAddrs {
    HcAddrs { norm: 0x1000_0000, down: 0x2000_0000, up: 0x3000_0000, inject: 0x4000_0000 }
}
fn words(l: &Launch) -> &[u64] {
    match &l.args[..] {
        [A::Words(w)] => w,
        other => panic!("expected one by-value struct, got {other:?}"),
    }
}
fn rows(begin: usize, end: usize, group: usize) -> Rows {
    Rows { begin, end, group }
}
/// The GR planners' inputs: the arena, the geometry and the device configuration.
fn window<'a>(arena: &'a dyn ArenaMap, geo: &'a OriginalVerifyGeometry, cfg: &'a GrConfig) -> GrWindow<'a> {
    GrWindow { arena, geo, cfg }
}
/// A native-MMVF card of compute capability `cc` (major, minor) with the given dynamic shared memory limits.
fn from_card(variant: GrVariant, cc: (i32, i32), optin: i32, per_block: i32) -> GrConfig {
    let attributes = GrDeviceAttributes { cc_major: cc.0, cc_minor: cc.1, optin, per_block };
    GrConfig::from_device(variant, true, attributes)
}
/// RTX-class sm_120: 99 KiB opt-in, 48 KiB default per block.
fn sm120(variant: GrVariant) -> GrConfig {
    GrConfig::from_device(
        variant,
        true,
        GrDeviceAttributes { cc_major: 12, cc_minor: 0, optin: 101_376, per_block: 49_152 },
    )
}
fn entry_declared(ptx: &str, e: &str) -> bool {
    ptx.contains(&format!(".entry {e}(")) || ptx.contains(&format!(".visible .entry {e}("))
}

// ------------------------------------------------------------------------------------ PLE
fn ple_addrs(key: PleKey) -> PleAddrs {
    PleAddrs {
        key,
        value: 0x5000_0000,
        norm_key: 0x5100_0000,
        norm_query: 0x5200_0000,
        norm_conv: 0x5300_0000,
        conv1d: 0x5400_0000,
        scratch: 0x6000_0000,
        history: 0x6100_0000,
    }
}

#[path = "tests/fused_down_launches.rs"]
mod fused_down_launches;
#[path = "tests/head_chain_launches.rs"]
mod head_chain_launches;
#[path = "tests/head_mix_is_the_native.rs"]
mod head_mix_is_the_native;
#[path = "tests/head_mix_multi.rs"]
mod head_mix_multi;
#[path = "tests/tiled_down_projection_covers.rs"]
mod tiled_down_projection_covers;
