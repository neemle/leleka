//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn entry_declared(ptx: &str, e: &str) -> bool {
    ptx.contains(&format!(".entry {e}("))
}

#[test]
fn assets_are_pinned_and_export_every_named_entry() {
    for spec in [&HEAD_NATIVE, &HEAD_IQ, &BF16] {
        spec.sealed().unwrap_or_else(|e| panic!("{}: {e:?}", spec.name));
        let text = String::from_utf8_lossy(spec.ptx);
        for e in spec.entries {
            assert!(entry_declared(&text, e), "{} lacks {e}", spec.name);
        }
    }
}

#[test]
fn quantize_is_one_launch_over_all_rows() {
    let l = plan_quantize_q8_1(0x100, 0x200, 2560, 8).unwrap();
    assert_eq!(l.entry, "head_quant");
    assert_eq!(l.grid, [80, 1, 1]);
    assert_eq!(l.args, vec![A::P(0x100), A::P(0x200), A::I32(20480)]);
    assert_eq!(plan_quantize_q8_1(0, 0, 2560, 9).unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(plan_quantize_q8_1(0, 0, 2570, 1).unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(q8_1_row_bytes(2560), 2880);
}

#[test]
fn mmvq_follows_the_native_head_dispatch() {
    let d = NativeHeadDispatch::default();
    let q8 = NativeWeight { ty: 8, data: 0x1000 };
    let one = plan_mmvq(&q8, 0x2000, 0x3000, MmvqExtents::new(2560, 12288, 1), d).unwrap();
    assert_eq!((one.entry, one.grid, one.block), ("head_n8_s0", [12288, 1, 1], [32, 4, 1]));
    assert_eq!(one.args, vec![A::P(0x1000), A::P(0x2000), A::P(0x3000), A::I32(2560), A::I32(12288)]);
    let four = plan_mmvq(&q8, 0x2000, 0x3000, MmvqExtents::new(2560, 12288, 4), d).unwrap();
    assert_eq!((four.entry, four.grid), ("head_n8_t4_large", [12288, 1, 1]));
    // 256-wide K quants, 3 rows
    let q6 = NativeWeight { ty: 14, data: 0x1000 };
    assert_eq!(plan_mmvq(&q6, 1, 2, MmvqExtents::new(6144, 2560, 3), d).unwrap().entry, "head_n14_t3_large");
    // not exact: the upstream layout
    let up = NativeHeadDispatch { multi_exact: false, old_iq: false };
    assert_eq!(plan_mmvq(&q8, 1, 2, MmvqExtents::new(2560, 640, 3), up).unwrap().entry, "head_n8_t3_upstream");
    assert_eq!(
        plan_mmvq(&NativeWeight { ty: 99, data: 0 }, 1, 2, MmvqExtents::new(2560, 64, 1), d).unwrap_err(),
        Error::UnsupportedQwenOperation
    );
    assert_eq!(plan_mmvq(&q8, 1, 2, MmvqExtents::new(2560, 0, 1), d).unwrap_err(), Error::InvalidQwenShape);
}

#[test]
fn iq_kinds_use_the_iq_asset_with_row_bytes_and_columns() {
    assert!(is_iq_kind(16) && !is_iq_kind(8) && !is_iq_kind(23));
    let w = NativeWeight { ty: 16, data: 0x10 };
    let l = plan_mmvq(&w, 0x20, 0x30, MmvqExtents::new(2560, 1280, 3), NativeHeadDispatch::default()).unwrap();
    assert!(std::ptr::eq(l.asset, &HEAD_IQ));
    assert_eq!(l.entry, "head_i16_c4");
    assert_eq!(l.args[1], A::U64(2560 / 256 * 66));
    assert_eq!(l.args.last(), Some(&A::I32(3)));
    assert_eq!(l.grid, [320, 1, 1]);
}

#[test]
fn mmvf_block_matches_the_original_search() {
    assert_eq!(mmvf_block_size(2560), 256);
    // 64: 3 iterations, 96: 2, 128: 2 (no gain), 160: 1 -> 160 (later candidates cannot beat one iteration)
    assert_eq!(mmvf_block_size(320), 160);
    assert_eq!(mmvf_block_size(192), 96);
    assert_eq!(mmvf_block_size(10240), 256);
    assert_eq!(mmvf_block_size(64), 32);
    assert_eq!(mmvf_block_size(128), 64);
}

#[test]
fn bf16_gemv_is_single_for_one_row_and_multi_otherwise() {
    let s = plan_bf16_gemv(
        StridedRows::new(0x1000, 2560),
        0x2000,
        StridedRows::new(0x3000, 128),
        Bf16GemvExtents::new(2560, 128, 1),
    )
    .unwrap();
    assert_eq!((s.entry, s.grid, s.block), ("mtp_full_mmvf256", [128, 1, 1], [256, 1, 1]));
    assert_eq!(s.args, vec![A::P(0x1000), A::P(0x2000), A::P(0x3000), A::I32(2560)]);
    let m = plan_bf16_gemv(
        StridedRows::new(0x1000, 2560),
        0x2000,
        StridedRows::new(0x3000, 512),
        Bf16GemvExtents::new(2560, 512, 4),
    )
    .unwrap();
    assert!(m.entry.contains("ILi256ELi4EE"));
    assert_eq!(m.args[1], A::I64(2560));
    assert_eq!(m.args[4], A::I64(512));
    assert_eq!(m.args[6], A::I32(4));
    assert!(
        plan_bf16_gemv(StridedRows::new(0x1000, 2560), 2, StridedRows::new(3, 512), Bf16GemvExtents::new(2560, 512, 5))
            .unwrap()
            .entry
            .contains("ILi256ELi8EE")
    );
    // one row whose output stride is narrower than the row goes through the multi kernel
    assert!(
        plan_bf16_gemv(StridedRows::new(0x1000, 2560), 2, StridedRows::new(3, 64), Bf16GemvExtents::new(2560, 512, 1))
            .unwrap()
            .entry
            .contains("ILi256ELi4EE")
    );
    assert_eq!(
        plan_bf16_gemv(StridedRows::new(0x1004, 2560), 2, StridedRows::new(3, 512), Bf16GemvExtents::new(2560, 512, 2))
            .unwrap_err(),
        Error::InvalidQwenShape
    );
    assert_eq!(
        plan_bf16_gemv(StridedRows::new(0x1000, 2560), 2, StridedRows::new(3, 512), Bf16GemvExtents::new(2561, 512, 2))
            .unwrap_err(),
        Error::InvalidQwenShape
    );
    assert_eq!(
        plan_bf16_gemv(StridedRows::new(0x1000, 2560), 2, StridedRows::new(3, 512), Bf16GemvExtents::new(2560, 512, 9))
            .unwrap_err(),
        Error::InvalidQwenShape
    );
}

use super::super::kernels::{LayoutMap, test_geometry};

fn rows(begin: usize, end: usize) -> Rows {
    Rows { begin, end, group: 0 }
}

#[test]
fn window_quantize_reads_the_groups_rows_and_writes_the_start_of_xq() {
    let geo = test_geometry();
    let m = LayoutMap::new(0x4000_0000, geo);
    let off = |name: &str| m.layout.span(name).unwrap().offset as u64;
    let l = plan_window_quantize(&m, &geo, QuantSource::Mixed, rows(2, 5)).unwrap();
    assert_eq!(l.entry, "head_quant");
    assert_eq!(l.grid, [(3 * 2560usize).div_ceil(256) as u32, 1, 1]);
    assert_eq!(
        l.args,
        vec![A::P(0x4000_0000 + off("mixed") + 2 * 2560 * 4), A::P(0x4000_0000 + off("xq")), A::I32(7680)]
    );
    // GDN y rows are 48 heads x 128, QSA attn32 rows 24 x 256: both 6144 wide
    let y = plan_window_quantize(&m, &geo, QuantSource::GdnY, rows(0, 8)).unwrap();
    assert_eq!(y.args, vec![A::P(0x4000_0000 + off("y")), A::P(0x4000_0000 + off("xq")), A::I32(8 * 6144)]);
    assert_eq!(y.grid, [192, 1, 1]);
    let a = plan_window_quantize(&m, &geo, QuantSource::Attention, rows(4, 8)).unwrap();
    assert_eq!(a.args[0], A::P(0x4000_0000 + off("attn32") + 4 * 6144 * 4));
    // the 8-row 6144-wide image fills xq exactly (the arena carves xq for max_in = 6144)
    assert_eq!(m.layout.span("xq").unwrap().bytes, 8 * q8_1_row_bytes(6144));
    assert!(plan_window_quantize(&m, &geo, QuantSource::Mixed, rows(3, 3)).is_err());
    assert!(plan_window_quantize(&m, &geo, QuantSource::Mixed, rows(6, 9)).is_err());
}

/// The window geometry laid out at `0x4000_0000`, one weight type 8 and the default head dispatch.
struct MmvqFixture {
    geo: OriginalVerifyGeometry,
    m: LayoutMap,
    w: NativeWeight,
}

impl MmvqFixture {
    fn new() -> Self {
        let geo = test_geometry();
        Self { geo, m: LayoutMap::new(0x4000_0000, geo), w: NativeWeight { ty: 8, data: 0xAA00 } }
    }

    fn off(&self, name: &str) -> u64 {
        self.m.layout.span(name).unwrap().offset as u64
    }

    fn plan(&self, layer: usize, projection: Projection, r: Rows) -> Result<Launch> {
        let d = NativeHeadDispatch::default();
        plan_window_mmvq(
            &self.m,
            &self.geo,
            WindowProjectionSite { layer: layer, projection: projection, rows: r },
            &self.w,
            d,
        )
    }
}

fn check_gdn_mmvq_banks(f: &MmvqFixture) {
    // GDN layer 4 is the fourth GDN layer (index 3); the retained qkv bank has max_t rows per GDN layer
    let qkv = f.plan(4, Projection::GdnQkv, rows(3, 5)).unwrap();
    assert_eq!((qkv.entry, qkv.grid, qkv.block), ("head_n8_t2_large", [10240, 1, 1], [32, 4, 1]));
    assert_eq!(
        qkv.args,
        vec![
            A::P(0xAA00),
            A::P(0x4000_0000 + f.off("xq")),
            A::P(0x4000_0000 + f.off("qkv_L") + (3 * 8 + 3) as u64 * 10240 * 4),
            A::I32(2560),
            A::I32(10240)
        ]
    );
    let gate = f.plan(0, Projection::GdnGate, rows(0, 1)).unwrap();
    assert_eq!((gate.entry, gate.grid), ("head_n8_s0", [6144, 1, 1]));
    assert_eq!(gate.args[2], A::P(0x4000_0000 + f.off("z")));
    let out = f.plan(0, Projection::GdnOut, rows(0, 8)).unwrap();
    assert_eq!(out.args[3..], [A::I32(6144), A::I32(2560)]);
    assert_eq!(out.args[2], A::P(0x4000_0000 + f.off("bo")));
}

fn check_qsa_mmvq_banks(f: &MmvqFixture) {
    // QSA layer 3 (index 0)
    let q = f.plan(3, Projection::QsaQ, rows(1, 3)).unwrap();
    assert_eq!(q.args[2], A::P(0x4000_0000 + f.off("qfull") + 12288 * 4));
    assert_eq!(q.args[4], A::I32(12288));
    let k = f.plan(3, Projection::QsaK, rows(0, 8)).unwrap();
    assert_eq!(k.args[4], A::I32(512));
    assert_eq!(k.args[2], A::P(0x4000_0000 + f.off("kcur")));
    let o = f.plan(7, Projection::QsaOut, rows(0, 2)).unwrap();
    assert_eq!(o.args[3..], [A::I32(6144), A::I32(2560)]);
}

#[test]
fn window_mmvq_addresses_follow_the_original_output_banks() {
    let f = MmvqFixture::new();
    check_gdn_mmvq_banks(&f);
    check_qsa_mmvq_banks(&f);
    // a projection of the other layer kind is refused
    assert!(f.plan(3, Projection::GdnQkv, rows(0, 1)).is_err());
    assert!(f.plan(4, Projection::QsaK, rows(0, 1)).is_err());
    assert!(f.plan(4, Projection::GdnQkv, rows(0, 9)).is_err());
}

#[test]
fn native_matrix_sizes_are_row_bytes_times_rows() {
    assert_eq!(native_matrix_bytes(8, 2560, 10240).unwrap(), 2560 / 32 * 34 * 10240);
    assert_eq!(native_matrix_bytes(14, 6144, 2560).unwrap(), 6144 / 256 * 210 * 2560);
    assert!(native_matrix_bytes(8, 2570, 4).is_err());
    assert!(native_matrix_bytes(99, 2560, 4).is_err());
}
