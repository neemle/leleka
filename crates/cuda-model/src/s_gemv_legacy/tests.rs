//! Tests that pin the legacy S-GEMV model: golden cases match the shim-executed kernels bit for bit,
//! pack/unpack and FP16 round-trips, kernel entry names against the CUDA source, and launch plans with refusals.

use super::*;
use serde_json::Value;

fn golden() -> Value {
    serde_json::from_str(driver_source!("oracle/fixtures/s_gemv_legacy_golden.json")).unwrap()
}
fn u8s(v: &Value) -> Vec<u8> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect()
}
fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}
fn form(c: &Value) -> SForm {
    SForm {
        code_bits: c["bits"].as_i64().unwrap() as i32,
        code_bias: c["bias"].as_i64().unwrap() as i32,
        group_elems: c["group"].as_i64().unwrap() as i32,
        codebook: if c["codebook"].as_i64().unwrap() == 1 { Codebook::Iq4Nl } else { Codebook::Affine },
        has_offset: c["has_offset"].as_i64().unwrap() == 1,
        act_kind: 0,
    }
}
fn bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}[{i}]: model {x} vs shim-kernel {y}");
    }
}

fn check_fp16_case(w: &Weights, c: &Value, name: &str, exact: bool) {
    // fp16 activations
    let x: Vec<f32> = c["x"].as_array().unwrap().iter().map(|v| f16_to_f32(v.as_u64().unwrap() as u16)).collect();
    let y = f32s(&c["y_fp16"]);
    bits_eq(&split_f32(w, &x, 64), &y, &format!("{name} split64"));
    if exact {
        // every order is exact: the naive kernel, the FP64 spec and the split kernel coincide
        bits_eq(&naive_f32(w, &x), &y, &format!("{name} naive"));
        let r: Vec<f32> = reference_f64(w, &x).iter().map(|&v| v as f32).collect();
        bits_eq(&r, &y, &format!("{name} f64"));
    }
}

fn check_q8k_case(w: &Weights, c: &Value, name: &str) {
    // Q8_K activations (4- and 8-bit forms with n_in % 256 == 0)
    let q8k = u8s(&c["q8k"]);
    if w.form.code_bits != 2 && !q8k.is_empty() {
        let a = q8k_dequant(&q8k, w.n_in);
        bits_eq(&q8_split_f32(w, &a), &f32s(&c["y_q8k"]), &format!("{name} q8k split"));
    }
}

fn check_q80_case(w: &Weights, c: &Value, name: &str, exact: bool) {
    // Q8_0 activations (the S2 entry is s2_gemv_q8, whose tree is the quad kernel's)
    let q80 = u8s(&c["q80"]);
    if !q80.is_empty() {
        let a = q8_0_dequant(&q80, w.n_in);
        let y80 = f32s(&c["y_q80"]);
        if w.form.code_bits != 2 {
            bits_eq(&q8_split_f32(w, &a), &y80, &format!("{name} q8_0 split"));
        } else {
            assert!(exact);
            let r: Vec<f32> = reference_f64(w, &a).iter().map(|&v| v as f32).collect();
            bits_eq(&r, &y80, &format!("{name} s2_gemv_q8"));
        }
    }
}

#[test]
fn golden_cases_match_the_shim_executed_kernels_bit_for_bit() {
    let g = golden();
    let mut checked = 0;
    for c in g["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let f = form(c);
        let (n_in, n_out) = (c["n_in"].as_u64().unwrap() as usize, c["n_out"].as_u64().unwrap() as usize);
        let codes = u8s(&c["codes"]);
        let scales = f32s(&c["scales"]);
        let offset = if f.has_offset { Some(f32s(&c["offset"])) } else { None };
        let w = Weights { codes: &codes, scales: &scales, offset: offset.as_deref(), form: f, n_in, n_out };
        let exact = c["exact"].as_i64().unwrap() == 1;
        check_fp16_case(&w, c, name, exact);
        check_q8k_case(&w, c, name);
        check_q80_case(&w, c, name, exact);
        checked += 1;
    }
    assert_eq!(checked, 8);
}

#[test]
fn pack_unpack_roundtrip_all_widths() {
    for bits in [2u32, 4, 8] {
        let raw: Vec<u8> = (0..64u32).map(|i| ((i * 37 + 5) & ((1 << bits) - 1)) as u8).collect();
        let packed = pack_codes(&raw, bits);
        assert_eq!(packed.len(), 64 * bits as usize / 8);
        for (e, &r) in raw.iter().enumerate() {
            assert_eq!(code_at(&packed, bits, e), r as u32);
        }
    }
}

#[test]
fn f16_conversion_covers_normal_subnormal_and_special() {
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert!(f16_to_f32(0x7c00).is_infinite());
    assert!(f16_to_f32(0x7e00).is_nan());
}

fn assert_every_entry_in_source(src: &str) {
    for e in Kernel::ALL_ENTRIES {
        // macro-expanded entries are checked above through their invocations; the explicit ones by name
        let direct = src.contains(&format!("void {e}("));
        let via_macro = e.starts_with("leleka_s_gemv_") && !e.contains("q8k_split") && !e.contains("q8_0_split");
        let split = (e.contains("q8k_split") || e.contains("q8_0_split"))
            && src.contains(&format!("LELEKA_S_GEMV_Q8_SPLIT({e},"));
        assert!(direct || via_macro || split, "entry {e} not found in s_gemv_legacy.cu");
    }
}

#[test]
fn cuda_source_carries_the_codebook_and_every_entry() {
    let src = driver_source!("src/s_gemv_legacy.cu");
    let table = IQ4NL.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
    let squashed: String = src.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(squashed.contains(&format!("kIq4Nl[16] = {{{table}}};")), "codebook drifted from s_gemv.cu");
    for b in [2, 4, 8] {
        assert!(src.contains(&format!("LELEKA_S_GEMV({b})")) && src.contains(&format!("LELEKA_S_GEMV_SPLIT({b})")));
    }
    for b in [4, 8] {
        assert!(src.contains(&format!("LELEKA_S_GEMV_Q8K({b})")));
    }
    assert_every_entry_in_source(src);
    // the s2_gemv_fast code table was generated: row b is [(b>>2k & 3) - 1 for k in 0..4]
    assert!(src.contains("{-1.0f, -1.0f, -1.0f, -1.0f},"));
    assert!(src.contains("{2.0f, 2.0f, 2.0f, 2.0f}\n};"));
    assert!(src.contains("{0.0f, -1.0f, -1.0f, -1.0f},"));
}

#[test]
fn entry_names_are_distinct_and_match_kernel_enum() {
    let mut all: Vec<&str> = Kernel::ALL_ENTRIES.to_vec();
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 17);
    assert_eq!(Kernel::SGemv(8).entry(), "leleka_s_gemv_8");
    assert_eq!(Kernel::SGemvQ80Split(4).entry(), "leleka_s_gemv_q8_0_split_4");
    assert_eq!(Kernel::S2GemvFastUnstaged.entry(), "leleka_s2_gemv_fast_unstaged");
}

fn s4() -> SForm {
    SForm { code_bits: 4, code_bias: -8, group_elems: 32, codebook: Codebook::Affine, has_offset: false, act_kind: 0 }
}

#[test]
fn plan_s_gemv_geometry_and_refusals() {
    let p = plan_s_gemv(2560, 10240, &s4(), false).unwrap().unwrap();
    assert_eq!(p.kernel, Kernel::SGemv(4));
    assert_eq!(p.launch, Launch { grid: [80, 1, 1], block: [128, 1, 1], dynamic_shared: 0 });
    assert_eq!(plan_s_gemv(0, 5, &s4(), false), Ok(None));
    assert_eq!(plan_s_gemv(2560, 0, &s4(), false), Ok(None));
    assert_eq!(
        plan_s_gemv(100, 8, &s4(), false),
        Err(Error::NInNotGroupMultiple { who: "s_gemv", n_in: 100, group: 32 })
    );
    let mut f = s4();
    f.has_offset = true;
    assert_eq!(plan_s_gemv(64, 8, &f, false), Err(Error::OffsetMissing { who: "s_gemv" }));
    assert!(plan_s_gemv(64, 8, &f, true).is_ok());
    f.code_bits = 3;
    assert_eq!(plan_s_gemv(64, 8, &f, true), Err(Error::UnsupportedCodeBits { who: "s_gemv", bits: 3 }));
    assert_eq!(
        Error::NInNotGroupMultiple { who: "s_gemv", n_in: 100, group: 32 }.message(),
        "s_gemv: n_in 100 is not a multiple of group_elems 32"
    );
}

#[test]
fn plan_split_uses_a_row_per_block_and_shift_group() {
    let f = SForm { code_bits: 2, code_bias: -1, group_elems: 64, ..SForm::default() };
    let p = plan_s_gemv_split(2560, 640, &f, 64, false).unwrap().unwrap();
    assert_eq!(p.kernel, Kernel::SGemvSplit(2));
    assert_eq!(p.group_shift, 6);
    assert_eq!(p.launch, Launch { grid: [640, 1, 1], block: [64, 1, 1], dynamic_shared: 256 });
    for t in [0, 3, 2048, -1] {
        assert_eq!(
            plan_s_gemv_split(2560, 640, &f, t, false),
            Err(Error::ThreadsPerRow { who: "s_gemv_split", threads: t })
        );
    }
    let odd = SForm { group_elems: 48, ..f };
    assert_eq!(
        plan_s_gemv_split(2560, 8, &odd, 32, false),
        Err(Error::GroupNotPowerOfTwo { who: "s_gemv_split", group: 48 })
    );
    let two = SForm { group_elems: 2, ..f };
    assert_eq!(
        plan_s_gemv_split(64, 8, &two, 32, false),
        Err(Error::GroupNotMultiple { who: "s_gemv_split", group: 2, multiple: 4 })
    );
    // stricter than the Original: n_in must be a group multiple
    assert!(plan_s_gemv_split(2562, 8, &f, 32, false).is_err());
}

fn assert_q8k_plans(f: &SForm) {
    let p = plan_s_gemv_q8k_split(2560, 10240, f).unwrap().unwrap();
    assert_eq!(p.launch, Launch { grid: [1280, 1, 1], block: [256, 1, 1], dynamic_shared: 0 });
    assert_eq!(p.group_shift, 5);
    assert_eq!(plan_s_gemv_q8k(2560, 10240, f).unwrap().unwrap().launch.grid, [80, 1, 1]);
    // 640 is a multiple of 32 but not of 256: only the Q8_0 kernel serves ffn_down_shexp
    assert_eq!(
        plan_s_gemv_q8k_split(640, 2560, f),
        Err(Error::NInNotBlockMultiple { who: "s_gemv_q8k_split", n_in: 640, block: 256 })
    );
}

fn assert_q8_0_plans(f: &SForm) {
    let p0 = plan_s_gemv_q8_0_split(640, 2560, f).unwrap().unwrap();
    assert_eq!(p0.kernel, Kernel::SGemvQ80Split(4));
    assert_eq!(p0.launch.grid, [320, 1, 1]);
    assert_eq!(
        plan_s_gemv_q8_0_split(100, 8, f),
        Err(Error::NInNotBlockMultiple { who: "s_gemv_q8_0_split", n_in: 100, block: 32 })
    );
    let g8 = SForm { group_elems: 8, ..*f };
    assert_eq!(
        plan_s_gemv_q8_0_split(640, 8, &g8),
        Err(Error::GroupNotMultiple { who: "s_gemv_q8_0_split", group: 8, multiple: 16 })
    );
}

#[test]
fn plan_q8_kernels_enforce_the_activation_contract() {
    let f = SForm {
        code_bits: 4,
        code_bias: 0,
        group_elems: 32,
        codebook: Codebook::Iq4Nl,
        has_offset: false,
        act_kind: 1,
    };
    assert_q8k_plans(&f);
    assert_q8_0_plans(&f);
    let s2 = SForm { code_bits: 2, ..f };
    assert!(matches!(plan_s_gemv_q8k(256, 8, &s2), Err(Error::NoActivationContract { bits: 2, .. })));
    assert!(matches!(plan_s_gemv_q8k_split(256, 8, &s2), Err(Error::NoActivationContract { bits: 2, .. })));
    assert!(matches!(plan_s_gemv_q8_0_split(256, 8, &s2), Err(Error::NoActivationContract { bits: 2, .. })));
}

#[test]
fn plan_s2_kernels() {
    assert_eq!(
        plan_s2_gemv(2560, 300).unwrap().unwrap().launch,
        Launch { grid: [3, 1, 1], block: [128, 1, 1], dynamic_shared: 0 }
    );
    assert!(plan_s2_gemv(100, 8).is_err());
    let q = plan_s2_gemv_quads(2560, 640, 32).unwrap().unwrap();
    assert_eq!(q.launch, Launch { grid: [640, 1, 1], block: [32, 1, 1], dynamic_shared: 128 });
    assert_eq!(
        plan_s2_gemv_quads(6, 8, 32),
        Err(Error::NInNotBlockMultiple { who: "s2_gemv_quads", n_in: 6, block: 4 })
    );
    assert!(plan_s2_gemv_quads(64, 8, 24).is_err());
    assert_eq!(plan_s2_gemv_q8(640, 8, 64).unwrap().unwrap().launch.dynamic_shared, 256);
    assert!(plan_s2_gemv_q8(96, 8, 64).is_err());
    let st = plan_s2_gemv_fast(2560, 640, 64, true).unwrap().unwrap();
    assert_eq!(st.kernel, Kernel::S2GemvFastStaged);
    assert_eq!(st.launch.dynamic_shared, 8192 + 256);
    let un = plan_s2_gemv_fast(2560, 640, 64, false).unwrap().unwrap();
    assert_eq!((un.kernel, un.launch.dynamic_shared), (Kernel::S2GemvFastUnstaged, 256));
    assert_eq!(plan_s2_gemv_fast(8192, 8, 64, true), Err(Error::StagingLimit { n_in: 8192 }));
    assert!(plan_s2_gemv_fast(8192, 8, 64, false).is_ok());
}

#[test]
fn grid_overflow_is_refused_not_truncated() {
    let f = SForm { code_bits: 2, ..SForm::default() };
    let big = (u32::MAX as i64) + 1;
    assert!(matches!(plan_s_gemv_split(64, big, &f, 32, false), Err(Error::GridTooLarge { .. })));
}
