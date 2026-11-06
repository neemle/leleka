//! The KAB1 reader: the rule that refuses the whole directory, the JSON reader, the comparison and our trees.
use super::*;

#[test]
fn a_good_directory_verifies() {
    let t = TempDir::new();
    build(&t.0, &two_cases(), |_| {});
    let v = verify_dir(&t.0).unwrap();
    assert_eq!(v.cases.len(), 2);
    assert_eq!(v.file_count, 2 * 3 + 1);
    assert_eq!(v.manifest_sha256.len(), 64);
    assert_eq!(v.cases[0].in_sha256, sha_hex(&fs::read(t.0.join("case-42-42-r2.in")).unwrap()));
}

#[test]
fn a_flipped_byte_refuses_the_directory_and_names_the_file() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |_| {});
    let p = t.0.join(id("in"));
    let mut b = fs::read(&p).unwrap();
    b[IN_HEADER + 7] ^= 0x40;
    fs::write(&p, b).unwrap();
    let e = verify_dir(&t.0).unwrap_err();
    assert_eq!(e.file, "case-42-42-r1.in");
    assert!(e.reason.contains("sha256"), "{e}");
}

#[test]
fn a_truncated_file_refuses_the_directory_and_names_the_file() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |_| {});
    let p = t.0.join(id("cpp-avx2.out"));
    let b = fs::read(&p).unwrap();
    fs::write(&p, &b[..b.len() - 4]).unwrap();
    let e = verify_dir(&t.0).unwrap_err();
    assert_eq!(e.file, "case-42-42-r1.cpp-avx2.out");
    assert!(e.reason.contains("length"), "{e}");
}

#[test]
fn a_wrong_magic_is_refused() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |b| b[0] ^= 0xff);
    let e = verify_dir(&t.0).unwrap_err();
    assert_eq!(e.file, "case-42-42-r1.in");
    assert!(e.reason.contains("magic"), "{e}");
}

#[test]
fn a_wrong_version_is_refused() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |b| b[4] = 2);
    let e = verify_dir(&t.0).unwrap_err();
    assert_eq!(e.file, "case-42-42-r1.in");
    assert!(e.reason.contains("version"), "{e}");
}

#[test]
fn a_byte_count_that_disagrees_with_the_format_is_refused() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |b| {
        let wrong = (le32(b, 28) + 18).to_le_bytes();
        b[28..32].copy_from_slice(&wrong);
    });
    let e = verify_dir(&t.0).unwrap_err();
    assert_eq!(e.file, "case-42-42-r1.in");
    assert!(e.reason.contains("format-derived"), "{e}");
}

#[test]
fn a_non_finite_fp16_header_is_refused() {
    let t = TempDir::new();
    // the manifest records the hash of the mutated file, so only the FP16 rule can refuse it
    build(&t.0, &one_case(), |b| {
        let at = IN_HEADER + 18 * 3;
        b[at] = 0x00;
        b[at + 1] = 0x7c; // FP16 +inf
    });
    let e = verify_dir(&t.0).unwrap_err();
    assert_eq!(e.file, "case-42-42-r1.in");
    assert!(e.reason.contains("non-finite FP16"), "{e}");
}

#[test]
fn a_non_finite_activation_is_refused() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |b| {
        let at = b.len() - 4;
        b[at..].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    });
    let e = verify_dir(&t.0).unwrap_err();
    assert!(e.reason.contains("non-finite activation"), "{e}");
}

#[test]
fn a_missing_manifest_is_incomplete_and_named() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |_| {});
    fs::remove_file(t.0.join("manifest.json")).unwrap();
    let e = verify_dir(&t.0).unwrap_err();
    assert_eq!(e.file, "manifest.json");
    assert!(e.incomplete);
    assert!(e.to_string().contains("manifest.json"));
}

#[test]
fn an_extra_or_missing_file_refuses_the_directory() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |_| {});
    fs::write(t.0.join("stray.txt"), b"x").unwrap();
    assert_eq!(verify_dir(&t.0).unwrap_err().file, "stray.txt");
    fs::remove_file(t.0.join("stray.txt")).unwrap();
    fs::remove_file(t.0.join(id("cpp-avx512.out"))).unwrap();
    assert_eq!(verify_dir(&t.0).unwrap_err().file, "case-42-42-r1.cpp-avx512.out");
}

/// A case whose input header says its gate bytes are 4 GiB - 16, in a directory of its own.
fn lying_header_directory() -> TempDir {
    let t = TempDir::new();
    build(&t.0, &one_case(), |b| b[28..32].copy_from_slice(&(u32::MAX - 15).to_le_bytes()));
    t
}

/// The manifest cases of a synthetic directory.
fn manifest_cases(dir: &Path) -> Vec<CaseEntry> {
    let (_, cases, _) = parse_manifest(&parse_json(&fs::read(dir.join("manifest.json")).unwrap()).unwrap()).unwrap();
    cases
}

/// Through the file reader: manifest and file agree on a file whose header lies about its size, and a manifest that
/// declares an absurd length for a file is refused before a buffer too.
fn lying_header_through_the_reader() {
    let t = lying_header_directory();
    BUFFERS.with(|c| c.set(0));
    let cases = manifest_cases(&t.0);
    let e = read_case_in(&t.0, &cases[0]).err().unwrap();
    assert!(e.reason.contains("format-derived"), "{e}");
    assert_eq!(BUFFERS.with(Cell::get), 0, "a buffer was taken before the header was validated");
    let mut lying = cases[0].clone();
    lying.in_bytes = u64::MAX;
    assert!(read_case_in(&t.0, &lying).unwrap_err().reason.contains("differs from the manifest"));
    assert_eq!(BUFFERS.with(Cell::get), 0);
}

#[test]
fn an_absurd_length_is_refused_without_taking_a_buffer() {
    // header says gate_bytes = 4 GiB - 16; the pure header check refuses it before any buffer exists
    let mut h = [0u8; IN_HEADER];
    h.copy_from_slice(&in_file(42, 42, 1)[..IN_HEADER]);
    h[28..32].copy_from_slice(&(u32::MAX - 15).to_le_bytes());
    BUFFERS.with(|c| c.set(0));
    assert!(validate_in_header(&h, 1 << 20).unwrap_err().contains("format-derived"));
    assert_eq!(BUFFERS.with(Cell::get), 0);
    lying_header_through_the_reader();
    // the good path takes exactly one buffer per file
    let g = TempDir::new();
    build(&g.0, &one_case(), |_| {});
    BUFFERS.with(|c| c.set(0));
    read_case_in(&g.0, &manifest_cases(&g.0)[0]).unwrap();
    assert_eq!(BUFFERS.with(Cell::get), 1);
}

#[test]
fn a_tolerance_needs_basis_metric_and_a_time_before_the_reference_run() {
    let ok = "{\"value\": 0.003, \"metric\": \"max_abs_error_over_max_abs_reference\", \"basis\": \"order-only \
              difference\", \"basis_written_utc\": \"2026-10-28T10:00:00Z\"}";
    let t = TempDir::new();
    build(&t.0, &[Spec { gu: 42, down: 42, rows: 1, tolerance: Some(ok) }], |_| {});
    let v = verify_dir(&t.0).unwrap();
    assert_eq!(v.cases[0].tolerance.as_ref().unwrap().value, 0.003);
    for (bad, why) in [
        (ok.replace("0.003", "0"), "positive"),
        (ok.replace("max_abs_error_over_max_abs_reference", "ulp"), "metric"),
        (ok.replace("order-only difference", " "), "basis"),
        (ok.replace("2026-10-28T10:00:00Z", "2026-10-28T20:00:00Z"), "after the reference run"),
    ] {
        let leaked: &'static str = Box::leak(bad.into_boxed_str());
        let d = TempDir::new();
        build(&d.0, &[Spec { gu: 42, down: 42, rows: 1, tolerance: Some(leaked) }], |_| {});
        let e = verify_dir(&d.0).unwrap_err();
        assert_eq!(e.file, "manifest.json");
        assert!(e.reason.contains(why), "{why}: {e}");
    }
}

#[test]
fn the_json_reader_handles_the_manifest_forms_and_refuses_the_rest() {
    let j = parse_json(b"{\"a\": [1, -2.5e3, true, null, \"x\\n\\u00e9\\ud83d\\ude00\"], \"b\": {}}").unwrap();
    assert_eq!(
        j.get("a"),
        Some(&Json::Arr(vec![
            Json::Num("1".into()),
            Json::Num("-2.5e3".into()),
            Json::Bool(true),
            Json::Null,
            Json::Str("x\n\u{e9}\u{1f600}".into())
        ]))
    );
    assert_eq!(parse_json(b"{\"s\": 18446744073709551615}").unwrap().uint("s").unwrap(), u64::MAX);
    for bad in [
        "{\"a\": 1, \"a\": 2}",
        "{\"a\": 1,}",
        "[1 2]",
        "{\"a\": \"\\ud800\"}",
        "{} x",
        "",
        "{\"a\": 01x}",
        "\"\u{1}\"",
    ] {
        assert!(parse_json(bad.as_bytes()).is_err(), "{bad}");
    }
    assert!(parse_json("[".repeat(40).as_bytes()).is_err());
}

#[test]
fn bitwise_compare_sees_signed_zero_and_one_ulp_and_tolerance_is_normalised() {
    let a = [1.0f32.to_bits(), 0.0f32.to_bits(), 2.0f32.to_bits()];
    assert!(compare_bits(&a, &a, None).equal());
    let neg0 = [1.0f32.to_bits(), (-0.0f32).to_bits(), 2.0f32.to_bits()];
    let o = compare_bits(&neg0, &a, None);
    assert_eq!((o.mismatches, o.first_mismatch), (1, Some((1, (-0.0f32).to_bits(), 0.0f32.to_bits()))));
    let ulp = [1.0f32.to_bits(), 0.0f32.to_bits(), 2.0f32.to_bits() + 1];
    assert_eq!(compare_bits(&ulp, &a, None).mismatches, 1);
    let tol = Tolerance { value: 1e-6, basis: "test".into(), basis_written_utc: "2026-01-01T00:00:00Z".into() };
    assert!(compare_bits(&ulp, &a, Some(&tol)).equal());
    let far = [1.0f32.to_bits(), 0.0f32.to_bits(), 2.1f32.to_bits()];
    assert_eq!(compare_bits(&far, &a, Some(&tol)).mismatches, 1);
    assert_eq!(compare_bits(&a[..2], &a, None).mismatches, 1);
}

/// Runs the first case of a verified directory twice on one pool; the output of the first call.
fn run_case_twice(v: &Verified) -> Vec<f32> {
    let case = read_case_in(&v.dir, &v.cases[0]).unwrap();
    let mut pool = DirectCpuPool::new(1).unwrap();
    let first = compute_case(&mut pool, &case).unwrap();
    let second = compute_case(&mut pool, &case).unwrap();
    assert_eq!(first.len(), H);
    assert!(
        first.iter().zip(&second).all(|(a, b)| a.to_bits() == b.to_bits()),
        "the same case twice must be bit-identical"
    );
    first
}

/// The record of the comparison of our output with itself is well formed.
fn assert_synthetic_record(v: &Verified, outcome: &Outcome) {
    let json = record_json(&RecordInput {
        record_id: "kab1-synthetic-r".into(),
        created_utc: "2026-10-28T20:00:00Z".into(),
        run_started_utc: "2026-10-28T19:59:00Z".into(),
        machine_role: "m\"1".into(),
        cpu_model: "cpu".into(),
        os: "os".into(),
        ours_compiler: "rustc".into(),
        ours_version: "rustc 1.99.0".into(),
        ours_triple: "x86_64-unknown-linux-gnu".into(),
        ours_flags: "f".into(),
        tree: "avx2",
        verified: v,
        case: &v.cases[0],
        pin_cpu: 0,
        sibling_idle: true,
        outcome,
    });
    let rec = parse_json(json.as_bytes()).unwrap();
    assert_record_keys(&rec, "");
    assert_eq!(rec.req("equality").unwrap().str("verdict").unwrap(), "EQUAL");
    assert_eq!(rec.req("machine").unwrap().str("machine_role").unwrap(), "m\"1");
    assert_eq!(rec.str("kab1_manifest_sha256").unwrap(), v.manifest_sha256);
}

#[test]
fn our_trees_run_on_a_verified_synthetic_case_and_the_record_is_well_formed() {
    let t = TempDir::new();
    build(&t.0, &one_case(), |_| {});
    let v = verify_dir(&t.0).unwrap();
    let first = run_case_twice(&v);
    let path = t.0.join("ours.rust-avx2.out");
    write_out(&path, 1, "avx2", &first).unwrap();
    let back = read_out(&path, "ours.rust-avx2.out", 1, "avx2", None).unwrap();
    assert_eq!(back, first.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_synthetic_record(&v, &compare_bits(&back, &back, None));
}
