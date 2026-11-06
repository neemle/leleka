//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn cfg(modes: &[Mode], resident: i64) -> ExperimentalConfig {
    let mut opt_in = OptIn::default();
    for m in modes {
        opt_in = opt_in.with(*m);
    }
    ExperimentalConfig {
        opt_in,
        kv_resident: resident,
        ..Default::default()
    }
}

#[test]
fn default_is_off_and_changes_nothing() {
    let c = ExperimentalConfig::default();
    assert!(c.is_off());
    assert_eq!(plan(&c), Ok(None));
    assert_eq!(mode_digest("sha256:abc", &c), "sha256:abc");
    assert_eq!(ensure_consumed(&None), Ok(()));
    // stray values without their mode are refused, not ignored
    assert!(
        plan(&ExperimentalConfig {
            kv_resident: 8,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        plan(&ExperimentalConfig {
            control_vectors: vec![("a".into(), 1.0)],
            ..Default::default()
        })
        .is_err()
    );
}

#[test]
fn each_mode_selects_the_originals_format_and_programs() {
    let p = plan(&cfg(&[Mode::KvQ40], 0)).unwrap().unwrap();
    assert_eq!(p.format, Some(KvFormat::Q4_0));
    assert_eq!(p.programs, [Program::KvQ4, Program::QsaAttn]);
    let p = plan(&cfg(&[Mode::KvK8V4], 0)).unwrap().unwrap();
    assert_eq!(p.format, Some(KvFormat::K8V4));
    assert_eq!(p.programs, [Program::KvQ4, Program::KvQ8, Program::QsaAttn]);
    let p = plan(&cfg(&[Mode::KvRotatedInt8], 0)).unwrap().unwrap();
    assert_eq!(p.format, Some(KvFormat::Int8Rotated));
    let p = plan(&cfg(&[Mode::KeylessVOnly], 0)).unwrap().unwrap();
    assert_eq!(p.format, Some(KvFormat::Int8Keyless));
    assert_eq!(
        p.programs,
        [Program::Keyless, Program::KvQ8, Program::QsaAttn]
    );
    let p = plan(&cfg(&[Mode::KvQ40, Mode::KvStreamed], 20_480))
        .unwrap()
        .unwrap();
    assert!(p.streamed);
    assert_eq!(
        p.programs,
        [Program::KvQ4, Program::QsaAttn, Program::KvStream]
    );
    let mut c = cfg(&[Mode::ControlVectors], 0);
    c.control_vectors.push(("v.gguf".into(), 1.0));
    let p = plan(&c).unwrap().unwrap();
    assert_eq!(
        (p.format, p.programs.as_slice()),
        (None, &[Program::Cvec][..])
    );
}

#[test]
fn exclusions_follow_the_originals_selection_rules() {
    let bad = |modes: &[Mode], resident| plan(&cfg(modes, resident)).unwrap_err();
    assert!(
        bad(&[Mode::KvQ40, Mode::KvK8V4], 0)
            .to_string()
            .contains("exclusive")
    );
    assert!(
        bad(&[Mode::KvRotatedInt8, Mode::KvQ40], 0)
            .to_string()
            .contains("exclusive")
    );
    assert!(
        bad(&[Mode::KeylessVOnly, Mode::KvQ40], 0)
            .to_string()
            .contains("keyless requires INT8")
    );
    assert!(
        bad(&[Mode::KeylessVOnly, Mode::KvRotatedInt8], 0)
            .to_string()
            .contains("keyless requires INT8")
    );
    assert!(
        bad(&[Mode::KvK8V4, Mode::KvStreamed], 4096)
            .to_string()
            .contains("k8v4 does not support")
    );
    assert!(
        bad(&[Mode::KvStreamed], 0)
            .to_string()
            .contains("kv-streamed needs")
    );
    assert!(
        bad(&[Mode::KvQ40], 4096)
            .to_string()
            .contains("kv-streamed needs")
    );
    assert!(
        bad(&[Mode::ControlVectors], 0)
            .to_string()
            .contains("control-vectors needs")
    );
    // keyless streams (the Original's V-only stream format)
    assert!(
        plan(&cfg(&[Mode::KeylessVOnly, Mode::KvStreamed], 20_480))
            .unwrap()
            .is_some()
    );
}

#[test]
fn pool_bytes_use_the_originals_per_cell_sizes() {
    let p = plan(&cfg(&[Mode::KvQ40], 0)).unwrap().unwrap();
    assert_eq!(pool_bytes(&p, 100), Some(100 * 4 * 576 + 64));
    let p = plan(&cfg(&[Mode::KvK8V4], 0)).unwrap().unwrap();
    assert_eq!(pool_bytes(&p, 100), Some(100 * 4 * 816 + 64));
    let p = plan(&cfg(&[Mode::KeylessVOnly], 0)).unwrap().unwrap();
    assert_eq!(pool_bytes(&p, 100), Some(100 * 4 * 528 + 64));
}

#[test]
fn digest_binds_modes_values_and_files() {
    let a = mode_digest("sha256:abc", &cfg(&[Mode::KvQ40], 0));
    let b = mode_digest("sha256:abc", &cfg(&[Mode::KvK8V4], 0));
    let c = mode_digest("sha256:abd", &cfg(&[Mode::KvQ40], 0));
    let d = mode_digest("sha256:abc", &cfg(&[Mode::KvQ40, Mode::KvStreamed], 4096));
    let e = mode_digest("sha256:abc", &cfg(&[Mode::KvQ40, Mode::KvStreamed], 8192));
    let mut all = vec![a.clone(), b, c, d, e];
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 5);
    assert!(a.starts_with("sha256:") && a.len() == 7 + 64 && a != "sha256:abc");
    let mut f1 = cfg(&[Mode::ControlVectors], 0);
    f1.control_vectors.push(("a.gguf".into(), 1.0));
    let mut f2 = f1.clone();
    f2.control_vectors[0].1 = 0.5;
    assert_ne!(mode_digest("x", &f1), mode_digest("x", &f2));
}

#[test]
fn an_enabled_mode_is_refused_until_the_forward_pass_consumes_it() {
    let p = plan(&cfg(&[Mode::KvQ40], 0)).unwrap();
    assert!(matches!(
        ensure_consumed(&p),
        Err(ExperimentalError::Unsupported(_))
    ));
}

#[test]
fn control_vector_files_are_validated_at_load() {
    let mut c = cfg(&[Mode::ControlVectors], 0);
    c.control_vectors
        .push((PathBuf::from("/nonexistent/leleka-cvec.gguf"), 1.0));
    assert_eq!(
        load_control_vector_tables(&c, 6, 40, 4),
        Err(ExperimentalError::Invalid(
            "control-vector file cannot be opened"
        ))
    );
    // a real (tiny, invalid) file is rejected by the Original's GGUF checks
    let dir = std::env::temp_dir().join(format!("leleka-cvec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bad.gguf");
    std::fs::write(&path, b"not a gguf").unwrap();
    c.control_vectors[0].0 = path;
    assert_eq!(
        load_control_vector_tables(&c, 6, 40, 4),
        Err(ExperimentalError::Invalid(
            "control-vector file or options rejected"
        ))
    );
    std::fs::remove_dir_all(&dir).ok();
}
