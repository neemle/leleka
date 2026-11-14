//! Tests of control-vector tables: add mode sums scaled files, project mode stores unit vector and norm, loader
//! error wording, command-line value parsing, and GGUF files round-tripping through the parser.

use super::*;

fn vector(layers: &[(u32, [f32; 3])]) -> VectorFile {
    VectorFile {
        architecture: Some("controlvector".into()),
        model_hint: Some("qwen4exp".into()),
        tensors: layers
            .iter()
            .map(|(layer, values)| VectorTensor {
                name: format!("direction.{layer}"),
                kind: 0,
                elements: 3,
                values: values.to_vec(),
            })
            .collect(),
    }
}

#[test]
fn add_mode_sums_scaled_files() {
    let a = vector(&[(1, [1.0, 2.0, 3.0])]);
    let b = vector(&[(1, [10.0, 10.0, 10.0]), (2, [1.0, 0.0, 0.0])]);
    let tables = build_tables(
        &[("a".into(), a, 1.0), ("b".into(), b, 0.5)],
        4,
        3,
        Options::default(),
    )
    .unwrap();
    assert_eq!(&tables.dir[3..6], &[6.0, 7.0, 8.0]);
    assert_eq!(&tables.dir[6..9], &[0.5, 0.0, 0.0]);
    assert_eq!(tables.s, vec![0.0, 1.0, 1.0, 0.0]);
    assert_eq!(tables.summary, "add:1-3");
    assert_eq!(tables.steered, 2);
}

#[test]
fn project_mode_stores_the_unit_vector_and_its_norm() {
    let tables = build_tables(
        &[("a".into(), vector(&[(1, [3.0, 4.0, 0.0])]), 1.0)],
        2,
        3,
        Options {
            mode: Mode::Project,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(tables.s[1], 5.0);
    assert_eq!(&tables.dir[3..6], &[0.6f32, 0.8f32, 0.0]);
    assert_eq!(tables.summary, "project:1-1");
}

#[test]
fn loader_errors_use_the_engines_words() {
    let ok = vector(&[(1, [1.0, 1.0, 1.0])]);
    let not_cvec = VectorFile {
        architecture: Some("llama".into()),
        ..ok.clone()
    };
    assert_eq!(
        build_tables(&[("f".into(), not_cvec, 1.0)], 4, 3, Options::default()).unwrap_err(),
        "f: not a control vector GGUF (general.architecture is not 'controlvector')"
    );
    let none = VectorFile {
        tensors: vec![],
        ..ok.clone()
    };
    assert_eq!(
        build_tables(&[("f".into(), none, 1.0)], 4, 3, Options::default()).unwrap_err(),
        "f: no direction.<layer> tensors"
    );
    assert_empty_layer_range_is_refused(ok.clone());
    assert_missing_single_layer_is_refused(ok);
}

fn assert_empty_layer_range_is_refused(ok: VectorFile) {
    assert_eq!(
        build_tables(
            &[("f".into(), ok.clone(), 1.0)],
            4,
            3,
            Options {
                first: 3,
                last: 3,
                ..Default::default()
            }
        )
        .unwrap_err(),
        "the control vector has no direction in layers 3..3"
    );
}

fn assert_missing_single_layer_is_refused(ok: VectorFile) {
    assert_eq!(
        build_tables(
            &[("f".into(), ok, 1.0)],
            4,
            3,
            Options {
                mode: Mode::Project,
                single: 2,
                ..Default::default()
            }
        )
        .unwrap_err(),
        "--cvec-dir single:2: the vector has no direction for that layer"
    );
}

#[test]
fn cli_values_parse_like_the_engine() {
    assert_eq!(
        parse_scaled_list("a.gguf:0.5,C:\\v.gguf:-2").unwrap(),
        vec![("a.gguf".to_owned(), 0.5), ("C:\\v.gguf".to_owned(), -2.0)]
    );
    for bad in ["a.gguf", ":1", "a.gguf:", "a.gguf:x", "a.gguf:1x"] {
        assert!(parse_scaled_list(bad).is_err(), "{bad}");
    }
    assert_eq!(parse_dir("per-layer"), Ok(-1));
    assert_eq!(parse_dir("single:12"), Ok(12));
    assert!(parse_dir("every").is_err());
    assert_eq!(parse_mode("project"), Ok(Mode::Project));
    assert!(parse_mode("x").is_err());
}

#[test]
fn gguf_files_round_trip_through_the_parser() {
    let mut file = b"GGUF".to_vec();
    file.extend_from_slice(&3u32.to_le_bytes());
    file.extend_from_slice(&1u64.to_le_bytes());
    file.extend_from_slice(&1u64.to_le_bytes());
    let key = b"general.architecture";
    file.extend_from_slice(&(key.len() as u64).to_le_bytes());
    file.extend_from_slice(key);
    file.extend_from_slice(&8u32.to_le_bytes());
    file.extend_from_slice(&13u64.to_le_bytes());
    file.extend_from_slice(b"controlvector");
    let name = b"direction.1";
    file.extend_from_slice(&(name.len() as u64).to_le_bytes());
    file.extend_from_slice(name);
    file.extend_from_slice(&1u32.to_le_bytes());
    file.extend_from_slice(&2u64.to_le_bytes());
    file.extend_from_slice(&0u32.to_le_bytes());
    file.extend_from_slice(&0u64.to_le_bytes());
    while !file.len().is_multiple_of(32) {
        file.push(0);
    }
    file.extend_from_slice(&1.5f32.to_le_bytes());
    file.extend_from_slice(&(-2.0f32).to_le_bytes());
    let parsed = parse_gguf(&file).unwrap();
    assert_eq!(parsed.architecture.as_deref(), Some("controlvector"));
    assert_eq!(parsed.tensors[0].values, vec![1.5, -2.0]);
    assert!(parse_gguf(&file[..file.len() - 1]).is_err());
    assert!(parse_gguf(b"GGUX").is_err());
    assert!(parse_gguf(&[]).is_err());
}
