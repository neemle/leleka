//! The control-vector loader against the Original's `load_control_vectors` compiled verbatim on the host
//! (fixture from `oracle/build_oracle.sh`): same tables bit for bit, same error text.

use leleka_serving_policy::cvec::{Mode, Options, build_tables, parse_gguf};
use serde_json::Value;

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

#[test]
fn tables_and_errors_equal_the_engines_loader() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/cvec_oracle.json")).unwrap();
    let layers = fixture["n_layers"].as_u64().unwrap() as usize;
    let width = fixture["n_embd"].as_u64().unwrap() as usize;
    let blobs: Vec<Vec<u8>> = fixture["blobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| unhex(b.as_str().unwrap()))
        .collect();
    let (mut loaded, mut refused) = (0, 0);
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut files = Vec::new();
        for entry in case["files"].as_array().unwrap() {
            let blob = entry[0].as_u64().unwrap() as usize;
            let scale = f32::from_bits(entry[1].as_u64().unwrap() as u32);
            files.push((
                format!("FILE{blob}"),
                parse_gguf(&blobs[blob]).unwrap_or_else(|e| panic!("{name}: {e}")),
                scale,
            ));
        }
        let options = Options {
            first: case["first"].as_i64().unwrap() as i32,
            last: case["last"].as_i64().unwrap() as i32,
            mode: if case["mode"] == "project" {
                Mode::Project
            } else {
                Mode::Add
            },
            single: case["single"].as_i64().unwrap() as i32,
        };
        let got = build_tables(&files, layers, width, options);
        if case["ok"].as_bool().unwrap() {
            let tables = got.unwrap_or_else(|e| panic!("{name}: unexpected error {e}"));
            let bits = |values: &[f32]| -> Vec<u64> {
                values.iter().map(|v| u64::from(v.to_bits())).collect()
            };
            let want = |key: &str| -> Vec<u64> {
                case["up"][key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect()
            };
            assert_eq!(bits(&tables.dir), want("dir_bits"), "{name}: dir");
            assert_eq!(bits(&tables.s), want("s_bits"), "{name}: s");
            assert_eq!(
                tables.first as i64,
                case["up"]["first"].as_i64().unwrap(),
                "{name}"
            );
            assert_eq!(
                tables.last as i64,
                case["up"]["last"].as_i64().unwrap(),
                "{name}"
            );
            assert_eq!(
                tables.mode == Mode::Project,
                case["up"]["mode"].as_i64().unwrap() == 0,
                "{name}"
            );
            assert_eq!(tables.summary, case["summary"].as_str().unwrap(), "{name}");
            loaded += 1;
        } else {
            assert_eq!(got.unwrap_err(), case["err"].as_str().unwrap(), "{name}");
            refused += 1;
        }
    }
    assert!(
        loaded >= 14 && refused >= 8,
        "{loaded} loaded, {refused} refused"
    );
}
