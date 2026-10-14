//! Control-vector loading against `load_control_vectors` of `generate.cpp` (extracted verbatim, run on synthetic
//! control-vector GGUF files by `oracle/gen_cvec_golden.sh`).

mod common;

use common::{fixture, unhex};
use leleka_experimental_ref::cvec::{CvecMode, CvecOptions, load_control_vectors};

#[test]
fn tables_and_errors_match_the_original_loader() {
    let g = fixture("cvec_golden.json");
    let (layers, n, hc) = (g["n_layers"].as_i64().unwrap(), g["n_embd"].as_i64().unwrap(), g["hc"].as_i64().unwrap());
    let mut ok_cases = 0;
    let mut err_cases = 0;
    for c in g["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let o = &c["options"];
        let opts = CvecOptions {
            first: o["first"].as_i64().unwrap(),
            last: o["last"].as_i64().unwrap(),
            mode: if o["mode"].as_i64() == Some(0) { CvecMode::Project } else { CvecMode::Add },
            single: o["single"].as_i64().unwrap(),
        };
        let files: Vec<(String, Vec<u8>, f32)> = c["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| {
                (
                    f["label"].as_str().unwrap().to_string(),
                    unhex(f["bytes"].as_str().unwrap()),
                    f32::from_bits(f["scale"].as_u64().unwrap() as u32),
                )
            })
            .collect();
        let got = load_control_vectors(&files, layers, n, hc, &opts);
        if c["ok"].as_i64() == Some(1) {
            let t = got.unwrap_or_else(|e| panic!("{name}: {e}"));
            let bits = |k: &str| -> Vec<u32> { c[k].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect() };
            assert_eq!(t.dir.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), bits("dir"), "{name}: dir");
            assert_eq!(t.s.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), bits("s"), "{name}: s");
            assert_eq!(t.mode as i64, c["mode"].as_i64().unwrap(), "{name}");
            assert_eq!((t.first, t.last), (c["first"].as_i64().unwrap(), c["last"].as_i64().unwrap()), "{name}");
            assert_eq!(t.summary, c["summary"].as_str().unwrap(), "{name}");
            ok_cases += 1;
        } else {
            let e = got.expect_err(name);
            assert_eq!(e.to_string(), c["error"].as_str().unwrap(), "{name}");
            err_cases += 1;
        }
    }
    assert_eq!((ok_cases, err_cases), (7, 12));
}
