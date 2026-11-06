//! Tests of rope_plan_golden by topic (moved out of the test file by STRA-338): every_fixture_case_has_a_test, yarn_is_observably_different_from_none, strata_plan_cli_output_is_reproduced_exactly, kv_pool_bytes_match_the_originals_layer_cpp.

#[allow(unused_imports)]
use super::*;


#[test]
fn every_fixture_case_has_a_test() {
    let names: Vec<String> = cases()
        .iter()
        .map(|c| c["name"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(names.len(), 25);
}

#[test]
fn yarn_is_observably_different_from_none() {
    // the fixture would be vacuous if the scaled and unscaled tables were indistinguishable
    let cs = cases();
    let find = |n: &str| cs.iter().find(|c| c["name"] == n).unwrap().clone();
    let (a, b) = (find("none_default"), find("yarn_2"));
    assert_ne!(a["tables"][1]["cos_fnv1a64"], b["tables"][1]["cos_fnv1a64"]);
    assert_ne!(
        find("linear_2")["tables"][1]["cos_fnv1a64"],
        b["tables"][1]["cos_fnv1a64"]
    );
    // yarn with ext_factor 0 and a non-unit mscale path differs from linear only by the log term being off
    assert_eq!(find("yarn_ext0")["mscale"], find("linear_2")["mscale"]);
}

#[test]
fn strata_plan_cli_output_is_reproduced_exactly() {
    let root: Value = serde_json::from_str(PLAN_JSON).unwrap();
    assert_eq!(
        root["state_bytes_default"].as_u64().unwrap(),
        state_bytes(&Geometry::default()).unwrap()
    );
    let mut compared = 0;
    let mut closed = 0;
    let mut refused = 0;
    for run in root["cli"].as_array().unwrap() {
        let args: Vec<String> = run["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_str().unwrap().to_owned())
            .collect();
        let Some((exit, out, err)) = interpret_cli(&args) else {
            assert!(matches!(run["exit"].as_i64().unwrap(), 0 | 2), "{args:?}");
            continue;
        };
        assert_eq!(
            exit as i64,
            run["exit"].as_i64().unwrap(),
            "{args:?}: exit code"
        );
        assert_eq!(out, run["stdout"].as_str().unwrap(), "{args:?}: stdout");
        assert_eq!(err, run["stderr"].as_str().unwrap(), "{args:?}: stderr");
        compared += 1;
        if exit == 0 { closed += 1 } else { refused += 1 }
    }
    // the table must exercise both outcomes, or the comparison is vacuous
    assert!(
        compared >= 60 && closed >= 30 && refused >= 8,
        "{compared} {closed} {refused}"
    );
}

#[test]
fn kv_pool_bytes_match_the_originals_layer_cpp() {
    let root: Value = serde_json::from_str(PLAN_JSON).unwrap();
    let rows = root["kv_pool"].as_array().unwrap();
    assert!(rows.len() >= 80);
    for r in rows {
        let fmt = match r["format"].as_str().unwrap() {
            "fp16" => KvFormat::Fp16,
            "int8" => KvFormat::Int8,
            "q4_0" => KvFormat::Q4_0,
            "k8v4" => KvFormat::K8V4,
            "int8-keyless" => KvFormat::Int8Keyless,
            other => panic!("unknown format {other}"),
        };
        let s = KvShapes {
            n_head_kv: r["n_head_kv"].as_u64().unwrap(),
            head_dim: r["head_dim"].as_u64().unwrap(),
            page_size: r["page_size"].as_u64().unwrap(),
        };
        let got = kv_pool_bytes(&s, r["pages"].as_u64().unwrap(), fmt).unwrap();
        assert_eq!(got, r["bytes"].as_u64().unwrap(), "{r}");
    }
}
