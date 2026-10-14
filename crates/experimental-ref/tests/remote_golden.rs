//! The second-GPU expert tier against the Original's decision code (`oracle/gen_remote_golden.sh` extracts the
//! selection, slot sizing, claim bookkeeping, grouping, RemoteMeta packing and result scatter of
//! `remote_experts.cpp` verbatim and runs them on the host).

mod common;

use common::fixture;
use leleka_experimental_ref::remote_experts::{ExpertSizes, H, RemoteError, RemoteMeta, plan_open, dispatch, scatter};
use serde_json::Value;

const LAYERS: usize = 6;
const EXPERTS: usize = 24;

fn ints(v: &Value) -> Vec<i64> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
}

fn sizes_of(c: &Value) -> ExpertSizes {
    ExpertSizes {
        native: c["native"].as_i64() == Some(1),
        max_blob: c["max_blob"].as_u64().unwrap(),
        blob_bytes: c["blobs"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect(),
    }
}

fn open_case(c: &Value) -> (leleka_experimental_ref::remote_experts::RemotePlan, Vec<u8>) {
    let primary: Vec<u8> = ints(&c["primary"]).iter().map(|&x| x as u8).collect();
    let mut claimed: Vec<u8> = ints(&c["claimed_in"]).iter().map(|&x| x as u8).collect();
    let ranked: Vec<(i32, i32)> = c["ranked"].as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32)).collect();
    let has = |l: i32, e: i32| primary[l as usize * EXPERTS + e as usize] != 0;
    let plan = plan_open(1, 2, u64::MAX / 2, c["slots"].as_i64().unwrap() as i32, LAYERS as i64, EXPERTS as i64, &ranked, &has, &mut claimed, &sizes_of(c)).unwrap();
    (plan, claimed)
}

#[test]
fn selection_sizing_and_claims_match_open() {
    let g = fixture("remote_golden.json");
    let cases = g["open"].as_array().unwrap();
    assert_eq!(cases.len(), 40);
    for (n, c) in cases.iter().enumerate() {
        let (plan, claimed) = open_case(c);
        let want: Vec<(i32, i32)> = c["selected"].as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32)).collect();
        assert_eq!(plan.selected, want, "case {n}: selected");
        assert_eq!(plan.needed_bytes, c["needed"].as_u64().unwrap(), "case {n}: needed");
        assert_eq!(plan.layers_present.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(), ints(&c["layers_present"]), "case {n}: layers");
        assert_eq!(claimed.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(), ints(&c["claimed_out"]), "case {n}: claimed");
    }
}

#[test]
fn memory_check_is_inclusive_and_refusal_keeps_claims() {
    let g = fixture("remote_golden.json");
    let c = &g["open"][3];
    let (plan, _) = open_case(c);
    let primary: Vec<u8> = ints(&c["primary"]).iter().map(|&x| x as u8).collect();
    let ranked: Vec<(i32, i32)> = c["ranked"].as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32)).collect();
    let has = |l: i32, e: i32| primary[l as usize * EXPERTS + e as usize] != 0;
    let before: Vec<u8> = ints(&c["claimed_in"]).iter().map(|&x| x as u8).collect();
    let mut claimed = before.clone();
    let free = plan.needed_bytes + (512 << 20);
    let slots = c["slots"].as_i64().unwrap() as i32;
    let err = plan_open(1, 2, free - 1, slots, LAYERS as i64, EXPERTS as i64, &ranked, &has, &mut claimed, &sizes_of(c)).unwrap_err();
    assert_eq!(err, RemoteError::SlotsLeaveLessThanReserve { needed: plan.needed_bytes, free: free - 1 });
    assert_eq!(claimed, before);
    assert!(plan_open(1, 2, free, slots, LAYERS as i64, EXPERTS as i64, &ranked, &has, &mut claimed, &sizes_of(c)).is_ok());
}

#[test]
fn grouping_meta_and_scatter_match_begin_and_finish() {
    let g = fixture("remote_golden.json");
    let opens = g["open"].as_array().unwrap();
    let plans: Vec<_> = opens.iter().map(|c| open_case(c).0).collect();
    let (mut launched, mut refused, mut groups_seen) = (0, 0, 0);
    for (n, c) in g["begin"].as_array().unwrap().iter().enumerate() {
        let tier = c["tier"].as_u64().unwrap() as usize;
        let plan = &plans[tier];
        let primary: Vec<u8> = ints(&opens[tier]["primary"]).iter().map(|&x| x as u8).collect();
        let pres: Vec<i32> = primary.iter().map(|&h| if h != 0 { 1 } else { -1 }).collect();
        let ids: Vec<i32> = ints(&c["ids"]).iter().map(|&x| x as i32).collect();
        let kind: Vec<i32> = ints(&c["kind"]).iter().map(|&x| x as i32).collect();
        let (n_tok, k) = (c["n_tok"].as_i64().unwrap(), c["k"].as_i64().unwrap());
        let got = dispatch(
            plan,
            c["layer"].as_i64().unwrap(),
            &ids,
            n_tok,
            k,
            (c["use_kind"].as_i64() == Some(1)).then_some(&kind[..]),
            (c["use_primary"].as_i64() == Some(1)).then_some(&pres[..]),
        );
        if c["ok"].as_i64() != Some(1) {
            assert_eq!(got, Err(RemoteError::InvalidDispatch), "case {n}");
            refused += 1;
            continue;
        }
        let d = got.unwrap_or_else(|e| panic!("case {n}: {e}"));
        let want = |key: &str| -> Vec<i64> { ints(&c[key]) };
        assert_eq!(d.owned.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(), want("owned")[..d.owned.len()], "case {n}: owned");
        assert_eq!(d.groups.iter().map(|x| i64::from(x.expert)).collect::<Vec<_>>(), want("group_id"), "case {n}: groups");
        assert_eq!(d.start.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(), want("start"), "case {n}: start");
        assert_eq!(d.dst.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(), want("dst"), "case {n}: dst");
        assert_eq!(d.tok.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(), want("tok"), "case {n}: tok");
        assert_eq!(d.original_row.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(), want("original_row"), "case {n}: rows");
        assert_eq!(d.computed, c["computed"].as_u64().unwrap(), "case {n}: computed");
        if d.groups.is_empty() {
            continue;
        }
        launched += 1;
        groups_seen += d.groups.len();
        // device pointers: the harness hands slot s the address 0x1_0000_0000 + s * 0x20_0000
        let ptrs: Vec<u64> = c["ptr"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        let img = RemoteMeta::to_bytes(&d, &|slot| 0x1_0000_0000 + slot as u64 * 0x20_0000);
        assert_eq!(ptrs, d.groups.iter().map(|x| 0x1_0000_0000 + x.slot as u64 * 0x20_0000).collect::<Vec<_>>(), "case {n}: ptr");
        assert_eq!(img.iter().map(|&b| i64::from(b)).collect::<Vec<_>>(), want("meta"), "case {n}: meta image");
        // scatter with the real row width
        let h = H;
        let compact: Vec<f32> = (0..d.dst.len() * h).map(|i| ((i / h) as f32 + 1.0) + ((i % h) as f32 * 0.0001f32)).collect();
        let mut out = vec![-1.0f32; (n_tok * k) as usize * h];
        scatter(&mut out, &compact, &d.original_row, h);
        let rows = c["scatter_rows"].as_array().unwrap();
        assert_eq!(rows.len(), (n_tok * k) as usize);
        for (r, sig) in rows.iter().enumerate() {
            for (j, at) in [0, h / 2, h - 1].into_iter().enumerate() {
                let want = sig[j].as_f64().unwrap();
                let got = f64::from(out[r * h + at]);
                assert!((got - want).abs() <= want.abs() * 1e-6 + 1e-9, "case {n} row {r}[{at}]: {got} vs {want}");
            }
        }
    }
    assert!(launched > 80 && refused >= 5 && groups_seen > 150, "fixture too thin: {launched} {refused} {groups_seen}");
}
