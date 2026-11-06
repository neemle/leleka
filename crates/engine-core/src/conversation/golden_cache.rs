//! Differential tests against fixtures produced by compiling the ORIGINAL
//! C++ headers (`golden/gen_cache_golden.cpp`, rebuilt by `golden/gen.sh`):
//! random buffer/eviction/meminfo/admission cases and long cache operation
//! traces. Every observable of the C++ run is compared to this port.

use super::buffer::ConversationBuffer;
use super::cache::{
    CheckpointKey, ConversationCache, ConversationCheckpoint, ConversationImageKey, ConversationKv,
    SavedConversation,
};
use super::memory::{mem_available, memory_admit};
use super::retention::eviction_victim;
use serde_json::Value;

fn golden() -> Value {
    serde_json::from_str(include_str!("golden/cache_golden.json")).expect("golden fixture parses")
}
fn u(v: &Value) -> u64 {
    v.as_u64()
        .unwrap_or_else(|| panic!("expected unsigned, got {v}"))
}
fn i(v: &Value) -> i64 {
    v.as_i64()
        .unwrap_or_else(|| panic!("expected signed, got {v}"))
}
fn exact<T>(items: impl ExactSizeIterator<Item = T>) -> Vec<T> {
    let mut v = Vec::with_capacity(items.len());
    v.extend(items);
    v
}
fn ids(v: &Value) -> Vec<i32> {
    exact(v.as_array().unwrap().iter().map(|x| i(x) as i32))
}
fn imgs(v: &Value) -> Vec<ConversationImageKey> {
    exact(v.as_array().unwrap().iter().map(|p| ConversationImageKey {
        start: i(&p[0]),
        hash: u(&p[1]),
    }))
}

#[test]
fn struct_sizes_match_the_compiled_original() {
    let g = golden();
    assert_eq!(
        u(&g["sizes"]["checkpoint"]) as usize,
        std::mem::size_of::<ConversationCheckpoint>()
    );
    assert_eq!(
        u(&g["sizes"]["kv"]) as usize,
        std::mem::size_of::<ConversationKv>()
    );
    assert_eq!(
        u(&g["sizes"]["image_key"]) as usize,
        std::mem::size_of::<ConversationImageKey>()
    );
}

#[test]
fn buffer_traces_match_bytes_peaks_segments_and_content() {
    let g = golden();
    for (c, case) in g["buffer_cases"].as_array().unwrap().iter().enumerate() {
        let mut buf = ConversationBuffer::new();
        let ops = case["ops"].as_array().unwrap();
        let states = case["states"].as_array().unwrap();
        assert_eq!(ops.len(), states.len());
        for (step, (op, state)) in ops.iter().zip(states).enumerate() {
            let (n, value) = (u(&op[0]) as usize, u(&op[1]) as u8);
            for probe in state["peaks_before"].as_array().unwrap() {
                assert_eq!(
                    buf.allocation_peak(u(&probe[0]) as usize) as u64,
                    u(&probe[1]),
                    "case {c} step {step}: allocation_peak({})",
                    probe[0]
                );
            }
            assert_eq!(
                buf.allocation_peak(n) as u64,
                u(&state["peak"]),
                "case {c} step {step}: peak"
            );
            buf.resize(n, value).unwrap();
            assert_eq!(
                buf.size() as u64,
                u(&state["size"]),
                "case {c} step {step}: size"
            );
            assert_eq!(
                buf.bytes() as u64,
                u(&state["bytes"]),
                "case {c} step {step}: bytes"
            );
            assert_eq!(
                buf.segment_count() as u64,
                u(&state["segments"]),
                "case {c} step {step}: segments"
            );
            for at in state["bytes_at"].as_array().unwrap() {
                let mut byte = [0u8];
                assert!(buf.read(&mut byte, u(&at[0]) as usize));
                assert_eq!(
                    byte[0] as u64,
                    u(&at[1]),
                    "case {c} step {step}: byte at {}",
                    at[0]
                );
            }
        }
    }
}

#[test]
fn eviction_victims_match() {
    let g = golden();
    for case in g["eviction"].as_array().unwrap() {
        let stamps: Vec<u64> = case["stamps"].as_array().unwrap().iter().map(u).collect();
        assert_eq!(
            eviction_victim(&stamps, i(&case["cap"])) as u64,
            u(&case["victim"]),
            "{case}"
        );
    }
}

#[test]
fn meminfo_and_admission_match() {
    let g = golden();
    for case in g["meminfo"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let expected = case["value"].as_u64();
        assert_eq!(mem_available(text.as_bytes()), expected, "{text:?}");
    }
    for case in g["admit"].as_array().unwrap() {
        let available = case["known"].as_bool().unwrap().then(|| u(&case["avail"]));
        assert_eq!(
            memory_admit(available, u(&case["alloc"]), u(&case["floor"])),
            case["ok"].as_bool().unwrap(),
            "{case}"
        );
    }
}

fn build(spec: &Value) -> SavedConversation {
    let mut image = SavedConversation::default();
    image.live.ids = ids(&spec["ids"]);
    image.live.imgs = imgs(&spec["imgs"]);
    let gdn = u(&spec["gdn"]) as usize;
    image.live.gdn = vec![7; gdn];
    image.cvec = spec["cvec"].as_bool().unwrap();
    let cps = spec["checkpoints"].as_array().unwrap();
    image.checkpoints = Vec::with_capacity(cps.len());
    for cp in cps {
        image.checkpoints.push(ConversationCheckpoint {
            ids: ids(&cp["ids"]),
            imgs: imgs(&cp["imgs"]),
            gdn: vec![3; gdn / 4],
            ..Default::default()
        });
    }
    image
}

#[test]
fn cache_traces_match_every_observable() {
    let g = golden();
    for (t, trace) in g["cache_traces"].as_array().unwrap().iter().enumerate() {
        let mut cache = ConversationCache::<SavedConversation>::new(
            u(&trace["budget"]) as usize,
            u(&trace["slots"]) as usize,
        );
        for (step, entry) in trace["ops"].as_array().unwrap().iter().enumerate() {
            let (call, res, state) = (&entry["call"], &entry["res"], &entry["state"]);
            let ctx = format!("trace {t} step {step}: {call}");
            match call["op"].as_str().unwrap() {
                "put" => {
                    let ok = cache
                        .put(build(&call["spec"]), u(&call["held"]) as usize)
                        .is_ok();
                    assert_eq!(ok, res["ok"].as_bool().unwrap(), "{ctx}");
                }
                "best" => {
                    let prompt = ids(&call["prompt"]);
                    let m = cache.best(
                        &prompt,
                        &imgs(&call["imgs"]),
                        call["cvec"].as_bool().unwrap(),
                    );
                    assert_eq!(m.index as u64, u(&res["index"]), "{ctx}");
                    assert_eq!(m.tokens, i(&res["tokens"]), "{ctx}");
                    assert_eq!(m.live, res["live"].as_bool().unwrap(), "{ctx}");
                }
                "take" => {
                    let taken = cache.take(u(&call["index"]) as usize);
                    match (&res["taken"], taken) {
                        (Value::Null, None) => {}
                        (expected, Some(image)) => {
                            assert_eq!(image.bytes() as u64, u(&expected["bytes"]), "{ctx}");
                            assert_eq!(image.live.ids, ids(&expected["ids"]), "{ctx}");
                        }
                        other => panic!("{ctx}: take mismatch {other:?}"),
                    }
                }
                "room" => {
                    let (incoming, held) =
                        (u(&call["incoming"]) as usize, u(&call["held"]) as usize);
                    assert_eq!(
                        cache.can_fit(incoming, held),
                        res["fit"].as_bool().unwrap(),
                        "{ctx}"
                    );
                    assert_eq!(
                        cache.make_room(incoming, held),
                        res["ok"].as_bool().unwrap(),
                        "{ctx}"
                    );
                }
                "retain" => {
                    let sizes = call["sizes"].as_array().unwrap();
                    let mut layers = Vec::with_capacity(sizes.len());
                    for size in sizes {
                        let mut kv = ConversationKv::default();
                        kv.k.resize(u(size) as usize, 0).unwrap();
                        layers.push(kv);
                    }
                    cache.retain(layers, i(&call["tokens"]));
                    assert_eq!(cache.retained_bytes() as u64, u(&res["retained"]), "{ctx}");
                }
                "limit" => {
                    cache.limit_reuse(i(&call["dirty"]));
                    assert_eq!(cache.retained_bytes() as u64, u(&res["retained"]), "{ctx}");
                }
                "take_reuse" => {
                    let reuse = cache.take_reuse();
                    assert_eq!(reuse.kv.len() as u64, u(&res["layers"]), "{ctx}");
                    assert_eq!(reuse.unchanged_tokens, i(&res["unchanged"]), "{ctx}");
                    assert_eq!(reuse.captured_tokens, i(&res["captured"]), "{ctx}");
                }
                other => panic!("unknown op {other}"),
            }
            assert_eq!(cache.bytes() as u64, u(&state["bytes"]), "{ctx}: bytes");
            assert_eq!(cache.size() as u64, u(&state["size"]), "{ctx}: size");
            assert_eq!(
                cache.evictions() as u64,
                u(&state["evictions"]),
                "{ctx}: evictions"
            );
            assert_eq!(
                cache.superseded() as u64,
                u(&state["superseded"]),
                "{ctx}: superseded"
            );
            assert_eq!(
                cache.retained_bytes() as u64,
                u(&state["retained"]),
                "{ctx}: retained"
            );
        }
    }
}

// Keep the key type exercised by the public API from this module as well.
#[allow(dead_code)]
fn _keys(c: &ConversationCheckpoint) -> CheckpointKey<'_> {
    CheckpointKey {
        ids: &c.ids,
        imgs: &c.imgs,
    }
}
