//! Moved out of the parent module by STRA-338: fn golden_state, fn fnv, fn fnv_buf, fn assert_kv, fn assert_checkpoint, fn assert_image.

#[allow(unused_imports)]
use super::*;


// ---------------------------------------------------------------------------------------------------------------
// Differential tests against the ORIGINAL C++ (golden/gen_state_golden.cpp).

pub(super) fn golden_state() -> serde_json::Value {
    serde_json::from_str(include_str!("../golden/state_golden.json")).expect("state golden parses")
}
pub(super) fn fnv(bytes: impl IntoIterator<Item = u8>) -> String {
    let mut h: u64 = 1469598103934665603;
    for b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(1099511628211);
    }
    format!("{h:016x}")
}
pub(super) fn fnv_buf(buffer: &super::super::buffer::ConversationBuffer) -> String {
    let mut all = Vec::with_capacity(buffer.size());
    buffer.visit(0, buffer.size(), |chunk, _| {
        all.extend_from_slice(chunk);
        true
    });
    fnv(all)
}
pub(super) fn assert_kv(json: &serde_json::Value, k: &ConversationKv, ctx: &str) {
    let n = |key: &str| json[key].as_i64().unwrap();
    assert_eq!(i64::from(k.format), n("format"), "{ctx}: format");
    assert_eq!(
        [
            k.cells,
            k.heads,
            k.head_dim,
            k.page_size,
            k.pooled_rows,
            k.idx_dim
        ],
        [
            n("cells"),
            n("heads"),
            n("head_dim"),
            n("page_size"),
            n("pooled_rows"),
            n("idx_dim")
        ],
        "{ctx}: geometry fields"
    );
    assert_eq!(k.bytes() as i64, n("bytes"), "{ctx}: bytes");
    let sizes: Vec<i64> = json["sizes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let got: Vec<i64> = k.buffers().iter().map(|b| b.size() as i64).collect();
    assert_eq!(got, sizes, "{ctx}: payload sizes");
    let hashes: Vec<&str> = json["hash"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let got: Vec<String> = k.buffers().into_iter().map(fnv_buf).collect();
    assert_eq!(got, hashes, "{ctx}: payload hashes");
}
pub(super) fn assert_checkpoint(json: &serde_json::Value, c: &ConversationCheckpoint, ctx: &str) {
    assert_eq!(
        c.ids.len() as u64,
        json["ids"].as_u64().unwrap(),
        "{ctx}: ids"
    );
    assert_eq!(c.used, json["used"].as_u64().unwrap(), "{ctx}: used");
    assert_eq!(
        c.bytes() as u64,
        json["bytes"].as_u64().unwrap(),
        "{ctx}: bytes"
    );
    let got = [&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos].map(|v| fnv(v.iter().copied()));
    let want: Vec<&str> = json["hash"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(got.to_vec(), want, "{ctx}: running-state hashes");
}
pub(super) fn assert_image(json: &serde_json::Value, s: &SavedConversation, ctx: &str) {
    assert_eq!(
        s.bytes() as u64,
        json["bytes"].as_u64().unwrap(),
        "{ctx}: image bytes"
    );
    assert_checkpoint(&json["live"], &s.live, &format!("{ctx} live"));
    assert_checkpoint(
        &json["checkpoint"],
        &s.checkpoints[0],
        &format!("{ctx} checkpoint"),
    );
    let kv = json["kv"].as_array().unwrap();
    assert_eq!(kv.len(), s.kv.len(), "{ctx}: layer count");
    for (i, (j, k)) in kv.iter().zip(&s.kv).enumerate() {
        assert_kv(j, k, &format!("{ctx} kv{i}"));
    }
}
