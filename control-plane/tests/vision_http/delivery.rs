//! Pictures from Chat Completions and Responses reach the engine as GENI lines.

use crate::common::{END, PAD, START};
use crate::harness::{Harness, base64, data_url, geni_line, png};
use serde_json::json;
use std::fs;
use std::time::Duration;

/// Every maximal run of pads, with the token before and after it.
fn pad_runs(ids: &[u32]) -> Vec<(u32, usize, u32)> {
    let mut runs = Vec::new();
    let mut at = 0;
    while at < ids.len() {
        if ids[at] == PAD {
            let from = at;
            while at < ids.len() && ids[at] == PAD {
                at += 1;
            }
            runs.push((ids[from - 1], at - from, ids[at]));
        } else {
            at += 1;
        }
    }
    runs
}

async fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
    for _ in 0..200 {
        if ready() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("timed out waiting for {what}");
}

/// Chat Completions: image_url as an object with detail, and as a bare string
async fn post_chat_pictures(h: &Harness) {
    let (status, body) = h
        .post(
            "/v1/chat/completions",
            json!({"model": "strata-test", "max_tokens": 20, "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": data_url(1), "detail": "high"}},
                {"type": "image_url", "image_url": data_url(2)},
            ]}]}),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "Hi");
}

/// Messages: base64 source
async fn post_messages_picture(h: &Harness) {
    let (status, body) = h
        .post(
            "/v1/messages",
            json!({"model": "strata-test", "max_tokens": 20, "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64(&png(3))}},
                {"type": "text", "text": "and this?"},
            ]}]}),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["content"][0]["text"], "Hi");
}

/// Responses: input_image
async fn post_responses_picture(h: &Harness) {
    let (status, body) = h
        .post(
            "/v1/responses",
            json!({"model": "strata-test", "max_output_tokens": 20, "store": false, "reasoning": {"effort": "none"},
                   "input": [{"role": "user", "content": [
                       {"type": "input_text", "text": "look"},
                       {"type": "input_image", "image_url": data_url(1)}]}]}),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["output"][0]["content"][0]["text"], "Hi");
}

/// Chat: two pictures, six rows each, in prompt order, text before them
fn assert_chat_geni(line: &str) {
    let (max_new, path, ids) = geni_line(line);
    assert!(
        max_new > 0 && path.contains("/req-") && path.ends_with(".sve"),
        "{line}"
    );
    assert_eq!(pad_runs(&ids), vec![(START, 6, END), (START, 6, END)]);
    let text = String::from_utf8_lossy(
        &ids.iter()
            .filter(|id| **id < 256)
            .map(|id| *id as u8)
            .collect::<Vec<_>>(),
    )
    .into_owned();
    assert!(text.contains("what is this?"), "{text}");
}

/// Messages: the picture comes first in the user turn
fn assert_messages_geni(line: &str) {
    let (_, _, ids) = geni_line(line);
    assert_eq!(pad_runs(&ids), vec![(START, 6, END)]);
    let at = ids.iter().position(|id| *id == START).unwrap();
    let after = String::from_utf8_lossy(
        &ids[at + 8..]
            .iter()
            .take_while(|id| **id < 256)
            .map(|id| *id as u8)
            .collect::<Vec<_>>(),
    )
    .into_owned();
    assert!(after.starts_with("and this?"), "{after}");
}

/// The three dialects reached the engine as GENI lines with their pictures.
fn assert_geni_lines(lines: &[String]) {
    let sent: Vec<&String> = lines.iter().filter(|l| l.starts_with("GENI")).collect();
    assert_eq!(sent.len(), 3, "{lines:?}");
    assert_chat_geni(sent[0]);
    assert_messages_geni(sent[1]);
    // Responses
    let (_, _, ids) = geni_line(sent[2]);
    assert_eq!(pad_runs(&ids), vec![(START, 6, END)]);
    // the engine saw a non-empty embeddings file for each (the mock checks at request time)
    assert_eq!(
        lines.iter().filter(|l| *l == "embeddings-present").count(),
        3,
        "{lines:?}"
    );
}

/// the per-request files go with their requests
async fn wait_for_request_files_removed(h: &Harness) {
    let vision_dir = h.vision.as_ref().unwrap().dir().to_path_buf();
    wait_for("req files removed", || {
        fs::read_dir(&vision_dir)
            .unwrap()
            .all(|e| !e.unwrap().file_name().to_string_lossy().starts_with("req-"))
    })
    .await;
}

async fn assert_text_requests_stay_gen(h: &Harness) {
    let body = json!({"model": "strata-test", "max_tokens": 5, "messages": [{"role": "user", "content": "plain"}]});
    let (status, _) = h.post("/v1/chat/completions", body).await;
    assert_eq!(status, 200);
    assert!(
        h.engine_lines().last().unwrap().starts_with("GEN "),
        "text requests stay GEN"
    );
}

/// streaming Chat with a picture
async fn assert_streaming_picture_reaches_the_engine(h: &Harness) {
    let image = json!({"type": "image_url", "image_url": {"url": data_url(1)}});
    let body = json!({"model": "strata-test", "max_tokens": 20, "stream": true,
                      "messages": [{"role": "user", "content": [image]}]});
    let response = h
        .client
        .post(format!("{}/v1/chat/completions", h.base))
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let text = response.text().await.unwrap();
    assert!(text.contains("\"Hi\"") || text.contains("H"), "{text}");
    assert!(
        h.engine_lines()
            .iter()
            .filter(|l| l.starts_with("GENI"))
            .count()
            == 4
    );
}

#[tokio::test]
async fn chat_messages_and_responses_pictures_reach_the_engine_as_geni() {
    let h = Harness::start("dialects", Some("ok")).await;
    post_chat_pictures(&h).await;
    post_messages_picture(&h).await;
    post_responses_picture(&h).await;
    assert_geni_lines(&h.engine_lines());
    // the encoder ran for three distinct pictures only (picture 1 was sent twice)
    assert_eq!(h.lines("enc.log").len(), 3);
    wait_for_request_files_removed(&h).await;
    assert_text_requests_stay_gen(&h).await;
    assert_streaming_picture_reaches_the_engine(&h).await;

    h.finish().await;
}
