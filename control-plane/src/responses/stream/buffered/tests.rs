//! The buffered stream when its generation is read twice.

use super::*;
use crate::responses::tests::{make_request, test_tokenizer};
use std::fs;

/// A generation ends once: reading it again fails the response (`response.failed`) and does not panic.
#[tokio::test]
async fn finishing_the_generation_twice_fails_the_response() {
    let (codec, root) = test_tokenizer();
    let request = make_request(json!({"reasoning": {"effort": "low"}}));
    let (_worker, source) = mpsc::channel(1);
    let (mut run, mut client) = BufferedRun::build(request, codec, source, StreamEnv::none());
    assert!(run.finish_events(Finish::Length).await.is_ok());
    let again = run.finish_events(Finish::Length).await;
    assert_eq!(again, Err(GENERATION_ENDED.to_owned()));
    run.fail(again.err()).await;
    let event = client.recv().await.unwrap();
    assert_eq!(event["type"], "response.failed");
    assert_eq!(event["response"]["error"]["message"], GENERATION_ENDED);
    fs::remove_dir_all(root).unwrap();
}

/// A token pushed after the generation ended is a failure of the stream, not a panic.
#[tokio::test]
async fn a_token_after_the_end_is_a_failure() {
    let (codec, root) = test_tokenizer();
    let request = make_request(json!({"reasoning": {"effort": "low"}}));
    let (_worker, source) = mpsc::channel(1);
    let (mut run, _client) = BufferedRun::build(request, codec, source, StreamEnv::none());
    let _ = run.finish_events(Finish::Length).await;
    assert_eq!(run.push_token(65).await, Err(GENERATION_ENDED.to_owned()));
    fs::remove_dir_all(root).unwrap();
}
