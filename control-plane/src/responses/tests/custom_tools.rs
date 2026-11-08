//! Custom and console-envelope tools: identity, input events, grammar failures and the live stream.

use super::super::*;
use super::fixtures::{answer_items, make_request, test_identity, test_tokenizer, usage};
use super::live::{assert_sequence, feed_tokens, finish_stream, read_until_type};
use crate::responses::StreamEnv as Env;
use crate::wire::Done;
use std::fs;
use tokio::sync::mpsc;

fn console_request() -> CreateRequest {
    let parameters = json!({"type":"object",
        "properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false});
    let namespaced = json!({"type":"namespace","name":"files","tools":[
        {"type":"function","name":"read","parameters":parameters}
    ]});
    make_request(json!({
        "include":["reasoning.encrypted_content"], "client_metadata":{"session_id":"fixture"},
        "prompt_cache_key":"fixture", "store":false, "parallel_tool_calls":true,
        "tool_choice":"auto", "reasoning":{"effort":"none"},
        "tools":[namespaced,{"type":"function","name":"read","parameters":{"type":"object"}}]
    }))
}

fn console_replay_input(output: &Value) -> Value {
    json!([{"role":"user","content":"Read the file"},output,
        {"type":"function_call_output","call_id":output["call_id"],
         "output":[{"type":"input_text","text":"42"},{"type":"input_text","text":"verified"}]}])
}

/// The incremental path before DONE, where callable items escape.
async fn assert_console_call_escapes_live(request: CreateRequest, markup: &str) {
    let (tokenizer, root) = test_tokenizer();
    let (sender, source) = mpsc::channel(4096);
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    feed_tokens(&sender, &tokenizer.encode(markup, false).unwrap()).await;
    let events = read_until_type(&mut body, "response.output_item.done").await;
    let event = events.last().unwrap();
    assert_eq!(event["item"]["name"], "read");
    assert_eq!(event["item"]["namespace"], "files");
    assert_eq!(event["item"]["arguments"], "{\"path\":\"answer.txt\"}");
    drop(body);
    sender.closed().await;
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn console_envelope_namespaced_calls_preserve_identity_and_replay() {
    let request = console_request();
    request.validate().unwrap();
    let alias = crate::response_tools::alias("read", Some("files")).unwrap();
    let prompt = render_request_prompt(&request).unwrap();
    assert!(prompt.contains(&alias));
    assert!(prompt.contains("files.read"));
    let markup = format!(
        "<tool_call>\n<function={alias}>\n<parameter=path>\nanswer.txt\n</parameter>\n</function>\n</tool_call>"
    );
    let items = answer_items(&request, &markup, "resp_console", Finish::Length).unwrap();
    let trace =
        ResponseTrace::build(&request, &items, usage(), test_identity("resp_console")).unwrap();
    let output = trace.response["output"][0].clone();
    assert_eq!(output["name"], "read");
    assert_eq!(output["namespace"], "files");
    let mut replay = request.clone();
    replay.input = console_replay_input(&output);
    let replayed = render_request_prompt(&replay).unwrap();
    assert!(replayed.contains(&markup));
    assert!(replayed.contains("42\nverified"));
    assert_console_call_escapes_live(request, &markup).await;
}

fn custom_run_request(format: Option<Value>) -> CreateRequest {
    let mut tool = json!({"type":"custom","name":"run","description":"Run source text"});
    if let Some(format) = format {
        tool["format"] = format;
    }
    make_request(json!({"tools":[{"type":"namespace","name":"code","tools":[tool]}]}))
}

fn assert_custom_call_item(call: &Value, input: &str) {
    assert_eq!(call["type"], "custom_tool_call");
    assert_eq!(call["name"], "run");
    assert_eq!(call["namespace"], "code");
    assert_eq!(call["input"], input);
    assert!(call.get("arguments").is_none());
    assert!(call["id"].as_str().unwrap().starts_with("ctc_"));
}

fn assert_custom_input_events(trace: &ResponseTrace, input: &str) {
    let deltas = trace
        .events
        .iter()
        .filter(|e| e["type"] == "response.custom_tool_call_input.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect::<String>();
    assert_eq!(deltas, input);
    let done = trace
        .events
        .iter()
        .find(|e| e["type"] == "response.custom_tool_call_input.done")
        .unwrap();
    assert_eq!(done["input"], input);
    assert!(done.get("arguments").is_none());
    assert!(trace.events.iter().all(|e| {
        !e["type"]
            .as_str()
            .unwrap()
            .contains("function_call_arguments")
    }));
}

fn assert_custom_replay(request: &CreateRequest, call: &Value, markup: &str) {
    let mut replay = request.clone();
    replay.input = json!([{"role":"user","content":"Run code"},call,
        {"type":"custom_tool_call_output","call_id":call["call_id"],"output":[{"type":"input_text","text":"ok"}]}]);
    assert!(render_request_prompt(&replay).unwrap().contains(markup));
    replay.input[2]["type"] = json!("function_call_output");
    assert!(render_request_prompt(&replay).unwrap_err().contains("kind"));
}

#[test]
fn custom_text_tools_preserve_input_events_namespaces_and_replay() {
    let input = "\n  print(\"Привіт 🌍\")\n  # braces {} and tabs\t\n";
    for format in [None, Some(json!({"type":"text"}))] {
        let request = custom_run_request(format);
        request.validate().unwrap();
        let alias = crate::response_tools::alias("run", Some("code")).unwrap();
        let markup = format!(
            "<tool_call>\n<function={alias}>\n<parameter=input>\n{input}\n</parameter>\n</function>\n</tool_call>"
        );
        let items = answer_items(&request, &markup, "resp_custom", Finish::Length).unwrap();
        let trace =
            ResponseTrace::build(&request, &items, usage(), test_identity("resp_custom")).unwrap();
        let call = trace.response["output"][0].clone();
        assert_custom_call_item(&call, input);
        assert_custom_input_events(&trace, input);
        assert_custom_replay(&request, &call, &markup);
    }
}

fn assert_bad_custom_declarations_are_refused() {
    for tool in [
        json!({"type":"custom","name":"run","format":{"type":"grammar","syntax":"lark","definition":"start: WORD"}}),
        json!({"type":"custom","name":"run","format":{"type":"text","syntax":"ignored"}}),
        json!({"type":"custom","name":"run","parameters":{"type":"object"}}),
        json!({"type":"custom","name":"run","description":12}),
    ] {
        assert!(make_request(json!({"tools":[tool]})).validate().is_err());
    }
}

fn assert_bad_custom_arguments_are_refused() {
    let request = make_request(json!({"tools":[{"type":"custom","name":"run"}]}));
    for arguments in [
        json!({}),
        json!({"input":12}),
        json!({"input":"x","extra":"discard me"}),
    ] {
        let item = OutputItem::FunctionCall {
            name: "run".into(),
            call_id: "c".into(),
            argument_deltas: vec![arguments.to_string()],
        };
        assert!(
            ResponseTrace::build(&request, &[item], usage(), test_identity("resp_bad")).is_err()
        );
    }
}

fn assert_mixed_output_kinds_must_match_their_calls() {
    let mut replay = make_request(json!({"input":[
        {"type":"custom_tool_call","call_id":"c","name":"run","input":"print(1)"},
        {"type":"function_call","call_id":"f","name":"read","arguments":"{}"},
        {"type":"function_call_output","call_id":"f","output":"file"},
        {"type":"custom_tool_call_output","call_id":"c","output":"1"}
    ]}));
    let original = render_request_prompt(&replay).unwrap();
    replay.input.as_array_mut().unwrap().swap(2, 3);
    assert_eq!(render_request_prompt(&replay).unwrap(), original);
    replay.input[2]["type"] = json!("function_call_output");
    assert!(render_request_prompt(&replay).is_err());
}

#[test]
fn custom_tools_fail_closed_on_grammar_bad_envelopes_and_mixed_output_kinds() {
    assert_bad_custom_declarations_are_refused();
    assert_bad_custom_arguments_are_refused();
    assert_mixed_output_kinds_must_match_their_calls();
}

fn assert_plain_custom_input_events(events: &[Value], input: &str) {
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "response.custom_tool_call_input.done" && e["input"] == input)
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.custom_tool_call_input.delta")
            .map(|e| e["delta"].as_str().unwrap())
            .collect::<String>(),
        input
    );
    assert!(!events.iter().any(|e| {
        e["type"]
            .as_str()
            .unwrap()
            .contains("function_call_arguments")
    }));
}

/// A `DONE` line as the worker writes it, with the number of generated tokens set.
fn parsed_done(generated: u64) -> Done {
    let Event::Done(mut done) = crate::wire::parse_line("DONE 1 7 1.0 2.0 stop")
        .unwrap()
        .unwrap()
    else {
        panic!()
    };
    done.generated = generated;
    done
}

#[tokio::test]
async fn custom_live_stream_emits_plain_input_before_done_and_preserves_terminal() {
    let (tokenizer, root) = test_tokenizer();
    let (sender, source) = mpsc::channel(4096);
    let request = make_request(
        json!({"reasoning":{"effort":"none"},"tools":[{"type":"custom","name":"run"}]}),
    );
    let input = "  print(\"🌍\")\n";
    let markup = format!(
        "<tool_call>\n<function=run>\n<parameter=input>\n{input}\n</parameter>\n</function>\n</tool_call>"
    );
    let ids = tokenizer.encode(&markup, false).unwrap();
    let generated = ids.len() as u64;
    let mut body = stream_live_text(request, tokenizer, source, Env::none()).into_body();
    feed_tokens(&sender, &ids).await;
    let mut events = read_until_type(&mut body, "response.output_item.done").await;
    let item = events.last().unwrap()["item"].clone();
    assert_eq!(item["type"], "custom_tool_call");
    assert_eq!(item["input"], input);
    assert_plain_custom_input_events(&events, input);
    events.extend(finish_stream(sender, &mut body, parsed_done(generated)).await);
    let terminal = events.last().unwrap();
    assert_eq!(terminal["type"], "response.completed");
    assert_eq!(terminal["response"]["output"][0], item);
    assert_sequence(&events);
    fs::remove_dir_all(root).unwrap();
}
