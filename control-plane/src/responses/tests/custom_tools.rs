//! Custom and console-envelope tools: identity, input events, grammar failures and the live stream.

use super::super::*;
use super::fixtures::{make_request, parse_sse, test_tokenizer, usage};
use crate::responses::StreamEnv as Env;
use http_body_util::BodyExt;
use std::fs;
use tokio::sync::mpsc;

#[tokio::test]
async fn console_envelope_namespaced_calls_preserve_identity_and_replay() {
    let request = make_request(json!({
        "include":["reasoning.encrypted_content"], "client_metadata":{"session_id":"fixture"},
        "prompt_cache_key":"fixture", "store":false, "parallel_tool_calls":true,
        "tool_choice":"auto", "reasoning":{"effort":"none"},
        "tools":[{"type":"namespace","name":"files","tools":[
            {"type":"function","name":"read","parameters":{"type":"object",
             "properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}
        ]},{"type":"function","name":"read","parameters":{"type":"object"}}]
    }));
    request.validate().unwrap();
    let alias = crate::response_tools::alias("read", Some("files")).unwrap();
    let prompt = render_request_prompt(&request).unwrap();
    assert!(prompt.contains(&alias));
    assert!(prompt.contains("files.read"));
    let markup = format!(
        "<tool_call>\n<function={alias}>\n<parameter=path>\nanswer.txt\n</parameter>\n</function>\n</tool_call>"
    );
    let items = parse_output_items(&request, markup.clone(), "resp_console").unwrap();
    let trace = ResponseTrace::build(&request, &items, usage(), "resp_console", 1, 2).unwrap();
    let output = trace.response["output"][0].clone();
    assert_eq!(output["name"], "read");
    assert_eq!(output["namespace"], "files");
    let mut replay = request.clone();
    replay.input = json!([{"role":"user","content":"Read the file"},output,
        {"type":"function_call_output","call_id":output["call_id"],"output":[{"type":"input_text","text":"42"},{"type":"input_text","text":"verified"}]}]);
    let replayed = render_request_prompt(&replay).unwrap();
    assert!(replayed.contains(&markup));
    assert!(replayed.contains("42\nverified"));
    let (tokenizer, root) = test_tokenizer();
    let (sender, source) = mpsc::channel(4096);
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    for id in tokenizer.encode(&markup, false).unwrap() {
        sender.send(Ok(Event::Token(id))).await.unwrap();
    }
    // Inspect the real incremental path before DONE, where callable items escape.
    loop {
        let frame = tokio::time::timeout(std::time::Duration::from_secs(2), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let event = parse_sse(&frame.into_data().unwrap());
        if event["type"] == "response.output_item.done" {
            assert_eq!(event["item"]["name"], "read");
            assert_eq!(event["item"]["namespace"], "files");
            assert_eq!(event["item"]["arguments"], "{\"path\":\"answer.txt\"}");
            break;
        }
    }
    drop(body);
    sender.closed().await;
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn custom_text_tools_preserve_input_events_namespaces_and_replay() {
    let input = "\n  print(\"Привіт 🌍\")\n  # braces {} and tabs\t\n";
    for format in [None, Some(json!({"type":"text"}))] {
        let mut tool = json!({"type":"custom","name":"run","description":"Run source text"});
        if let Some(format) = format {
            tool["format"] = format;
        }
        let request =
            make_request(json!({"tools":[{"type":"namespace","name":"code","tools":[tool]}]}));
        request.validate().unwrap();
        let alias = crate::response_tools::alias("run", Some("code")).unwrap();
        let markup = format!(
            "<tool_call>\n<function={alias}>\n<parameter=input>\n{input}\n</parameter>\n</function>\n</tool_call>"
        );
        let items = parse_output_items(&request, markup.clone(), "resp_custom").unwrap();
        let trace = ResponseTrace::build(&request, &items, usage(), "resp_custom", 1, 2).unwrap();
        let call = trace.response["output"][0].clone();
        assert_eq!(call["type"], "custom_tool_call");
        assert_eq!(call["name"], "run");
        assert_eq!(call["namespace"], "code");
        assert_eq!(call["input"], input);
        assert!(call.get("arguments").is_none());
        assert!(call["id"].as_str().unwrap().starts_with("ctc_"));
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
        let mut replay = request.clone();
        replay.input = json!([{"role":"user","content":"Run code"},call,
            {"type":"custom_tool_call_output","call_id":call["call_id"],"output":[{"type":"input_text","text":"ok"}]}]);
        assert!(render_request_prompt(&replay).unwrap().contains(&markup));
        replay.input[2]["type"] = json!("function_call_output");
        assert!(render_request_prompt(&replay).unwrap_err().contains("kind"));
    }
}

#[test]
fn custom_tools_fail_closed_on_grammar_bad_envelopes_and_mixed_output_kinds() {
    for tool in [
        json!({"type":"custom","name":"run","format":{"type":"grammar","syntax":"lark","definition":"start: WORD"}}),
        json!({"type":"custom","name":"run","format":{"type":"text","syntax":"ignored"}}),
        json!({"type":"custom","name":"run","parameters":{"type":"object"}}),
        json!({"type":"custom","name":"run","description":12}),
    ] {
        assert!(make_request(json!({"tools":[tool]})).validate().is_err());
    }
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
        assert!(ResponseTrace::build(&request, &[item], usage(), "resp_bad", 1, 2).is_err());
    }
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
    for id in ids {
        sender.send(Ok(Event::Token(id))).await.unwrap();
    }
    let mut events = Vec::new();
    loop {
        let frame = tokio::time::timeout(std::time::Duration::from_secs(2), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let event = parse_sse(&frame.into_data().unwrap());
        let done = event["type"] == "response.output_item.done";
        events.push(event);
        if done {
            break;
        }
    }
    let item = events.last().unwrap()["item"].clone();
    assert_eq!(item["type"], "custom_tool_call");
    assert_eq!(item["input"], input);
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
    let Event::Done(mut done) = crate::wire::parse_line("DONE 1 7 1.0 2.0 stop")
        .unwrap()
        .unwrap()
    else {
        panic!()
    };
    done.generated = generated;
    sender.send(Ok(Event::Done(done))).await.unwrap();
    drop(sender);
    while let Some(frame) = body.frame().await {
        events.push(parse_sse(&frame.unwrap().into_data().unwrap()));
    }
    let terminal = events.last().unwrap();
    assert_eq!(terminal["type"], "response.completed");
    assert_eq!(terminal["response"]["output"][0], item);
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
    }
    fs::remove_dir_all(root).unwrap();
}
