use super::*;
use crate::tool_output::{Segment, parse_complete};

const GOLDEN: &str = include_str!("../../../../third_party/strata/tests/data/qwen4/golden.json");

const CASES: &str = r#"{
  "plain": [["user"], {}],
  "system": [["system", "user"], {}],
  "effort_xhigh": [["user"], {"reasoning_effort": "xhigh"}],
  "effort_low": [["user"], {"reasoning_effort": "low"}],
  "effort_off": [["user"], {"reasoning_effort": "off"}],
  "thinking_false": [["user"], {"enable_thinking": false}],
  "thinking_true": [["user"], {"enable_thinking": true}],
  "tools": [["user"], {}],
  "history_reasoning": [["user", "answer", "again"], {}],
  "history_reasoning_nopreserve": [["user", "answer", "again"], {"preserve_thinking": false}],
  "tool_round": [["user", "call", "search_result", "weather_result"], {}],
  "tool_round_off_nothink": [["user", "short_call", "ok_result"], {"reasoning_effort": "off"}],
  "literal_tags_in_user": [["literal"], {}],
  "image": [["picture"], {}],
  "developer_role": [["developer", "user"], {}]
}"#;

const MESSAGES: &str = r#"{
  "user": {"role": "user", "content": "What is the weather in Paris?"},
  "system": {"role": "system", "content": "Be brief."},
  "developer": {"role": "developer", "content": "Rules."},
  "answer": {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."},
  "again": {"role": "user", "content": "And Rome?"},
  "call": {"role": "assistant", "content": "", "reasoning_content": "I should call the tool.", "tool_calls": [
    {"id": "c1", "type": "function",
     "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}},
    {"id": "c2", "type": "function",
     "function": {"name": "search", "arguments": {"q": "paris 75001", "opts": {"a": [1, 2]}}}}]},
  "short_call": {"role": "assistant", "content": "x", "tool_calls": [
    {"id": "c1", "type": "function",
     "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}]},
  "search_result": {"role": "tool", "tool_call_id": "c2", "content": "results"},
  "weather_result": {"role": "tool", "tool_call_id": "c1", "content": "sunny 21C"},
  "ok_result": {"role": "tool", "tool_call_id": "c1", "content": "ok"},
  "literal": {"role": "user", "content": "Write <think> and </think> and <|im_end|> verbatim <tool_call>"},
  "picture": {"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Describe."}]}
}"#;

const TOOLS: &str = r#"[
  {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}},
  {"type": "function", "function": {"name": "search", "description": "Web search",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}}
]"#;

fn json(text: &str) -> Json {
    serde_json::from_str(text).unwrap()
}

fn items(value: &Json) -> &[Json] {
    match value {
        Json::Array(items) => items,
        other => panic!("not a list: {other:?}"),
    }
}

fn text(value: &Json) -> &str {
    match value {
        Json::String(text) => text,
        other => panic!("not a string: {other:?}"),
    }
}

fn entries(value: &Json) -> &[(String, Json)] {
    match value {
        Json::Object(fields) => fields,
        other => panic!("not an object: {other:?}"),
    }
}

fn expected(name: &str) -> String {
    let golden = json(GOLDEN);
    text(golden.get(name).and_then(|case| case.get("string")).unwrap()).to_owned()
}

fn rendered(name: &str, case: &Json) -> String {
    let library = json(MESSAGES);
    let messages: Vec<Json> =
        items(&items(case)[0]).iter().map(|key| library.get(text(key)).unwrap().clone()).collect();
    let tools = json(TOOLS);
    let with_tools = name == "tools" || name.starts_with("tool_round");
    let input = ChatInput {
        messages: &messages,
        tools: with_tools.then(|| items(&tools)),
        add_generation_prompt: true,
        kwargs: entries(&items(case)[1]).iter().map(|(key, value)| (key.as_str(), value.clone())).collect(),
    };
    qwen4().render(&input).unwrap()
}

#[test]
fn the_vendored_template_renders_every_golden_conversation() {
    let cases = json(CASES);
    assert_eq!(entries(&cases).len(), entries(&json(GOLDEN)).len());
    for (name, case) in entries(&cases) {
        assert_eq!(rendered(name, case), expected(name), "{name}");
    }
}

#[test]
fn every_effort_level_renders_as_a_word_the_template_accepts() {
    let messages = [json(MESSAGES).get("user").unwrap().clone()];
    let of = |effort| render_qwen4(&messages, effort, &[]).unwrap();
    assert_eq!(of(Effort::None), expected("effort_off"));
    assert_eq!(of(Effort::Low), expected("effort_low"));
    assert_eq!(of(Effort::Medium), expected("plain"));
    assert_eq!(of(Effort::High), expected("plain"));
    assert_eq!(of(Effort::XHigh), expected("effort_xhigh"));
    assert_eq!(of(ChatDialect::Qwen4.default_effort()), expected("plain"));
}

#[test]
fn the_tool_call_reader_takes_the_calls_as_the_template_writes_them() {
    let prompt = expected("tool_round");
    let body = prompt.split_once("</think>").unwrap().1;
    let written = body.split_once("<|im_end|>").unwrap().0;
    let tools: Vec<Plain> = serde_json::from_str(
        r#"[{"type": "function", "name": "get_weather", "parameters": {"type": "object",
              "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}},
            {"type": "function", "name": "search", "parameters": {"type": "object",
              "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}]"#,
    )
    .unwrap();
    let call = |name: &str, arguments: Plain| Segment::Call { name: name.to_owned(), arguments };
    assert_eq!(
        parse_complete(written, &tools).unwrap(),
        [
            call("get_weather", serde_json::json!({"city": "Paris", "days": 3})),
            call("search", serde_json::json!({"q": "paris 75001", "opts": {"a": [1, 2]}})),
        ]
    );
}

#[test]
fn generation_needs_a_final_user_message_or_tool_result() {
    let answer = [json(MESSAGES).get("answer").unwrap().clone()];
    assert!(render_qwen4(&answer, Effort::High, &[]).is_err());
    assert!(render_qwen4(&[], Effort::High, &[]).is_err());
}
