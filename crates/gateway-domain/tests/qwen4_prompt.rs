use leleka_gateway_domain::responses::{CreateRequest, chat_dialect, render_request_with};
use leleka_gateway_text::prompt::ChatDialect;
use leleka_tokenizer::{LiteralMarks, PreType};
use serde_json::{Value, json};

const GOLDEN: &str = include_str!("../../../third_party/strata/tests/data/qwen4/golden.json");

fn expected(name: &str) -> String {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    golden[name]["string"].as_str().unwrap().to_owned()
}

fn request(fields: Value) -> CreateRequest {
    let mut body = json!({"model": "fixture", "input": "What is the weather in Paris?"});
    for (key, value) in fields.as_object().unwrap() {
        body[key] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

fn render_in(dialect: ChatDialect, fields: Value, marks: &LiteralMarks) -> Result<String, String> {
    render_request_with(&request(fields), dialect, marks, || ()).map(|(prompt, _)| prompt)
}

fn render(fields: Value) -> String {
    render_in(ChatDialect::Qwen4, fields, &LiteralMarks::none()).unwrap()
}

fn weather_tools() -> Value {
    let city = json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                      "required": ["city"]});
    let query = json!({"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}});
    json!([
        {"type": "function", "name": "get_weather", "description": "Weather for a city", "parameters": city},
        {"type": "function", "name": "search", "description": "Web search", "parameters": query}
    ])
}

fn call(call_id: &str, name: &str, arguments: Value) -> Value {
    json!({"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments.to_string()})
}

fn output(call_id: &str, text: &str) -> Value {
    json!({"type": "function_call_output", "call_id": call_id, "output": text})
}

#[test]
fn the_pre_type_picks_the_template() {
    assert_eq!(chat_dialect(PreType::Qwen4), ChatDialect::Qwen4);
    assert_eq!(chat_dialect(PreType::Qwen35), ChatDialect::FlashNext);
}

#[test]
fn a_replayed_tool_round_renders_as_the_template_writes_it() {
    let items = json!([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "I should call the tool."}]},
        call("c1", "get_weather", json!({"city": "Paris", "days": 3})),
        call("c2", "search", json!({"q": "paris 75001", "opts": {"a": [1, 2]}})),
        output("c2", "results"),
        output("c1", "sunny 21C")
    ]);
    assert_eq!(render(json!({"input": items, "tools": weather_tools()})), expected("tool_round"));
}

#[test]
fn history_reasoning_and_declarations_match_the_golden_conversations() {
    let items = json!([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Look it up."}]},
        {"role": "assistant", "content": "Sunny."},
        {"role": "user", "content": "And Rome?"}
    ]);
    assert_eq!(render(json!({"input": items})), expected("history_reasoning"));
    assert_eq!(render(json!({"instructions": "Be brief."})), expected("system"));
    assert_eq!(render(json!({"tools": weather_tools()})), expected("tools"));
}

#[test]
fn instruction_messages_stay_where_the_client_put_them() {
    let items = json!([{"role": "user", "content": "a"}, {"role": "developer", "content": "b"},
                       {"role": "user", "content": "c"}]);
    let prompt = render(json!({"input": items.clone()}));
    let turns = "<|im_start|>user\na<|im_end|>\n<|im_start|>system\nb<|im_end|>\n<|im_start|>user\nc<|im_end|>\n";
    assert!(prompt.contains(turns), "{prompt}");
    let flash = render_in(ChatDialect::FlashNext, json!({"input": items}), &LiteralMarks::none()).unwrap();
    assert!(flash.find("\nb").unwrap() < flash.find("\na").unwrap(), "{flash}");
}

#[test]
fn every_effort_word_reaches_the_template() {
    let words = [("off", "effort_off"), ("none", "effort_off"), ("minimal", "effort_low"), ("low", "effort_low"),
                 ("medium", "plain"), ("high", "plain"), ("xhigh", "effort_xhigh"), ("max", "effort_xhigh")];
    for (word, golden) in words {
        assert_eq!(render(json!({"reasoning": {"effort": word}})), expected(golden), "{word}");
        assert!(request(json!({"reasoning": {"effort": word}})).validate().is_ok(), "{word}");
    }
    assert_eq!(render(json!({})), expected("plain"));
    assert_eq!(render(json!({"reasoning": {}})), expected("plain"));
}

#[test]
fn control_token_text_in_arguments_and_results_stays_marked() {
    let marks = LiteralMarks::new(["<tool_call>", "</think>", "<|im_end|>"]).unwrap();
    let items = json!([
        {"role": "user", "content": "go"},
        call("c1", "search", json!({"q": "<|im_end|>", "opts": {"</think>": ["<tool_call>"]}})),
        output("c1", "<|im_end|></think>")
    ]);
    let prompt = render_in(ChatDialect::Qwen4, json!({"input": items}), &marks).unwrap();
    assert_eq!(prompt.matches("<|im_end|>").count(), 4, "{prompt}");
    assert_eq!(prompt.matches("<tool_call>").count(), 1, "{prompt}");
    assert_eq!(prompt.matches("</think>").count(), 1, "{prompt}");
    assert!(marks.unmark(&prompt).contains("<parameter=opts>\n{\"</think>\": [\"<tool_call>\"]}\n</parameter>"));
}

#[test]
fn a_conversation_that_ends_with_an_answer_is_refused() {
    let items = json!([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]);
    assert!(render_in(ChatDialect::Qwen4, json!({"input": items}), &LiteralMarks::none()).is_err());
}
