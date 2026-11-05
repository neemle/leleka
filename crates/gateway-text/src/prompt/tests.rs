//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use serde_json::json;

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<Json>,
    #[serde(default)]
    tools: Option<Vec<Json>>,
    #[serde(default)]
    add_generation_prompt: Option<bool>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    rendered: String,
    hf: String,
    error: Option<String>,
}

fn golden() -> Vec<Case> {
    serde_json::from_str(include_str!(
        "../../../../engine/strata/serve/chat_golden.json"
    ))
    .unwrap()
}

/// All ten cases of `serve/chat_golden.json`, straight through the Jinja template: system merging, tool
/// definitions, assistant `tool_calls` with mapping arguments, `tool` messages, thinking on and off, and no
/// generation prompt.
#[test]
fn all_ten_golden_cases_render_byte_for_byte() {
    let cases = golden();
    assert_eq!(cases.len(), 10);
    for case in cases {
        assert!(case.error.is_none(), "{}", case.name);
        assert_eq!(case.rendered, case.hf, "{}", case.name);
        let kwargs = case
            .enable_thinking
            .map(|b| ("enable_thinking", Json::Bool(b)))
            .into_iter()
            .collect();
        let got = pinned()
            .render(&ChatInput {
                messages: &case.messages,
                tools: case.tools.as_deref(),
                add_generation_prompt: case.add_generation_prompt.unwrap_or(true),
                kwargs,
            })
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert_eq!(got, case.rendered, "{}", case.name);
    }
}

#[test]
fn typed_text_prompts_match_the_golden_bytes() {
    let cases = golden();
    for name in [
        "single user",
        "system + user",
        "multi-turn",
        "assistant with thinking",
        "unicode content",
        "empty user",
        "whitespace and newlines",
        "thinking disabled",
    ] {
        let case = cases.iter().find(|case| case.name == name).unwrap();
        let messages = case
            .messages
            .iter()
            .map(|message| Message {
                role: match message.get("role") {
                    Some(Json::String(role)) => match role.as_str() {
                        "system" => Role::System,
                        "developer" => Role::Developer,
                        "user" => Role::User,
                        "assistant" => Role::Assistant,
                        role => panic!("unsupported role: {role}"),
                    },
                    _ => panic!("role"),
                },
                content: match message.get("content") {
                    Some(Json::String(text)) => text,
                    _ => panic!("content"),
                },
                reasoning: match message.get("reasoning_content") {
                    Some(Json::String(text)) => Some(text),
                    _ => None,
                },
                parts: None,
            })
            .collect::<Vec<_>>();
        let effort = if name == "thinking disabled" {
            Effort::None
        } else {
            Effort::XHigh
        };
        assert_eq!(render(&messages, effort).unwrap(), case.rendered, "{name}");
    }
}

/// Random text-only conversations (white space of every kind at the edges of contents, empty contents and reasoning,
/// template-looking text, special-token text, non-ASCII), all efforts, with and without system messages and tools:
/// the native renderer and the template produce the same bytes (or the same error).
#[test]
fn native_render_equals_the_template() {
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }
    const ATOMS: &[&str] = &[
        "",
        " ",
        "  ",
        "\n",
        "\n\n",
        "\t",
        "\r\n",
        "\u{a0}",
        "\u{2003}",
        "\u{1c}",
        "\u{85}",
        "\u{200b}",
        "word",
        "a b",
        "{{ x }}",
        "{% if %}",
        "{# c #}",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "<tool_response>",
        "\u{fc}\u{4e2d}\u{6587}\u{1f600}",
        "\"quoted\"",
        "back\\slash",
        "0",
        "-1.5e10",
        "null",
        "[1, 2]",
        "{\"a\": 1}",
    ];
    let tools_pool = [
        json!({"type":"function","name":"exec","description":"Run a command","parameters":{"type":"object","properties":{"cmd":{"type":"string"},"n":{"type":"number"}},"required":["cmd"]}}),
        json!({"type":"function","name":"plan","parameters":{"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"step":{"type":"string"}}}}}},"strict":false}),
        json!({"type":"function","name":"bare"}),
    ];
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let text = |rng: &mut Rng| {
        (0..rng.below(5))
            .map(|_| ATOMS[rng.below(ATOMS.len())])
            .collect::<String>()
    };
    for case in 0..4000 {
        let mut storage: Vec<(Role, String, Option<String>)> = Vec::new();
        for _ in 0..rng.below(3) {
            let role = if rng.below(2) == 0 {
                Role::System
            } else {
                Role::Developer
            };
            storage.push((role, text(&mut rng), None));
        }
        for _ in 0..rng.below(5) {
            let role = if rng.below(2) == 0 {
                Role::User
            } else {
                Role::Assistant
            };
            let reasoning = (rng.below(2) == 0).then(|| text(&mut rng));
            storage.push((
                role,
                text(&mut rng),
                if role == Role::Assistant {
                    reasoning
                } else {
                    None
                },
            ));
        }
        storage.push((Role::User, text(&mut rng), None));
        let messages: Vec<Message<'_>> = storage
            .iter()
            .map(|(role, content, reasoning)| Message {
                role: *role,
                content,
                reasoning: reasoning.as_deref(),
                parts: None,
            })
            .collect();
        let tools: Vec<Plain> = tools_pool.iter().take(rng.below(4)).cloned().collect();
        let effort = [
            Effort::None,
            Effort::Low,
            Effort::Medium,
            Effort::High,
            Effort::XHigh,
        ][rng.below(5)];
        let reference =
            render_via_template(&messages, effort, &tools).map(|(prompt, _)| prompt);
        let chat_tools = tools
            .iter()
            .map(chat_tool)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let native = render_native(&without_empty_turns(&messages), effort, &chat_tools);
        assert_eq!(
            native,
            reference,
            "case {case}: {storage:?} {effort:?} tools {}",
            tools.len()
        );
    }
}

#[test]
fn flattened_tool_continuation_matches_the_golden_bytes() {
    let case = golden()
        .into_iter()
        .find(|c| c.name == "tool call and response")
        .unwrap();
    let function = case.tools.as_ref().unwrap()[0].get("function").unwrap();
    let tools = [json!({
        "type":"function",
        "name": serde_json::to_value(function.get("name")).unwrap(),
        "description": serde_json::to_value(function.get("description")).unwrap(),
        "parameters": serde_json::to_value(function.get("parameters")).unwrap(),
    })];
    let user = |content| Message {
        role: Role::User,
        content,
        reasoning: None,
        parts: None,
    };
    let messages = [
        user("Weather in Oslo?"),
        Message {
            role: Role::Assistant,
            content: "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
            reasoning: None,
            parts: None,
        },
        user("<tool_response>\n{\"temp\": 3}\n</tool_response>"),
        user("And in Bergen?"),
    ];
    assert_eq!(
        render_with_tools(&messages, Effort::XHigh, &tools).unwrap(),
        case.rendered
    );
}

/// Strata 0.1.50 `ChatTemplate.render` (#843): completed empty assistant turns are not rendered, the final message is kept
/// whatever it is, and a reasoning content does not keep a turn. The expectation is the unmodified `serve/frontend.py`'s
/// (`scripts/offline/diff_chat_template.py` runs the same comparison over thousands of generated conversations).
#[test]
fn completed_empty_assistant_turns_are_not_rendered() {
    let head = "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>\n";
    let user = |content| Json::object([("role", Json::str("user")), ("content", content)]);
    let assistant = |content, extra: Vec<(&str, Json)>| {
        let mut fields = vec![("role", Json::str("assistant")), ("content", content)];
        fields.extend(extra);
        Json::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    };
    let render = |messages: &[Json]| {
        pinned()
            .render(&ChatInput {
                messages,
                tools: None,
                add_generation_prompt: false,
                kwargs: vec![("reasoning_effort", Json::str("xhigh"))],
            })
            .unwrap()
    };
    let tail =
        format!("{head}<|im_start|>user\nhi<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n");
    // null, empty, blank, text-less list content and a reasoning-only turn all vanish between the two user turns
    for dropped in [
        assistant(Json::Null, vec![]),
        assistant(Json::str(""), vec![]),
        assistant(Json::str(" \n\u{3000}"), vec![]),
        assistant(Json::Array(vec![]), vec![]),
        assistant(
            Json::str(""),
            vec![("reasoning_content", Json::str("thought"))],
        ),
        assistant(Json::str(""), vec![("tool_calls", Json::Array(vec![]))]),
    ] {
        let got = render(&[
            user(Json::str("hi")),
            dropped.clone(),
            user(Json::str("again")),
        ]);
        assert_eq!(got, tail, "{dropped:?}");
    }
    // kept: a tool call, a picture, and the final message
    let call = assistant(
        Json::str(""),
        vec![(
            "tool_calls",
            Json::Array(vec![Json::object([("name", Json::str("f"))])]),
        )],
    );
    let got = render(&[user(Json::str("hi")), call, user(Json::str("again"))]);
    assert_eq!(got.matches("<|im_start|>assistant").count(), 1, "{got}");
    let picture = assistant(
        Json::Array(vec![Json::object([("type", Json::str("image"))])]),
        vec![],
    );
    let got = render(&[user(Json::str("hi")), picture, user(Json::str("again"))]);
    assert!(got.contains("<|vision_start|>"), "{got}");
    let got = render(&[user(Json::str("hi")), assistant(Json::Null, vec![])]);
    assert_eq!(got.matches("<|im_start|>assistant").count(), 1, "{got}");
    // a content Python cannot iterate fails the render instead of being dropped
    let error = pinned().render(&ChatInput {
        messages: &[
            user(Json::str("hi")),
            assistant(Json::Number(42.into()), vec![]),
            user(Json::str("again")),
        ],
        tools: None,
        add_generation_prompt: false,
        kwargs: vec![],
    });
    assert!(error.is_err());
    // the typed path takes the same turns out, native renderer included
    let typed = |role, content| Message {
        role,
        content,
        reasoning: Some("thought"),
        parts: None,
    };
    let messages = [
        typed(Role::User, "hi"),
        typed(Role::Assistant, " "),
        typed(Role::User, "again"),
    ];
    let native = render_with_tools(&messages, Effort::XHigh, &[]).unwrap();
    assert_eq!(native, format!("{tail}<|im_start|>assistant\n<think>\n"));
    assert_eq!(
        render_via_template(&messages, Effort::XHigh, &[])
            .unwrap()
            .0,
        native
    );
}

#[test]
fn rejects_unrepresentable_message_order() {
    let system = Message {
        role: Role::System,
        content: "rules",
        reasoning: None,
        parts: None,
    };
    let user = Message {
        role: Role::User,
        content: "question",
        reasoning: None,
        parts: None,
    };
    assert!(render(&[user, system], Effort::XHigh).is_err());
    assert!(render(&[system], Effort::XHigh).is_err());
    assert!(render(&[], Effort::XHigh).is_err());
}

#[test]
fn efforts_select_the_template_instructions() {
    let user = [Message {
        role: Role::User,
        content: "hi",
        reasoning: None,
        parts: None,
    }];
    let text = |effort| render(&user, effort).unwrap();
    assert!(text(Effort::XHigh).contains("Reasoning effort is set to xhigh."));
    assert!(text(Effort::High).contains("Reasoning effort is set to xhigh."));
    assert!(text(Effort::Low).contains("Reasoning effort is set to low."));
    assert_eq!(
        text(Effort::Medium),
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(
        text(Effort::None),
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn raise_exception_surfaces_the_template_message() {
    let messages = [Json::object([
        ("role", Json::str("tool")),
        ("content", Json::str("x")),
    ])];
    let bad = pinned().render(&ChatInput {
        messages: &[Json::object([
            ("role", Json::str("robot")),
            ("content", Json::str("x")),
        ])],
        tools: None,
        add_generation_prompt: true,
        kwargs: vec![],
    });
    assert_eq!(bad.unwrap_err(), "Unexpected message role.");
    let effort = pinned().render(&ChatInput {
        messages: &[Json::object([
            ("role", Json::str("user")),
            ("content", Json::str("x")),
        ])],
        tools: None,
        add_generation_prompt: true,
        kwargs: vec![("reasoning_effort", Json::str("extreme"))],
    });
    assert_eq!(
        effort.unwrap_err(),
        "Unexpected reasoning effort extreme. Supported types are xhigh (default), medium, and low."
    );
    let _ = messages;
}

#[test]
fn tojson_matches_python_json_dumps() {
    let renderer = Renderer::new("{{ value | tojson }}").unwrap();
    let render = |json: &str| {
        let value: Json = serde_json::from_str(json).unwrap();
        let mut context = BTreeMap::new();
        context.insert("value", Value::from_serialize(&value));
        renderer
            .env
            .get_template("chat")
            .unwrap()
            .render(&context)
            .unwrap()
    };
    assert_eq!(
        render(r#"{"b": 1, "a": [1.0, 2.5, "x\ny"], "c": null, "d": true}"#),
        r#"{"b": 1, "a": [1.0, 2.5, "x\ny"], "c": null, "d": true}"#
    );
    assert_eq!(
        render(r#"["é", "\u0001", "\u007f", "😀", "\u2028"]"#),
        "[\"é\", \"\\u0001\", \"\u{7f}\", \"😀\", \"\u{2028}\"]"
    );
    assert_eq!(
        render("[1e16, 1e15, 1.5e-5, 0.0001, 123456789012345680000.0, -0.0, 100.0]"),
        "[1e+16, 1000000000000000.0, 1.5e-05, 0.0001, 1.2345678901234568e+20, -0.0, 100.0]"
    );
    assert_eq!(
        render("[18446744073709551615, -9223372036854775808]"),
        "[18446744073709551615, -9223372036854775808]"
    );
}

#[test]
fn trim_is_pythons_strip() {
    let renderer = Renderer::new("[{{ value | trim }}]").unwrap();
    let render = |text: &str| {
        let mut context = BTreeMap::new();
        context.insert("value", Value::from(text));
        renderer
            .env
            .get_template("chat")
            .unwrap()
            .render(&context)
            .unwrap()
    };
    // U+001C..U+001F are whitespace to Python's str.strip() but not to Unicode White_Space
    assert_eq!(render("\u{1c}\u{1f} a b \u{a0}\u{3000}\n"), "[a b]");
}

#[test]
fn objects_keep_the_order_they_were_written_in() {
    let tools: Vec<Json> =
        serde_json::from_str(r#"[{"type":"function","function":{"name":"f","parameters":{"z":1,"a":{"y":2,"b":3}}}}]"#)
            .unwrap();
    let out = pinned()
        .render(&ChatInput {
            messages: &[Json::object([
                ("role", Json::str("user")),
                ("content", Json::str("x")),
            ])],
            tools: Some(&tools),
            add_generation_prompt: true,
            kwargs: vec![("enable_thinking", Json::Bool(false))],
        })
        .unwrap();
    assert!(out.contains(r#"{"type": "function", "function": {"name": "f", "parameters": {"z": 1, "a": {"y": 2, "b": 3}}}}"#), "{out}");
}
