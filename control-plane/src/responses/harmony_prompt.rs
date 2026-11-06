//! The Harmony prompt of a gpt-oss request: the Responses `instructions`, `input` items, tools and
//! `tool_choice` become the conversation that `leleka_harmony::render` turns into the model's prompt.
//!
//! This mirrors `render_request_prompt` (the Qwen path): the same validation of replayed items and the
//! same instruction sentences for forced, required, allowed and sequential tool use and for structured
//! output. Keep the two in step. Differences that come from the format: instructions go to the single
//! developer message; reasoning of earlier turns is not replayed (the template drops it), except for a
//! tool-call message where the template keeps it; custom tools are not supported.

use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub use leleka_gateway_domain::responses::PromptDate;
#[cfg(test)]
use leleka_gateway_domain::responses::render_at;
use leleka_gateway_domain::responses::{civil_date, render_dated};
#[cfg(test)]
use serde_json::Value;

use super::CreateRequest;

static PROMPT_DATE: OnceLock<PromptDate> = OnceLock::new();

/// Choose the date mode for the rest of the process (once, at start; later calls are ignored).
pub fn set_prompt_date(mode: PromptDate) {
    let _ = PROMPT_DATE.set(mode);
}

pub(super) fn today() -> String {
    civil_date(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    )
}

/// Render the Harmony prompt for `request` with today's date. The special markers are written as
/// sentinel characters, which the gpt-oss codec turns into the special tokens: text from the client can
/// never forge a marker.
pub(super) fn render(request: &CreateRequest) -> Result<String, String> {
    match PROMPT_DATE.get().unwrap_or(&PromptDate::Utc) {
        PromptDate::Utc => render_dated(request, Some(&today()), true),
        PromptDate::Fixed(date) => render_dated(request, Some(date), true),
        PromptDate::None => render_dated(request, None, true),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(super) fn request(body: Value) -> CreateRequest {
        let mut value = json!({"model": "gpt-oss"});
        value
            .as_object_mut()
            .unwrap()
            .extend(body.as_object().unwrap().clone());
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn dates_are_civil_utc() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(951_782_400), "2000-02-29");
        assert_eq!(civil_date(1_760_400_000), "2025-10-14");
        assert_eq!(civil_date(1_791_936_000 + 86_399), "2026-10-14");
        assert_eq!(civil_date(4_102_444_799), "2099-12-31");
    }

    #[test]
    fn a_plain_question_renders_the_harmony_prompt() {
        let prompt = render_at(&request(json!({"input": "Hi"})), "2026-10-14", false).unwrap();
        assert_eq!(
            prompt,
            concat!(
                "<|start|>system<|message|>You are ChatGPT, a large language model trained by Ope",
                "nAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-10-14\n\nReasoning: high\n\n",
                "# Valid channels: analysis, commentary, final. Channel must be included for ever",
                "y message.<|end|><|start|>user<|message|>Hi<|end|><|start|>assistant"
            )
        );
    }

    #[test]
    fn instructions_effort_and_constraints_go_to_the_developer_message() {
        let parameters =
            json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]});
        let tool =
            json!({"type": "function", "name": "f", "description": "F.", "parameters": parameters});
        let prompt = render_at(
            &request(json!({
                "instructions": "Be brief.",
                "reasoning": {"effort": "low"},
                "input": [
                    {"role": "developer", "content": "Prefer SI units."},
                    {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}
                ],
                "parallel_tool_calls": false,
                "tools": [tool]
            })),
            "2026-10-14",
            false,
        )
        .unwrap();
        assert!(prompt.contains("Reasoning: low"));
        assert!(prompt.contains(concat!(
            "<|start|>developer<|message|># Instructions\n\nBe brief.\n\nUse at most one tool",
            " call in this response.\n\nPrefer SI units.\n\n# Tools\n\n## functions\n\nnamesp",
            "ace functions {\n\n// F.\ntype f = (_: {\na: string\n}) => any;\n\n} // namespac",
            "e functions<|end|>"
        )));
        assert!(prompt.ends_with("<|start|>user<|message|>Hi<|end|><|start|>assistant"));
    }

    #[test]
    fn a_tool_round_trip_with_reasoning_is_replayed_in_harmony_form() {
        let parameters = json!({"type": "object", "properties": {"q": {"type": "string"}}});
        let tool = json!({"type": "function", "name": "lookup", "description": "Look up.", "parameters": parameters});
        let prompt = render_at(
            &request(json!({
                "tools": [tool],
                "input": [
                    {"role": "user", "content": "Find x"},
                    {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Need lookup."}]},
                    {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{\"q\":\"x\"}"},
                    {"type": "function_call_output", "call_id": "c1", "output": "found"}
                ]
            })),
            "2026-10-14",
            false,
        )
        .unwrap();
        assert!(prompt.ends_with(concat!(
            "<|start|>user<|message|>Find x<|end|><|start|>assistant<|channel|>analysis<|mess",
            "age|>Need lookup.<|end|><|start|>assistant to=functions.lookup<|channel|>comment",
            "ary json<|message|>{\"q\": \"x\"}<|call|><|start|>functions.lookup to=assistant<",
            "|channel|>commentary<|message|>\"found\"<|end|><|start|>assistant"
        )));
    }

    fn declaration(name: &str, description: &str) -> Value {
        json!({"type": "function", "name": name, "description": description, "parameters": {"type": "object"}})
    }

    fn call_item(name: &str, arguments: &str) -> Value {
        json!({"type": "function_call", "call_id": "c", "name": name, "arguments": arguments})
    }

    /// Two calls whose outputs arrive in the opposite order.
    fn parallel_transcript() -> Value {
        json!([
            {"role": "user", "content": "Both"},
            {"type": "function_call", "call_id": "1", "name": "a", "arguments": "{}"},
            {"type": "function_call", "call_id": "2", "name": "b", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "2", "output": "B-out"},
            {"type": "function_call_output", "call_id": "1", "output": "A-out"}
        ])
    }

    #[test]
    fn parallel_calls_become_sequential_call_and_output_pairs_in_call_order() {
        let prompt = render_at(
            &request(json!({
                "tools": [declaration("a", "A."), declaration("b", "B.")],
                "input": parallel_transcript()
            })),
            "2026-10-14",
            false,
        )
        .unwrap();
        let a = prompt.find("to=functions.a<|channel|>").unwrap();
        let b = prompt.find("to=functions.b<|channel|>").unwrap();
        assert!(a < b);
        assert!(prompt.contains(concat!(
            "<|start|>functions.a to=assistant<|channel|>commentary<|message|>\"A-out\"<|end|",
            "><|start|>assistant to=functions.b"
        )));
        assert!(prompt.contains(concat!(
            "<|start|>functions.b to=assistant<|channel|>commentary<|message|>\"B-out\"<|end|",
            "><|start|>assistant"
        )));
    }

    /// Transcripts the Qwen path refuses and the reason each is refused for (first half).
    fn invalid_transcripts_of_roles_and_calls() -> Vec<(Value, &'static str)> {
        let user = json!({"role": "user", "content": "x"});
        let call = call_item;
        vec![
            (
                json!({"input": [{"role": "assistant", "content": "x"}]}),
                "final user",
            ),
            (
                json!({"input": [user.clone(), call("f", "{}")]}),
                "all tool outputs",
            ),
            (
                json!({"input": [{"type": "function_call_output", "call_id": "c", "output": "x"}]}),
                "unresolved",
            ),
            (
                json!({"input": [user.clone(), call("bad name", "{}")]}),
                "ASCII letters",
            ),
            (json!({"input": [user, call("f", "[1]")]}), "object"),
        ]
    }

    /// The second half: custom calls, reasoning without an answer and a non-list input.
    fn invalid_transcripts_of_kinds() -> Vec<(Value, &'static str)> {
        let user = json!({"role": "user", "content": "x"});
        let reasoning =
            json!({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "t"}]});
        vec![
            (
                json!({"input": [{"type": "custom_tool_call", "call_id": "c", "name": "f", "input": "x"}]}),
                "custom",
            ),
            (json!({"input": [user, reasoning]}), "reasoning replay"),
            (json!({"input": 5}), "input must be"),
        ]
    }

    #[test]
    fn invalid_transcripts_are_refused_like_the_qwen_path() {
        let cases = [
            invalid_transcripts_of_roles_and_calls(),
            invalid_transcripts_of_kinds(),
        ]
        .concat();
        for (body, reason) in cases {
            let error = render_at(&request(body.clone()), "2026-10-14", false).unwrap_err();
            assert!(error.contains(reason), "{body}: {error}");
        }
    }
}

#[cfg(test)]
mod prompt_date_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_date_mode_is_utc_none_or_a_real_date() {
        assert_eq!(PromptDate::parse("utc"), Ok(PromptDate::Utc));
        assert_eq!(PromptDate::parse(" none "), Ok(PromptDate::None));
        assert_eq!(
            PromptDate::parse("2026-10-17"),
            Ok(PromptDate::Fixed("2026-10-17".into()))
        );
        assert!(PromptDate::parse("2024-02-29").is_ok());
        for bad in [
            "",
            "today",
            "2026-13-01",
            "2026-02-29",
            "2026-00-10",
            "2026-4-1",
            "26-04-01",
            "2026-04-31",
            "2026/04/01",
            "2026-04-01x",
        ] {
            assert!(PromptDate::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn without_a_date_only_that_line_is_missing_from_the_prompt() {
        let request = super::tests::request(json!({"input": "Hi", "instructions": "Be brief."}));
        let with = render_at(&request, "2026-10-14", true).unwrap();
        let without = render_dated(&request, None, true).unwrap();
        assert!(with.contains("Current date: 2026-10-14\n\n"));
        assert!(!without.contains("Current date"));
        assert_eq!(with.replace("Current date: 2026-10-14\n", ""), without);
        // two requests on different days now give the same prefix
        let tomorrow = render_at(&request, "2026-10-15", true).unwrap();
        assert_ne!(with, tomorrow);
    }
}
