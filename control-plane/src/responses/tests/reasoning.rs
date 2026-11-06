//! Reasoning blocks: marker splitting, effort and the pinned template.

use super::super::*;
use super::fixtures::{make_request, test_tokenizer};
use crate::codec::QwenCodec;
use leleka_gateway_domain::output::{AtEndPlan, OutputError, OutputEvent, ReadPlan, output_items};
use std::fs;

/// The events of a generation read at its end, with reasoning on and `tools` as the request's flat declarations.
fn read_events(
    tokenizer: &QwenCodec,
    ids: &[u32],
    finish: Finish,
    tools: Option<Vec<Value>>,
) -> Result<(Vec<OutputEvent>, Vec<OutputEvent>), OutputError> {
    let plan = AtEndPlan {
        reasoning: true,
        tools,
        recovery: false,
        keep_raw: false,
    };
    let mut decoder = tokenizer.output_decoder(ReadPlan::AtEnd(plan));
    let mut previews = Vec::new();
    for id in ids {
        previews.extend(decoder.push(*id)?);
    }
    Ok((previews, decoder.finish(finish)?))
}

fn reasoned(text: &str, complete: bool, tokens: u64) -> OutputEvent {
    OutputEvent::Reasoned {
        text: text.into(),
        complete,
        tokens,
    }
}

#[test]
fn reasoning_marker_and_unicode_split_at_every_byte() {
    let (tokenizer, root) = test_tokenizer();
    let text = "Коротка думка</think>\n\n4";
    // the vocabulary has one token per byte: every push splits the marker and the characters at a new place
    let ids = tokenizer.encode(text, false).unwrap();
    let (previews, events) = read_events(&tokenizer, &ids, Finish::Stop, None).unwrap();
    let shown: String = previews
        .iter()
        .map(|event| match event {
            OutputEvent::ReasoningDelta(piece) => piece.as_str(),
            _ => "",
        })
        .collect();
    assert_eq!(shown, "Коротка думка");
    for special in [false, true] {
        let ids = tokenizer.encode("Reason.</think>\n\n4", special).unwrap();
        let (_, events) = read_events(&tokenizer, &ids, Finish::Stop, None).unwrap();
        let tokens = if special { 8 } else { 15 };
        let answer = OutputEvent::Text("4".into());
        assert_eq!(events, vec![reasoned("Reason.", true, tokens), answer]);
    }
    assert_eq!(events.len(), 2);
    fs::remove_dir_all(root).unwrap();
}

const LOOKUP_CALL: &str = concat!(
    "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n",
    "</tool_call>"
);

fn lookup_tools() -> Vec<Value> {
    vec![json!({"name":"lookup","parameters":{"properties":{"city":{"type":"string"}}}})]
}

/// The same tokens without a call stay the old failure; a token-limit stop never takes the calls.
fn assert_no_call_stays_the_old_failure(tokenizer: &QwenCodec, tools: &[Value]) {
    let ids = tokenizer.encode("No call here", false).unwrap();
    let err = read_events(tokenizer, &ids, Finish::Stop, Some(tools.to_vec()));
    let message = "reasoning ended without </think>".to_owned();
    assert_eq!(err.err(), Some(OutputError::Decode(message)));
}

fn assert_plan_then_declared_call_items(events: Vec<OutputEvent>) {
    let (items, _) = output_items(events, "resp_x_1");
    assert!(matches!(
        items[0],
        OutputItem::Reasoning { complete: true, .. }
    ));
    assert!(matches!(&items[1], OutputItem::FunctionCall { name, .. } if name == "lookup"));
}

#[test]
fn a_stop_without_think_close_that_ends_on_a_declared_call_is_reasoning_then_the_call() {
    let (tokenizer, root) = test_tokenizer();
    let tools = lookup_tools();
    let ids = tokenizer
        .encode(&format!("Plan: look it up.\n\n{LOOKUP_CALL}"), false)
        .unwrap();
    assert_no_call_stays_the_old_failure(tokenizer.as_ref(), &tools);
    let (_, events) = read_events(&tokenizer, &ids, Finish::Stop, Some(tools.clone())).unwrap();
    let OutputEvent::Reasoned { text, tokens, .. } = &events[0] else {
        panic!("the reasoning comes first: {events:?}");
    };
    assert_eq!(text, "Plan: look it up.\n\n");
    assert!(*tokens > 0 && *tokens < ids.len() as u64);
    assert!(matches!(&events[1], OutputEvent::Call { name, .. } if name == "lookup"));
    let undeclared = read_events(&tokenizer, &ids, Finish::Stop, None);
    assert!(undeclared.is_err());
    let limited = read_events(&tokenizer, &ids, Finish::Length, Some(tools))
        .unwrap()
        .1;
    assert!(matches!(
        limited[0],
        OutputEvent::Reasoned {
            complete: false,
            ..
        }
    ));
    assert_plan_then_declared_call_items(events);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn reasoning_effort_uses_pinned_template_and_validates_options() {
    let default = make_request(json!({}));
    assert_eq!(reasoning_effort(&default).unwrap(), Effort::XHigh);
    assert!(
        render_request_prompt(&default)
            .unwrap()
            .ends_with("<think>\n")
    );
    for effort in ["none", "low", "medium", "high", "xhigh"] {
        let r = make_request(json!({"reasoning":{"effort":effort,"summary":"auto"}}));
        assert!(r.validate().is_ok());
        let prompt = render_request_prompt(&r).unwrap();
        assert_eq!(prompt.ends_with("</think>\n\n"), effort == "none");
        if effort == "low" {
            assert!(prompt.contains("Keep your thinking brief"));
        }
    }
    for value in [
        json!({"effort":"invalid"}),
        json!({"effort":7}),
        json!({"summary":"detailed"}),
        json!("low"),
    ] {
        assert!(make_request(json!({"reasoning":value})).validate().is_err());
    }
}
