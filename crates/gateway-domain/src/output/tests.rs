//! Unit tests of the output decoder over a decoder that maps each id to fixed bytes.

use super::*;
use leleka_worker_protocol::Finish;
use serde_json::{Value, json};

fn lookup() -> Vec<Value> {
    vec![json!({"type": "function", "name": "lookup", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]
    }})]
}

const CALL: &str = "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";

/// All events of a script read under `plan`: the events of each push, then those of the finish.
fn run(
    text: &str,
    plan: ReadPlan<'_>,
    finish: Finish,
) -> (Vec<OutputEvent>, Result<Vec<OutputEvent>, OutputError>) {
    let mut decoder = OutputDecoder::scripted(text, plan);
    let mut pushed = Vec::new();
    for id in 0..text.len() as u32 {
        pushed.extend(decoder.push(id).unwrap());
    }
    (pushed, decoder.finish(finish))
}

fn at_end(reasoning: bool, tools: Option<Vec<Value>>) -> ReadPlan<'static> {
    ReadPlan::AtEnd(AtEndPlan {
        reasoning,
        tools,
        recovery: false,
        keep_raw: false,
    })
}

fn live(tools: Option<&[Value]>) -> ReadPlan<'_> {
    ReadPlan::Live(LivePlan {
        tools,
        recovery: false,
        keep_raw: false,
    })
}

fn text(value: &str) -> OutputEvent {
    OutputEvent::Text(value.to_owned())
}

#[test]
fn a_live_reading_without_tools_passes_the_text_on() {
    let (pushed, finished) = run("Hello", live(None), Finish::Stop);
    assert_eq!(pushed, ["H", "e", "l", "l", "o"].map(text));
    assert_eq!(finished.unwrap(), vec![]);
}

#[test]
fn a_live_reading_with_tools_publishes_a_call_when_it_is_whole() {
    let tools = lookup();
    let script = format!("Checking.\n{CALL}");
    let (pushed, finished) = run(&script, live(Some(&tools)), Finish::Stop);
    let events: Vec<_> = pushed.into_iter().chain(finished.unwrap()).collect();
    let call = OutputEvent::Call {
        name: "lookup".into(),
        arguments: json!({"city": "Oslo"}),
    };
    assert!(events.contains(&call), "{events:?}");
    let words: String = events
        .iter()
        .filter_map(|event| match event {
            OutputEvent::Text(piece) => Some(piece.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(words, "Checking.");
}

#[test]
fn reasoning_is_previewed_and_returned_whole_at_the_end() {
    let (pushed, finished) = run("think</think>\n\nanswer", at_end(true, None), Finish::Stop);
    assert_eq!(
        pushed,
        ["t", "h", "i", "n", "k"].map(|piece| OutputEvent::ReasoningDelta(piece.into()))
    );
    let reasoned = OutputEvent::Reasoned {
        text: "think".into(),
        complete: true,
        tokens: 13,
    };
    assert_eq!(finished.unwrap(), vec![reasoned, text("answer")]);
}

#[test]
fn unclosed_reasoning_is_incomplete_at_the_length_limit_and_an_error_otherwise() {
    let (_, finished) = run("still", at_end(true, None), Finish::Length);
    let reasoned = OutputEvent::Reasoned {
        text: "still".into(),
        complete: false,
        tokens: 5,
    };
    assert_eq!(finished.unwrap(), vec![reasoned]);
    let (_, finished) = run("still", at_end(true, None), Finish::Stop);
    assert_eq!(
        finished,
        Err(OutputError::Decode(
            "reasoning ended without </think>".into()
        ))
    );
}

#[test]
fn calls_that_end_unclosed_reasoning_are_its_answer() {
    let script = format!("I will look.\n{CALL}");
    let (_, finished) = run(&script, at_end(true, Some(lookup())), Finish::Stop);
    let events = finished.unwrap();
    assert!(
        matches!(&events[0], OutputEvent::Reasoned { text, complete: true, tokens: 13 } if text == "I will look.\n")
    );
    assert!(matches!(&events[1], OutputEvent::Call { name, .. } if name == "lookup"));
}

#[test]
fn an_answer_without_calls_is_one_text_event_even_when_empty() {
    let (_, finished) = run("", at_end(false, None), Finish::Stop);
    assert_eq!(finished.unwrap(), vec![text("")]);
    let (_, finished) = run("", at_end(false, Some(lookup())), Finish::Stop);
    assert_eq!(finished.unwrap(), vec![text("")]);
}

#[test]
fn a_bad_call_is_a_parse_error_and_a_bad_id_a_decode_error() {
    let script = "<tool_call><function=nope></function></tool_call>";
    let (_, finished) = run(script, at_end(false, Some(lookup())), Finish::Stop);
    assert!(matches!(finished, Err(OutputError::Parse(_))));
    let mut decoder = OutputDecoder::scripted("", at_end(false, None));
    assert_eq!(
        decoder.push(0),
        Err(OutputError::Decode("no token 0".into()))
    );
}

#[test]
fn items_number_calls_by_their_place_in_the_answer() {
    let events = vec![
        OutputEvent::Reasoned {
            text: "r".into(),
            complete: true,
            tokens: 3,
        },
        text("a"),
        OutputEvent::Call {
            name: "f".into(),
            arguments: json!({"x": 1}),
        },
    ];
    let (items, tokens) = output_items(events, "resp_ab_1");
    assert_eq!(tokens, 3);
    assert!(
        matches!(&items[2], crate::responses::OutputItem::FunctionCall { call_id, .. } if call_id == "call_ab_1_1")
    );
}

#[test]
fn the_reasoning_marker_and_characters_may_split_anywhere() {
    let input = "Коротка думка</think>\n\n4".as_bytes();
    for split in 0..=input.len() {
        let mut stream = super::reasoning_split::ReasoningSplit::default();
        let shown = stream.push(&input[..split]) + &stream.push(&input[split..]);
        assert_eq!(shown, "Коротка думка", "split at {split}");
        assert!(stream.finish().is_empty());
    }
}

#[test]
fn utf8_waits_for_a_whole_character_and_replaces_what_stays_cut() {
    let mut pending = vec![0xe2, 0x82];
    assert_eq!(drain_utf8(&mut pending, false), "");
    pending.push(0xac);
    assert_eq!(drain_utf8(&mut pending, false), "\u{20ac}");
    pending.extend_from_slice(&[0xf0, 0x9f]);
    assert_eq!(drain_utf8(&mut pending, true), "\u{fffd}");
}
