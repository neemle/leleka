//! Unit tests of the output decoders over a decoder that maps each id to fixed bytes.

use super::utf8::drain_utf8;
use super::*;
use leleka_worker_protocol::Finish;
use serde_json::{Value, json};

fn lookup() -> Vec<Value> {
    vec![json!({"type": "function", "name": "lookup", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]
    }})]
}

const CALL: &str = "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";

fn text(value: &str) -> OutputEvent {
    OutputEvent::Text(value.to_owned())
}

fn live_plan(tools: Option<&[Value]>, keep_raw: bool) -> LivePlan<'_> {
    LivePlan {
        tools,
        recovery: false,
        keep_raw,
    }
}

fn at_end_plan(reasoning: bool, tools: Option<Vec<Value>>) -> AtEndPlan {
    AtEndPlan {
        reasoning,
        preview: true,
        tools,
        recovery: false,
        keep_raw: false,
    }
}

type Run = (Vec<OutputEvent>, Result<Vec<OutputEvent>, OutputError>);

/// The events of each push of a live reading, then those of its finish.
fn run_live(script: &str, plan: LivePlan<'_>, finish: Finish) -> Run {
    let mut decoder = LiveDecoder::scripted(script, plan);
    let pushed = (0..script.len() as u32)
        .flat_map(|id| decoder.push(id).unwrap())
        .collect();
    (pushed, decoder.finish(finish))
}

/// The same for a reading at the end.
fn run_at_end(script: &str, plan: AtEndPlan, finish: Finish) -> Run {
    let mut decoder = AtEndDecoder::scripted(script, plan);
    let pushed = (0..script.len() as u32)
        .flat_map(|id| decoder.push(id).unwrap())
        .collect();
    (pushed, decoder.finish(finish))
}

fn reasoned(value: &str, complete: bool, tokens: u64) -> OutputEvent {
    OutputEvent::Reasoned {
        text: value.to_owned(),
        complete,
        tokens,
    }
}

#[test]
fn a_live_reading_without_tools_passes_the_text_on() {
    let (pushed, finished) = run_live("Hello", live_plan(None, false), Finish::Stop);
    assert_eq!(pushed, ["H", "e", "l", "l", "o"].map(text));
    assert_eq!(finished.unwrap(), vec![]);
}

#[test]
fn a_live_reading_with_tools_publishes_a_call_when_it_is_whole() {
    let tools = lookup();
    let script = format!("Checking.\n{CALL}");
    let (pushed, finished) = run_live(&script, live_plan(Some(&tools), false), Finish::Stop);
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
fn a_live_reading_keeps_the_text_for_the_debug_copy_only_when_asked() {
    let mut kept = LiveDecoder::scripted("abc", live_plan(None, true));
    let mut dropped = LiveDecoder::scripted("abc", live_plan(None, false));
    for id in 0..3 {
        kept.push(id).unwrap();
        dropped.push(id).unwrap();
    }
    assert_eq!(kept.raw_text(), Some("abc"));
    assert_eq!(dropped.raw_text(), None);
}

#[test]
fn a_live_reading_ends_a_character_that_stays_cut_as_a_replacement() {
    let mut decoder = LiveDecoder::scripted("", live_plan(None, false));
    assert_eq!(
        decoder.push(0),
        Err(OutputError::Decode("no token 0".into()))
    );
    let mut cut = LiveDecoder::scripted("\u{20ac}", live_plan(None, false));
    assert_eq!(cut.push(0).unwrap(), vec![]);
    assert_eq!(cut.finish(Finish::Length).unwrap(), vec![text("\u{fffd}")]);
}

#[test]
fn reasoning_is_previewed_and_returned_whole_at_the_end() {
    let script = "think</think>\n\nanswer";
    let (pushed, finished) = run_at_end(script, at_end_plan(true, None), Finish::Stop);
    let pieces = ["t", "h", "i", "n", "k"].map(|piece| OutputEvent::ReasoningDelta(piece.into()));
    assert_eq!(pushed, pieces);
    assert_eq!(
        finished.unwrap(),
        vec![reasoned("think", true, 13), text("answer")]
    );
}

#[test]
fn nothing_is_previewed_when_the_plan_says_nobody_watches() {
    let plan = AtEndPlan {
        preview: false,
        ..at_end_plan(true, None)
    };
    let (pushed, finished) = run_at_end("think</think>\n\nanswer", plan, Finish::Stop);
    assert_eq!(pushed, vec![]);
    assert_eq!(
        finished.unwrap(),
        vec![reasoned("think", true, 13), text("answer")]
    );
}

#[test]
fn unclosed_reasoning_is_incomplete_at_the_length_limit_and_an_error_otherwise() {
    let (_, finished) = run_at_end("still", at_end_plan(true, None), Finish::Length);
    assert_eq!(finished.unwrap(), vec![reasoned("still", false, 5)]);
    let (_, finished) = run_at_end("still", at_end_plan(true, None), Finish::Stop);
    let message = "reasoning ended without </think>".to_owned();
    assert_eq!(finished, Err(OutputError::Decode(message)));
}

#[test]
fn calls_that_end_unclosed_reasoning_are_its_answer() {
    let script = format!("I will look.\n{CALL}");
    let mut decoder = AtEndDecoder::scripted(&script, at_end_plan(true, Some(lookup())));
    for id in 0..script.len() as u32 {
        decoder.push(id).unwrap();
    }
    let events = decoder.finish(Finish::Stop).unwrap();
    assert_eq!(events[0], reasoned("I will look.\n", true, 13));
    assert!(matches!(&events[1], OutputEvent::Call { name, .. } if name == "lookup"));
    assert!(decoder.accepted_call_in_reasoning());
}

#[test]
fn an_answer_without_calls_is_one_text_event_even_when_empty() {
    let (_, finished) = run_at_end("", at_end_plan(false, None), Finish::Stop);
    assert_eq!(finished.unwrap(), vec![text("")]);
    let (_, finished) = run_at_end("", at_end_plan(false, Some(lookup())), Finish::Stop);
    assert_eq!(finished.unwrap(), vec![text("")]);
}

#[test]
fn a_bad_call_is_a_parse_error_and_a_bad_id_a_decode_error() {
    let script = "<tool_call><function=nope></function></tool_call>";
    let (_, finished) = run_at_end(script, at_end_plan(false, Some(lookup())), Finish::Stop);
    assert!(matches!(finished, Err(OutputError::Parse(_))));
    let mut decoder = AtEndDecoder::scripted("", at_end_plan(false, None));
    assert_eq!(
        decoder.push(0),
        Err(OutputError::Decode("no token 0".into()))
    );
}

#[test]
fn the_debug_copy_of_a_refused_answer_is_kept_only_when_asked() {
    let answer = "<tool_call><function=nope></function></tool_call>";
    let script = format!("r</think>\n\n{answer}");
    for (keep_raw, expected) in [(true, Some((Some("r"), answer))), (false, None)] {
        let plan = AtEndPlan {
            keep_raw,
            ..at_end_plan(true, Some(lookup()))
        };
        let mut decoder = AtEndDecoder::scripted(&script, plan);
        for id in 0..script.len() as u32 {
            decoder.push(id).unwrap();
        }
        assert!(decoder.finish(Finish::Stop).is_err());
        assert_eq!(decoder.split_text(), expected);
    }
}

#[test]
fn a_generation_ends_once() {
    let mut live = LiveDecoder::scripted("ab", live_plan(None, false));
    live.finish(Finish::Stop).unwrap();
    assert!(live.finish(Finish::Stop).is_err());
    assert!(live.push(0).is_err());
    let mut at_end = AtEndDecoder::scripted("ab", at_end_plan(false, None));
    at_end.finish(Finish::Stop).unwrap();
    assert!(at_end.finish(Finish::Stop).is_err());
    assert!(at_end.push(0).is_err());
}

#[test]
fn items_number_calls_by_their_place_in_the_answer() {
    let events = vec![
        reasoned("r", true, 3),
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
        let mut stream = super::reasoning_preview::ReasoningPreview::default();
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

#[test]
fn nobody_watching_still_counts_the_tokens_and_cuts_a_reasoning_at_the_length_limit() {
    let plan = || AtEndPlan {
        preview: false,
        ..at_end_plan(true, None)
    };
    let (pushed, finished) = run_at_end("a long thought", plan(), Finish::Length);
    assert_eq!(pushed, vec![]);
    assert_eq!(
        finished.unwrap(),
        vec![reasoned("a long thought", false, 14)]
    );
}

/// The ids of a script whose tokens hold several bytes each: the marker is split over two of them.
fn tokens_of_a_split_marker() -> [&'static str; 4] {
    ["r\u{e9}", "x</thi", "nk>y", "\n\nok"]
}

#[test]
fn the_reasoning_tokens_do_not_depend_on_who_watches() {
    let counts: Vec<_> = [true, false]
        .into_iter()
        .map(|preview| {
            let plan = AtEndPlan {
                preview,
                ..at_end_plan(true, None)
            };
            let mut decoder = AtEndDecoder::scripted_tokens(&tokens_of_a_split_marker(), plan);
            for id in 0..4 {
                decoder.push(id).unwrap();
            }
            decoder.finish(Finish::Stop).unwrap()
        })
        .collect();
    assert_eq!(counts[0], counts[1]);
    assert_eq!(counts[0][0], reasoned("r\u{e9}x", true, 3));
    assert_eq!(counts[0][1], text("y\n\nok"));
}
