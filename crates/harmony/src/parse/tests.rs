//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use Piece::{Special as S, Text as T};

fn run(pieces: &[Piece]) -> Vec<Event> {
    let mut p = HarmonyParser::new();
    pieces.iter().flat_map(|x| p.push(*x)).collect()
}

fn reasoning(s: &str) -> Event {
    Event::Reasoning(s.into())
}

fn content(s: &str) -> Event {
    Event::Content(s.into())
}

#[test]
fn analysis_then_final_then_return() {
    let events = run(&[
        S(Special::Channel),
        T("analysis"),
        S(Special::Message),
        T("Let me "),
        T("think."),
        S(Special::End),
        S(Special::Start),
        T("assistant"),
        S(Special::Channel),
        T("final"),
        S(Special::Message),
        T("Paris."),
        S(Special::Return),
    ]);
    assert_eq!(
        events,
        vec![
            reasoning("Let me "),
            reasoning("think."),
            content("Paris."),
            Event::Returned
        ]
    );
}

#[test]
fn tool_call_with_recipient_after_the_channel() {
    let events = run(&[
        S(Special::Channel),
        T("commentary to=functions.get_weather "),
        S(Special::Constrain),
        T("json"),
        S(Special::Message),
        T("{\"city\":"),
        T("\"Paris\"}"),
        S(Special::Call),
    ]);
    assert_eq!(
        events,
        vec![
            Event::ToolCallStart {
                index: 0,
                name: "get_weather".into()
            },
            Event::ToolCallArguments("{\"city\":".into()),
            Event::ToolCallArguments("\"Paris\"}".into()),
            Event::ToolCallEnd,
            Event::Called
        ]
    );
}

#[test]
fn tool_call_with_recipient_in_the_start_header() {
    let events = run(&[
        S(Special::Start),
        T("assistant to=functions.f"),
        S(Special::Channel),
        T("commentary json"),
        S(Special::Message),
        T("{}"),
        S(Special::Call),
    ]);
    assert_eq!(
        events,
        vec![
            Event::ToolCallStart {
                index: 0,
                name: "f".into()
            },
            Event::ToolCallArguments("{}".into()),
            Event::ToolCallEnd,
            Event::Called
        ]
    );
}

#[test]
fn analysis_a_preamble_and_two_tool_calls_in_one_generation() {
    let events = run(&[
        S(Special::Channel),
        T("analysis"),
        S(Special::Message),
        T("plan"),
        S(Special::End),
        S(Special::Start),
        T("assistant"),
        S(Special::Channel),
        T("commentary"),
        S(Special::Message),
        T("I will check."),
        S(Special::End),
        S(Special::Start),
        T("assistant"),
        S(Special::Channel),
        T("commentary to=functions.a "),
        S(Special::Constrain),
        T("json"),
        S(Special::Message),
        T("{}"),
        S(Special::End),
        S(Special::Start),
        T("assistant"),
        S(Special::Channel),
        T("commentary to=functions.b "),
        S(Special::Constrain),
        T("json"),
        S(Special::Message),
        T("{\"x\":1}"),
        S(Special::Call),
    ]);
    assert_eq!(
        events,
        vec![
            reasoning("plan"),
            content("I will check."),
            Event::ToolCallStart {
                index: 0,
                name: "a".into()
            },
            Event::ToolCallArguments("{}".into()),
            Event::ToolCallEnd,
            Event::ToolCallStart {
                index: 1,
                name: "b".into()
            },
            Event::ToolCallArguments("{\"x\":1}".into()),
            Event::ToolCallEnd,
            Event::Called
        ]
    );
}

#[test]
fn unknown_channels_and_other_specials_are_dropped() {
    let events = run(&[
        S(Special::Other),
        S(Special::Channel),
        T("mystery"),
        S(Special::Message),
        T("secret"),
        S(Special::End),
        S(Special::Start),
        T("assistant"),
        S(Special::Channel),
        T("final"),
        S(Special::Message),
        T("ok"),
        S(Special::Other),
        S(Special::Return),
    ]);
    assert_eq!(events, vec![content("ok"), Event::Returned]);
}

#[test]
fn a_cut_off_tool_call_is_closed_by_finish() {
    let mut p = HarmonyParser::new();
    let mut events = Vec::new();
    for piece in [
        S(Special::Channel),
        T("commentary to=functions.f"),
        S(Special::Message),
        T("{\"a\""),
    ] {
        events.extend(p.push(piece));
    }
    events.extend(p.finish());
    assert_eq!(events.last(), Some(&Event::ToolCallEnd));
    assert!(p.finish().is_empty());
}

#[test]
fn special_markers_are_recognized_by_their_text() {
    assert_eq!(Special::from_token_text("<|call|>"), Special::Call);
    assert_eq!(Special::from_token_text("<|return|>"), Special::Return);
    assert_eq!(Special::from_token_text("<|endoftext|>"), Special::Other);
    assert_eq!(Special::from_token_text("hello"), Special::Other);
}
