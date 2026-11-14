//! Tests of the Harmony stream parser: analysis, final and return turns, tool calls with the recipient in the channel
//! or the start header, several calls in one generation, dropped unknown channels, and a cut-off call closed at finish.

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

/// The pieces of a follow-up message:
/// `<|start|>assistant<|channel|>HEADER[<|constrain|>json]<|message|>BODY` and its close.
fn turn<'a>(header: &'a str, constrained: bool, body: &'a str, close: Special) -> Vec<Piece<'a>> {
    let mut pieces = vec![S(Special::Start), T("assistant"), S(Special::Channel), T(header)];
    if constrained {
        pieces.extend([S(Special::Constrain), T("json")]);
    }
    pieces.extend([S(Special::Message), T(body), S(close)]);
    pieces
}

fn call_events(index: u32, name: &str, arguments: &str) -> [Event; 3] {
    [
        Event::ToolCallStart {
            index,
            name: name.into(),
        },
        Event::ToolCallArguments(arguments.into()),
        Event::ToolCallEnd,
    ]
}

#[test]
fn analysis_a_preamble_and_two_tool_calls_in_one_generation() {
    let first = [
        S(Special::Channel),
        T("analysis"),
        S(Special::Message),
        T("plan"),
        S(Special::End),
    ];
    let pieces = [
        first.to_vec(),
        turn("commentary", false, "I will check.", Special::End),
        turn("commentary to=functions.a ", true, "{}", Special::End),
        turn("commentary to=functions.b ", true, "{\"x\":1}", Special::Call),
    ]
    .concat();
    let events = run(&pieces);
    let mut want = vec![reasoning("plan"), content("I will check.")];
    want.extend(call_events(0, "a", "{}"));
    want.extend(call_events(1, "b", "{\"x\":1}"));
    want.push(Event::Called);
    assert_eq!(events, want);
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
