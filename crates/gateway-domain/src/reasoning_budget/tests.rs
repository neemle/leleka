//! Unit tests of the reasoning budget: the budget rules, Python float repr, split UTF-8 characters, and the loop over a
//! scripted engine (wrap-up at the budget, no wrap-up when thinking ends first or the room is short, stop and cancel).

use super::*;
use serde_json::json;

fn budget(request: Value, default: Value) -> Result<Option<u64>, String> {
    reasoning_budget(Some(&request), &default)
}

/// The budget the request's `reasoning_budget_tokens` gives, against the default.
fn tokens(value: Value, default: i64) -> Result<Option<u64>, String> {
    budget(json!({"reasoning_budget_tokens": value}), json!(default))
}

#[test]
fn budget_rules() {
    assert_eq!(budget(json!({}), json!(0)), Ok(None));
    assert_eq!(budget(json!({}), json!(7)), Ok(Some(7)));
    assert_eq!(tokens(json!(5), 7), Ok(Some(5)));
    assert_eq!(tokens(json!(0), 7), Ok(None));
    assert_eq!(tokens(json!(-3), 7), Ok(None));
    assert_eq!(tokens(json!(4.0), 0), Ok(Some(4)));
    assert_eq!(tokens(json!(null), 9), Ok(Some(9)));
    assert_eq!(reasoning_budget(None, &json!(2)), Ok(Some(2)));
    let whole = "expected a whole number of tokens (0: no budget)";
    let rejected = |value: Value| tokens(value, 0).unwrap_err();
    assert_eq!(
        rejected(json!(1.5)),
        format!("reasoning_budget_tokens=1.5: {whole}")
    );
    assert_eq!(
        rejected(json!(true)),
        format!("reasoning_budget_tokens=True: {whole}")
    );
    assert_eq!(
        rejected(json!("it's")),
        format!("reasoning_budget_tokens=\"it's\": {whole}")
    );
}

#[test]
fn python_float_repr() {
    assert_eq!(float_repr(1e-5), "1e-05");
    assert_eq!(float_repr(2.5e-7), "2.5e-07");
    assert_eq!(float_repr(1e16), "1e+16");
    assert_eq!(float_repr(0.0001), "0.0001");
    assert_eq!(float_repr(123456789.125), "123456789.125");
    assert_eq!(float_repr(2.0), "2.0");
}

#[test]
fn utf8_stream_holds_split_characters() {
    let mut stream = Utf8Stream::default();
    assert_eq!(stream.push(&[0xE4]), "");
    assert!(stream.pending());
    assert_eq!(stream.push(&[0xBD]), "");
    assert_eq!(stream.push(&[0xA0, b'!']), "\u{4f60}!");
    assert!(!stream.pending());
    assert_eq!(stream.push(&[0xFF, b'a']), "\u{FFFD}a");
    assert_eq!(stream.push(&[0xE4, b'a']), "\u{FFFD}a");
}

struct Bytes;

impl TokenCodec for Bytes {
    fn token_bytes(&self, id: u32) -> Vec<u8> {
        vec![id as u8]
    }

    fn wrap_up_ids(&self) -> Vec<u32> {
        REASONING_WRAP_UP.bytes().map(u32::from).collect()
    }
}

struct Scripted {
    streams: Vec<Vec<u32>>,
    calls: Vec<(Vec<u32>, usize)>,
}

impl TokenEngine for Scripted {
    fn generate<'a>(
        &'a mut self,
        prompt: &[u32],
        max_new: usize,
    ) -> impl Iterator<Item = Result<u32, String>> + 'a {
        self.calls.push((prompt.to_vec(), max_new));
        let call = self.calls.len() - 1;
        let stream = self.streams.get(call).cloned().unwrap_or_default();
        Box::new(stream.into_iter().take(max_new).map(Ok))
    }
}

fn ids(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

#[test]
fn wraps_at_the_budget_and_continues_from_the_longer_prompt() {
    let mut engine = Scripted {
        streams: vec![ids("aaaaaaaaaaaaaaaaaaaa"), ids("answer")],
        calls: Vec::new(),
    };
    let stops = HashSet::from([0u32]);
    let request = RunRequest {
        prompt: &[1, 2, 3],
        thinking: true,
        budget: Some(4),
        max_new: 500,
        stop_ids: &stops,
    };
    let run = run(&mut engine, &Bytes, &request, &|| false).unwrap();
    assert_eq!(run.wrapped_after, Some(4));
    assert_eq!(run.finish, Finish::Length);
    assert_eq!(run.text, format!("aaaa{REASONING_WRAP_UP}answer"));
    let extra = Bytes.wrap_up_ids();
    assert_eq!(engine.calls.len(), 2);
    assert_eq!(engine.calls[0], (vec![1, 2, 3], 500));
    let mut second = vec![1, 2, 3];
    second.extend(ids("aaaa"));
    second.extend(&extra);
    assert_eq!(engine.calls[1], (second, 500 - 4 - extra.len()));
    assert_eq!(run.completion_tokens, 4 + extra.len() + 6);
}

#[test]
fn no_wrap_when_thinking_ends_first_or_the_room_is_short() {
    let stops = HashSet::from([0u32]);
    let mut engine = scripted(vec![ids("ab</think>cd")]);
    let request = RunRequest {
        prompt: &[],
        thinking: true,
        budget: Some(3),
        max_new: 100,
        stop_ids: &stops,
    };
    let finished = run(&mut engine, &Bytes, &request, &|| false).unwrap();
    assert_eq!(finished.wrapped_after, None);
    assert_eq!(engine.calls.len(), 1);

    let mut engine = scripted(vec![ids("aaaaaaaa")]);
    let tight = RunRequest {
        max_new: 3 + Bytes.wrap_up_ids().len(),
        budget: Some(3),
        ..request
    };
    let finished = run(&mut engine, &Bytes, &tight, &|| false).unwrap();
    assert_eq!(finished.wrapped_after, None);
    assert_eq!(finished.completion_tokens, 3);
    assert_eq!(engine.calls.len(), 1);
}

/// An engine that answers each call with the next of the given token streams.
fn scripted(streams: Vec<Vec<u32>>) -> Scripted {
    Scripted {
        streams,
        calls: Vec::new(),
    }
}

#[test]
fn waits_for_a_clean_point() {
    // the budget (2) is reached while "<" is held back as a possible "</think>" and again inside a 3-byte character
    let mut stream = ids("a<");
    stream.extend([0xE4u32, 0xBD, 0xA0, u32::from(b'x')]);
    let mut engine = Scripted {
        streams: vec![stream, ids("ok")],
        calls: Vec::new(),
    };
    let stops = HashSet::new();
    let request = RunRequest {
        prompt: &[],
        thinking: true,
        budget: Some(2),
        max_new: 200,
        stop_ids: &stops,
    };
    let finished = run(&mut engine, &Bytes, &request, &|| false).unwrap();
    // "a", "<" (held back), 0xE4 and 0xBD (a character split across tokens), 0xA0 (whole, and the "<" before it
    // can no longer start the tag): the first clean point is the fifth token
    assert_eq!(finished.wrapped_after, Some(5));
}

#[test]
fn stop_token_and_cancel() {
    let stops = HashSet::from([7u32]);
    let mut engine = Scripted {
        streams: vec![vec![b'a'.into(), 7, b'b'.into()]],
        calls: Vec::new(),
    };
    let request = RunRequest {
        prompt: &[],
        thinking: false,
        budget: Some(1),
        max_new: 10,
        stop_ids: &stops,
    };
    let stopped = run(&mut engine, &Bytes, &request, &|| false).unwrap();
    assert_eq!(
        (stopped.finish, stopped.completion_tokens),
        (Finish::Stop, 2)
    );
    assert_eq!(stopped.generated, vec![u32::from(b'a'), 7]);
    assert_eq!(stopped.wrapped_after, None);
    let mut engine = Scripted {
        streams: vec![ids("zz")],
        calls: Vec::new(),
    };
    let cancelled = run(&mut engine, &Bytes, &request, &|| true).unwrap();
    assert_eq!(cancelled.finish, Finish::Cancel);
}
