//! Reasoning blocks: marker splitting, effort and the pinned template.

use super::super::*;
use super::fixtures::{make_request, test_tokenizer};
use std::fs;

#[test]
fn reasoning_marker_and_unicode_split_at_every_byte() {
    let input = "Коротка думка</think>\n\n4".as_bytes();
    for split in 0..=input.len() {
        let mut stream = ReasoningStream::default();
        let text = stream.push(&input[..split]) + &stream.push(&input[split..]);
        assert_eq!(text, "Коротка думка");
        assert!(stream.ended);
        assert!(stream.finish().is_empty());
    }
    let (tokenizer, root) = test_tokenizer();
    for special in [false, true] {
        let ids = tokenizer.encode("Reason.</think>\n\n4", special).unwrap();
        let decoded = decode_generation(tokenizer.as_ref(), &ids, true, Finish::Stop).unwrap();
        assert_eq!(decoded.reasoning, Some(("Reason.".into(), true)));
        assert_eq!(decoded.answer, "4");
        assert_eq!(decoded.reasoning_tokens, if special { 8 } else { 15 });
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_stop_without_think_close_that_ends_on_a_declared_call_is_reasoning_then_the_call() {
    let (tokenizer, root) = test_tokenizer();
    let tools = [json!({"name":"lookup","parameters":{"properties":{"city":{"type":"string"}}}})];
    let call = "<tool_call>
<function=lookup>
<parameter=city>
Oslo
</parameter>
</function>
</tool_call>";
    let ids = tokenizer
        .encode(
            &format!(
                "Plan: look it up.

{call}"
            ),
            false,
        )
        .unwrap();
    // the same tokens without a call stay the old failure; a token-limit stop never takes the calls
    let err = decode_generation_with(
        tokenizer.as_ref(),
        &tokenizer.encode("No call here", false).unwrap(),
        true,
        Finish::Stop,
        &tools,
    );
    assert_eq!(
        err.err().as_deref(),
        Some("reasoning ended without </think>")
    );
    let decoded =
        decode_generation_with(tokenizer.as_ref(), &ids, true, Finish::Stop, &tools).unwrap();
    assert_eq!(
        decoded.reasoning,
        Some((
            "Plan: look it up.

"
            .into(),
            true
        ))
    );
    assert_eq!(decoded.answer, call);
    assert!(decoded.reasoning_tokens > 0 && decoded.reasoning_tokens < ids.len() as u64);
    let undeclared = decode_generation_with(tokenizer.as_ref(), &ids, true, Finish::Stop, &[]);
    assert!(undeclared.is_err());
    let limited =
        decode_generation_with(tokenizer.as_ref(), &ids, true, Finish::Length, &tools).unwrap();
    assert_eq!(limited.reasoning.as_ref().map(|r| r.1), Some(false));
    let request = make_request(
        json!({"tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]}),
    );
    let (items, _) = decoded_items(&request, decoded, "resp_x_1", true).unwrap();
    assert!(matches!(
        items[0],
        OutputItem::Reasoning { complete: true, .. }
    ));
    assert!(matches!(&items[1], OutputItem::FunctionCall { name, .. } if name == "lookup"));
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
