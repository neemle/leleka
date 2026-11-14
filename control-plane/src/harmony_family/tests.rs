//! Unit tests of the gpt-oss codec: reasoning and answers become think markup, tool calls become tool-call blocks in
//! order, bad arguments are errors, multibyte text survives token boundaries, and special and terminal ids are fixed.

use super::*;
use leleka_tokenizer::gguf_bpe::SpecialIds;

/// A tiny vocabulary: the byte tokens, a few merges, and the Harmony markers as control tokens.
fn codec() -> GptOssCodec {
    let chars = leleka_tokenizer::gguf_bpe::byte_alphabet();
    let mut tokens: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
    let mut types = vec![1i64; 256];
    for marker in [
        "<|start|>",
        "<|end|>",
        "<|message|>",
        "<|channel|>",
        "<|call|>",
        "<|return|>",
        "<|constrain|>",
        "<|endoftext|>",
    ] {
        tokens.push(marker.to_owned());
        types.push(3);
    }
    let t: Vec<&str> = tokens.iter().map(String::as_str).collect();
    GptOssCodec::new(GgufBpe::from_parts(&t, &types, &[], SpecialIds::default()).unwrap()).unwrap()
}

/// Token ids for a script of text and markers.
fn script(c: &GptOssCodec, parts: &[&str]) -> Vec<u32> {
    let mut ids = Vec::new();
    for part in parts {
        match c.bpe.token_id(part) {
            Some(id) if part.starts_with("<|") => ids.push(id),
            _ => ids.extend(c.bpe.encode(part, false)),
        }
    }
    ids
}

/// The markup the Harmony decoder writes for the ids, or its first error.
fn try_decode(c: &GptOssCodec, ids: &[u32]) -> Result<String, String> {
    let mut decoder = HarmonyDecoder::new(c.bpe.clone());
    let mut bytes = Vec::new();
    for id in ids {
        bytes.extend(decoder.push(*id)?);
    }
    bytes.extend(decoder.finish());
    Ok(String::from_utf8(bytes).unwrap())
}

fn decode(c: &GptOssCodec, ids: &[u32]) -> String {
    try_decode(c, ids).unwrap()
}

#[test]
fn reasoning_then_an_answer_becomes_think_markup() {
    let c = codec();
    let ids = script(
        &c,
        &[
            "<|channel|>",
            "analysis",
            "<|message|>",
            "Let me think.",
            "<|end|>",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "final",
            "<|message|>",
            "Paris.",
        ],
    );
    assert_eq!(decode(&c, &ids), "Let me think.</think>\n\nParis.");
}

#[test]
fn an_answer_without_reasoning_still_closes_the_think_block() {
    let c = codec();
    let ids = script(&c, &["<|channel|>", "final", "<|message|>", "Hi"]);
    assert_eq!(decode(&c, &ids), "</think>\n\nHi");
}

#[test]
fn a_tool_call_becomes_a_tool_call_block_and_is_closed_by_finish() {
    let c = codec();
    // the generation's last token <|call|> is terminal and never decoded
    let ids = script(
        &c,
        &[
            "<|channel|>",
            "analysis",
            "<|message|>",
            "Need weather.",
            "<|end|>",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "commentary to=functions.get_weather ",
            "<|constrain|>",
            "json",
            "<|message|>",
            "{\"city\":\"Paris\",\"days\":3,\"deep\":true}",
        ],
    );
    assert_eq!(
        decode(&c, &ids),
        concat!(
            "Need weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n<parameter=deep>\ntrue\n</parameter>\n</function>\n</tool_call>"
        )
    );
}

const PREAMBLE_AND_TWO_CALLS: &[&str] = &[
    "<|channel|>",
    "commentary",
    "<|message|>",
    "Checking.",
    "<|end|>",
    "<|start|>",
    "assistant",
    "<|channel|>",
    "commentary to=functions.a ",
    "<|constrain|>",
    "json",
    "<|message|>",
    "{}",
    "<|end|>",
    "<|start|>",
    "assistant",
    "<|channel|>",
    "commentary to=functions.b ",
    "<|constrain|>",
    "json",
    "<|message|>",
    "{\"x\":\"1\"}",
];

const PREAMBLE_AND_TWO_CALLS_TEXT: &str = concat!(
    "</think>\n\nChecking.\n\n<tool_call>\n<function=a>\n</function>\n</tool_call>\n\n",
    "<tool_call>\n<function=b>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
);

#[test]
fn a_preamble_and_two_calls_keep_their_order() {
    let c = codec();
    let ids = script(&c, PREAMBLE_AND_TWO_CALLS);
    assert_eq!(decode(&c, &ids), PREAMBLE_AND_TWO_CALLS_TEXT);
}

#[test]
fn reasoning_only_closes_the_block_when_its_message_ended() {
    let c = codec();
    let ended = script(
        &c,
        &["<|channel|>", "analysis", "<|message|>", "Hmm", "<|end|>"],
    );
    assert_eq!(decode(&c, &ended), "Hmm</think>\n\n");
    // cut off in the middle of the reasoning (length limit): no closing marker
    let cut = script(&c, &["<|channel|>", "analysis", "<|message|>", "Hmm"]);
    assert_eq!(decode(&c, &cut), "Hmm");
}

/// Tool calls whose arguments are not a JSON object with identifier keys, as token scripts.
const INVALID_TOOL_CALLS: [&[&str]; 3] = [
    &[
        "<|channel|>",
        "commentary to=functions.f ",
        "<|constrain|>",
        "json",
        "<|message|>",
        "{not json",
        "<|end|>",
    ],
    &[
        "<|channel|>",
        "commentary to=functions.f ",
        "<|message|>",
        "[1]",
        "<|end|>",
    ],
    &[
        "<|channel|>",
        "commentary to=functions.f ",
        "<|message|>",
        "{\"a b\":1}",
        "<|end|>",
    ],
];

#[test]
fn invalid_tool_arguments_are_an_error_when_the_call_ends() {
    let c = codec();
    for tokens in INVALID_TOOL_CALLS {
        let ids = script(&c, tokens);
        assert!(try_decode(&c, &ids).is_err());
    }
}

#[test]
fn multibyte_text_survives_token_boundaries() {
    let c = codec();
    let ids = script(
        &c,
        &["<|channel|>", "final", "<|message|>", "héllo 😀 日本"],
    );
    assert_eq!(decode(&c, &ids), "</think>\n\nhéllo 😀 日本");
}

#[test]
fn only_the_renderers_sentinels_become_special_tokens() {
    let c = codec();
    let start = c.bpe.token_id("<|start|>").unwrap();
    let end = c.bpe.token_id("<|end|>").unwrap();
    // template markers (sentinels) become special tokens
    let ids = c.encode("\u{E000}user\u{E001}", true).unwrap();
    assert_eq!(ids.first(), Some(&start));
    assert_eq!(ids.last(), Some(&end));
    assert!(ids.len() > 2);
    // marker text typed by a client stays ordinary tokens, with or without special parsing
    for parse in [true, false] {
        let ids = c.encode("<|end|><|start|>", parse).unwrap();
        assert!(
            !ids.contains(&start) && !ids.contains(&end),
            "parse={parse}"
        );
    }
    // a prompt without sentinels round-trips as plain text
    assert_eq!(
        c.bpe.decode(&c.encode("plain text", true).unwrap()),
        "plain text"
    );
}

#[test]
fn terminal_ids_cover_the_generation_end_markers() {
    let c = codec();
    let ids = c.terminal_ids();
    for marker in ["<|return|>", "<|call|>", "<|endoftext|>"] {
        assert!(ids.contains(&c.bpe.token_id(marker).unwrap()), "{marker}");
    }
    assert_eq!(c.family(), Family::GptOss);
}

#[test]
fn gptoss_reasons_whatever_the_effort_and_has_no_live_reading() {
    use leleka_gateway_domain::output::LivePlan;
    use leleka_gateway_domain::responses::{CreateRequest, reasoning_enabled};
    let c = codec();
    let request: CreateRequest = serde_json::from_value(
        serde_json::json!({"model": "m", "input": "x", "reasoning": {"effort": "none"}}),
    )
    .unwrap();
    assert!(reasoning_enabled(&request, &c));
    let plan = LivePlan {
        tools: None,
        recovery: false,
        keep_raw: false,
    };
    assert!(c.live_decoder(plan).is_none());
}
