//! Tests of the GGUF BPE tokenizer: GPT-2 byte map, merges in rank order, special tokens on request, byte round trip,
//! o200k-style pre-tokenizer splitting, long pieces, the UTF-8 streaming decoder and refusal of bad vocabularies.

use super::*;

/// A tiny vocabulary: all 256 byte tokens, a few merges, and two special tokens.
fn tiny() -> GgufBpe {
    let chars = byte_chars();
    let mut tokens: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
    let sp = chars[usize::from(b' ')].to_string(); // 'Ġ'
    let extra = [
        format!("{sp}t"),   // 256
        "he".to_string(),   // 257
        format!("{sp}th"),  // 258
        "the".to_string(),  // 259
        format!("{sp}the"), // 260
        "<|a|>".to_string(),
        "<|b|>".to_string(),
    ];
    tokens.extend(extra.iter().cloned());
    let mut types = vec![1i64; tokens.len()];
    types[261] = TYPE_CONTROL;
    types[262] = TYPE_USER_DEFINED;
    let merges = [
        format!("{sp} t"),
        format!("{sp}t h"),
        format!("{sp}th e"),
        "h e".to_string(),
        "t he".to_string(),
    ];
    let t: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let m: Vec<&str> = merges.iter().map(String::as_str).collect();
    GgufBpe::from_parts(&t, &types, &m, SpecialIds::default()).unwrap()
}

#[test]
fn the_byte_map_matches_gpt2() {
    let c = byte_chars();
    assert_eq!(c[usize::from(b'A')], 'A');
    assert_eq!(c[usize::from(b' ')], 'Ġ'); // U+0120
    assert_eq!(c[usize::from(b'\n')], 'Ċ'); // U+010A
    assert_eq!(c[0], 'Ā'); // U+0100
    assert_eq!(c[0xAD], 'Ń'); // the soft hyphen is not printable, so it gets a code point above 255
    let mut seen: Vec<char> = c.to_vec();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 256);
}

#[test]
fn merges_apply_in_rank_order() {
    let t = tiny();
    // " the" -> " t" + "h" + "e" -> " th" "e" -> " the"
    assert_eq!(t.encode(" the", false), vec![260]);
    // "the" -> "t" + "he" (rank 3 needs "t he") -> "the"
    assert_eq!(t.encode("the", false), vec![259]);
    assert_eq!(t.encode("he", false), vec![257]);
    // a lone merge that cannot continue
    assert_eq!(t.encode(" th", false), vec![258]);
    assert_eq!(t.decode(&t.encode("the cat the", false)), "the cat the");
}

#[test]
fn special_tokens_are_parsed_only_on_request() {
    let t = tiny();
    assert_eq!(t.encode("<|a|>the<|b|>", true), vec![261, 259, 262]);
    let plain = t.encode("<|a|>", false);
    assert!(plain.len() > 1 && !plain.contains(&261));
    assert_eq!(t.decode(&[261, 259, 262]), "<|a|>the<|b|>");
    assert!(t.is_special(261) && !t.is_special(259));
}

#[test]
fn every_byte_sequence_round_trips() {
    let t = tiny();
    let samples = [
        "",
        "plain ascii, with punctuation!?",
        "line1\nline2\r\n\r\n  indented\ttab",
        "héllo wörld — ünïcödé",
        "日本語のテキスト",
        "emoji 😀🎉 and 𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
        "1234567890 12 123 1234",
        "    ",
        "a\u{0}b",
    ];
    for s in samples {
        assert_eq!(t.decode(&t.encode(s, false)), s, "round trip of {s:?}");
    }
    // arbitrary bytes that are not UTF-8 survive at the byte level
    let ids: Vec<u32> = (0..=255u8).map(|b| t.byte_id[usize::from(b)]).collect();
    assert_eq!(t.decode_bytes(&ids), (0..=255u8).collect::<Vec<u8>>());
}

#[test]
fn the_pre_tokenizer_splits_like_o200k() {
    let re = Regex::new(GPT4O_PATTERN).unwrap();
    let pieces = |s: &str| -> Vec<String> {
        re.find_iter(s)
            .map(|m| m.unwrap().as_str().to_owned())
            .collect()
    };
    assert_eq!(pieces("Hello world"), ["Hello", " world"]);
    assert_eq!(pieces("don't STOP"), ["don't", " STOP"]);
    assert_eq!(pieces("x=12345"), ["x", "=", "123", "45"]);
    assert_eq!(pieces("a  b"), ["a", " ", " b"]);
    assert_eq!(pieces("a\n\nb"), ["a", "\n\n", "b"]);
    assert_eq!(pieces("CamelCaseWord"), ["Camel", "Case", "Word"]);
    assert_eq!(pieces("end.\n"), ["end", ".\n"]);
}

#[test]
fn long_pieces_do_not_blow_up() {
    let t = tiny();
    let long = "the".repeat(20_000);
    let ids = t.encode(&long, false);
    assert_eq!(t.decode(&ids), long);
    let spaces = " ".repeat(50_000);
    assert_eq!(t.decode(&t.encode(&spaces, false)), spaces);
}

#[test]
fn utf8_stream_never_splits_a_character() {
    let bytes = "a😀é".as_bytes();
    for split in 0..=bytes.len() {
        let mut s = Utf8Stream::default();
        let mut text = s.push(&bytes[..split]);
        text.push_str(&s.push(&bytes[split..]));
        text.push_str(&s.finish());
        assert_eq!(text, "a😀é", "split at {split}");
    }
    let mut s = Utf8Stream::default();
    assert_eq!(s.push(&[0xF0, 0x9F]), "");
    assert_eq!(s.finish(), "\u{FFFD}");
    assert_eq!(s.push(&[0xFF, b'x']), "\u{FFFD}x");
}

#[test]
fn bad_vocabularies_are_refused() {
    let chars = byte_chars();
    let all: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
    let t: Vec<&str> = all.iter().map(String::as_str).collect();
    let ok_types = vec![1i64; t.len()];
    assert!(GgufBpe::from_parts(&t, &ok_types, &[], SpecialIds::default()).is_ok());
    assert!(GgufBpe::from_parts(&t[1..], &ok_types[1..], &[], SpecialIds::default()).is_err());
    assert!(GgufBpe::from_parts(&t, &ok_types[1..], &[], SpecialIds::default()).is_err());
    assert!(GgufBpe::from_parts(&t, &ok_types, &["nospace"], SpecialIds::default()).is_err());
    assert!(GgufBpe::from_parts(&t, &ok_types, &["zz yy"], SpecialIds::default()).is_err());
    assert!(GgufBpe::from_parts(&t, &ok_types, &[], SpecialIds { bos: Some(9999), ..SpecialIds::default() }).is_err());
}
