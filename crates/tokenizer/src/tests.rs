//! Unit tests of this crate (moved out of `lib.rs` by STRA-338; the test ids are unchanged).

use super::*;
use serde_json::json;

#[test]
fn verified_vocabulary_constructor_rejects_invalid_metadata() {
    let build = |tokens, merges, types| Tokenizer::from_vocabulary("gpt2", "qwen35", tokens, merges, types);
    assert!(build(vec![], vec![], None).is_err());
    assert!(build(vec![String::new()], vec![], None).is_err());
    assert!(build(vec!["a".into(), "a".into()], vec![], None).is_err());
    assert!(build(vec!["a\0".into()], vec![], None).is_err());
    assert!(build(vec!["a".into()], vec![], Some(vec![])).is_err());
    assert!(build(vec!["a".into()], vec!["a missing".into()], None).is_err());
    assert!(Tokenizer::from_vocabulary("unknown", "qwen35", vec!["a".into()], vec![], None).is_err());
}

#[test]
fn byte_alphabet_is_bijective() {
    let (forward, reverse) = byte_alphabet();
    assert_eq!(reverse.len(), 256);
    for (byte, ch) in forward.iter().enumerate() {
        assert_eq!(reverse[ch], byte as u8);
    }
    assert_eq!(forward[b' ' as usize], 'Ġ');
}

#[test]
fn heap_and_scan_choose_the_same_rank_order() {
    let mut ranks = HashMap::new();
    ranks.insert(pair_key("a", "b"), 1);
    ranks.insert(pair_key("b", "a"), 2);
    ranks.insert(pair_key("ab", "a"), 3);
    let (byte_chars, _) = byte_alphabet();
    let tokenizer = Tokenizer {
        vocab: HashMap::new(),
        ranks,
        pattern: Regex::new(QWEN35_PATTERN).unwrap(),
        always: None,
        special: None,
        marks: LiteralMarks::none(),
        byte_chars,
        decode_table: DecodeTable::empty(),
        fast: None,
        segments: cache::SegmentCache::new(0),
    };
    for word in ["aba", "ababa", "aaabbb", "abababab", "ab".repeat(100).as_str()] {
        assert_eq!(tokenizer.bpe_scan(word), tokenizer.bpe_heap(word));
    }
}

const ORACLE_MERGES: &str = "H e\nHe l\nl l\nll o\nx x\nxx xx";

fn oracle_tokens() -> Vec<String> {
    let (alphabet, _) = byte_alphabet();
    let mut tokens: Vec<String> = alphabet.iter().map(char::to_string).collect();
    tokens.extend(["He", "Hel", "ll", "llo", "xx", "xxxx", "<|im_end|>", "<tool_response>"].map(str::to_owned));
    tokens
}

/// The assets directory a `from_assets` load reads: vocabulary, merges, token types and configuration.
fn write_oracle_assets(root: &Path, tokens: &[String], types: &[u32]) {
    let vocab: HashMap<_, _> = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token, id as u32))
        .collect();
    fs::write(root.join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
    fs::write(root.join("merges.txt"), ORACLE_MERGES).unwrap();
    fs::write(root.join("token_type.json"), serde_json::to_vec(types).unwrap()).unwrap();
    fs::write(
        root.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "model": "gpt2", "pre": "qwen35", "vocab_size": tokens.len(),
            "n_merges": 6, "pre_pattern": QWEN35_PATTERN,
            "special_ids": {"tokenizer.ggml.eos_token_id": 262},
        }))
        .unwrap(),
    )
    .unwrap();
}

fn assert_oracle_ids(tokenizer: &Tokenizer) {
    assert_eq!(
        tokenizer.encode("Hello, world!", false).unwrap(),
        vec![257, 108, 111, 44, 32, 119, 111, 114, 108, 100, 33]
    );
    assert_eq!(
        tokenizer.encode("e\u{301}\u{301} combining", false).unwrap(),
        vec![101, 204, 129, 204, 129, 32, 99, 111, 109, 98, 105, 110, 105, 110, 103]
    );
    assert_eq!(
        tokenizer.encode("<|im_end|>", false).unwrap(),
        vec![60, 124, 105, 109, 95, 101, 110, 100, 124, 62]
    );
    assert_eq!(tokenizer.encode("<|im_end|>", true).unwrap(), vec![262]);
    assert_eq!(tokenizer.encode("<tool_response>", false).unwrap(), vec![263]);
    assert_eq!(
        tokenizer.encode(&"x".repeat(65), false).unwrap(),
        [vec![261; 16], vec![120]].concat()
    );
}

fn assert_decodes(tokenizer: &Tokenizer) {
    assert_eq!(tokenizer.decode(&[226]).unwrap(), "�");
    assert_eq!(tokenizer.decode_bytes(&[226]).unwrap(), vec![226]);
    for sample in ["你好，世界", "😀🚀🇺🇸", "\0\x01\x7f", "x".repeat(5000).as_str()] {
        let ids = tokenizer.encode(sample, false).unwrap();
        assert_eq!(tokenizer.decode(&ids).unwrap(), sample);
    }
}

#[test]
fn qwen35_matches_oracle_ids_for_merges_unicode_and_specials() {
    let root = std::env::temp_dir().join(format!("strata-bpe-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    let tokens = oracle_tokens();
    let mut types = vec![1; tokens.len()];
    types[262] = 3;
    types[263] = 4;
    write_oracle_assets(&root, &tokens, &types);
    let tokenizer = Tokenizer::from_assets(&root).unwrap();
    let merges = ORACLE_MERGES.split('\n').map(str::to_owned).collect();
    let retained = Tokenizer::from_vocabulary("gpt2", "qwen35", tokens, merges, Some(types)).unwrap();
    for text in ["Hello, world!", "😀", "<|im_end|>", "<tool_response>", "e\u{301}"] {
        for special in [false, true] {
            assert_eq!(
                tokenizer.encode(text, special).unwrap(),
                retained.encode(text, special).unwrap()
            );
        }
    }
    assert_oracle_ids(&tokenizer);
    assert_decodes(&tokenizer);
    fs::remove_dir_all(root).unwrap();
}
