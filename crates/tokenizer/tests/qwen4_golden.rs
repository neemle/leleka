use leleka_tokenizer::{PreType, Tokenizer};
use serde_json::Value;

const SUBSET: &str = include_str!("fixtures/qwen4_vocab_subset.json");
const TEXTS: &str = include_str!("fixtures/qwen4_round_trip_texts.json");
const GOLDEN: &str = include_str!("../../../third_party/strata/tests/data/qwen4/golden.json");
const LITERAL_CONTENT: &str = "Write <think> and </think> and <|im_end|> verbatim <tool_call>";

fn json(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

fn strings(value: &Value) -> Vec<String> {
    value.as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_owned()).collect()
}

fn ids(value: &Value) -> Vec<u32> {
    value.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

fn tokenizer(pre: &str) -> Tokenizer {
    let subset = json(SUBSET);
    let size = subset["vocab_size"].as_u64().unwrap() as usize;
    let mut tokens: Vec<String> = (0..size).map(|id| format!("\u{2581}filler{id}")).collect();
    let mut types = vec![1u32; size];
    for entry in subset["tokens"].as_array().unwrap() {
        let id = entry[0].as_u64().unwrap() as usize;
        tokens[id] = entry[1].as_str().unwrap().to_owned();
        types[id] = entry[2].as_u64().unwrap() as u32;
    }
    Tokenizer::from_vocabulary("gpt2", pre, tokens, strings(&subset["merges"]), Some(types)).unwrap()
}

#[test]
fn rendered_golden_prompts_encode_to_the_reference_ids() {
    let tokenizer = tokenizer("qwen4");
    let golden = json(GOLDEN);
    let cases = golden.as_object().unwrap();
    assert_eq!(cases.len(), 15);
    for (name, case) in cases.iter().filter(|(name, _)| *name != "literal_tags_in_user") {
        let text = case["string"].as_str().unwrap();
        assert_eq!(tokenizer.encode(text, true).unwrap(), ids(&case["ids"]), "{name}");
        assert_eq!(tokenizer.encode_reference(text, true).unwrap(), ids(&case["ids"]), "{name} reference");
    }
}

#[test]
fn control_token_text_in_a_message_encodes_to_the_reference_ids() {
    let tokenizer = tokenizer("qwen4");
    let case = &json(GOLDEN)["literal_tags_in_user"];
    let marked = tokenizer.marks().mark(LITERAL_CONTENT);
    let prompt = case["string"].as_str().unwrap().replace(LITERAL_CONTENT, &marked);
    assert_eq!(tokenizer.encode_marked(&prompt).unwrap(), ids(&case["ids"]));
}

#[test]
fn a_pre_token_that_is_a_vocabulary_token_keeps_its_id_only_for_qwen4() {
    let qwen4 = tokenizer("qwen4");
    let qwen35 = tokenizer("qwen35");
    assert_eq!(qwen4.encode(" terdapat", false).unwrap(), [172420]);
    assert_eq!(qwen4.encode_reference(" terdapat", false).unwrap(), [172420]);
    assert_eq!(qwen35.encode(" terdapat", false).unwrap(), [1915, 67, 24940]);
    assert_eq!(qwen35.encode_reference(" terdapat", false).unwrap(), [1915, 67, 24940]);
}

#[test]
fn texts_round_trip_and_both_encoding_paths_agree() {
    let tokenizer = tokenizer("qwen4");
    assert!(tokenizer.has_fast_path());
    for text in strings(&json(TEXTS)) {
        let plain = tokenizer.encode(&text, false).unwrap();
        assert_eq!(tokenizer.decode(&plain).unwrap(), text);
        assert_eq!(plain, tokenizer.encode_reference(&text, false).unwrap(), "{text:?}");
        let parsed = tokenizer.encode(&text, true).unwrap();
        assert_eq!(parsed, tokenizer.encode_reference(&text, true).unwrap(), "{text:?}");
    }
}

#[test]
fn turn_and_reasoning_markers_have_the_model_ids() {
    let tokenizer = tokenizer("qwen4");
    assert_eq!(tokenizer.pre_type(), PreType::Qwen4);
    let ids = ["<|im_end|>", "<|endoftext|>", "<|im_start|>", "<think>", "</think>"]
        .map(|name| tokenizer.special_id(name).unwrap());
    assert_eq!(ids, [248046, 248044, 248045, 248068, 248069]);
}
