//! Request, history and tokenizer builders shared by the Responses handler tests.

use super::super::*;
use crate::tokenizer::Tokenizer;
use crate::tokenizer_assets::QWEN35_PATTERN;
use leleka_gateway_domain::output::{AtEndPlan, output_items};
use std::fs;
use std::sync::Arc;

pub(in super::super) fn make_request(extra: Value) -> CreateRequest {
    let mut value = json!({"model": "strata-local", "input": "test", "stream": true});
    value
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(value).unwrap()
}

pub(in super::super) fn usage() -> Usage {
    Usage {
        input_tokens: 7,
        output_tokens: 3,
        reasoning_tokens: 1,
        cached_tokens: 2,
    }
}

/// The identity every test response has: created at 1, completed at 2.
pub(in super::super) fn test_identity(id: &str) -> ResponseIdentity<'_> {
    ResponseIdentity::new(id, 1, 2)
}

/// The byte alphabet plus the four specials (ids 256..260) the tests use.
fn test_vocabulary() -> Map<String, Value> {
    let mut vocabulary = Map::new();
    for (id, ch) in crate::tokenizer::byte_alphabet().0.iter().enumerate() {
        vocabulary.insert(ch.to_string(), json!(id));
    }
    for (offset, token) in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        .iter()
        .enumerate()
    {
        vocabulary.insert((*token).into(), json!(256 + offset));
    }
    vocabulary
}

fn write_json(root: &std::path::Path, name: &str, value: &impl serde::Serialize) {
    fs::write(root.join(name), serde_json::to_vec(value).unwrap()).unwrap();
}

fn write_tokenizer_assets(root: &std::path::Path) {
    write_json(root, "vocab.json", &test_vocabulary());
    fs::write(root.join("merges.txt"), "").unwrap();
    let mut token_types = vec![1u8; 260];
    token_types[256..].fill(3);
    write_json(root, "token_type.json", &token_types);
    let metadata = json!({
        "model": "gpt2", "pre": "qwen35", "vocab_size": 260,
        "n_merges": 0, "pre_pattern": QWEN35_PATTERN,
        "special_ids": {"tokenizer.ggml.eos_token_id": 257}
    });
    write_json(root, "tokenizer.json", &metadata);
}

pub(in super::super) fn test_tokenizer() -> (Arc<crate::codec::QwenCodec>, std::path::PathBuf) {
    let root = std::env::temp_dir().join(format!(
        "strata-response-preview-{}-{}",
        std::process::id(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    write_tokenizer_assets(&root);
    let codec = crate::codec::qwen_codec(Tokenizer::from_assets(&root).unwrap());
    (Arc::new(codec), root)
}

pub(in super::super) fn parse_sse(bytes: &[u8]) -> Value {
    let text = std::str::from_utf8(bytes).unwrap();
    let data = text
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap();
    serde_json::from_str(data).unwrap()
}

/// The marks of the special literals of the real Qwen3.5 vocabulary (the ones the template or the model writes).
pub(in super::super) fn test_marks() -> LiteralMarks {
    LiteralMarks::new([
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ])
    .unwrap()
}

/// The items a model answer without reasoning becomes through the Qwen decoder: text, with tool calls as markup;
/// `finish` is how the generation ended.
pub(in super::super) fn answer_items(
    request: &CreateRequest,
    output: &str,
    id: &str,
    finish: Finish,
) -> Result<Vec<OutputItem>, String> {
    let (codec, root) = test_tokenizer();
    let plan = AtEndPlan {
        reasoning: false,
        preview: false,
        tools: (!request.tools.is_empty()).then(|| flat_tools(request)),
        recovery: false,
        keep_raw: false,
    };
    let mut decoder = codec.at_end_decoder(plan);
    let pushed = codec
        .encode(output, false)
        .unwrap()
        .into_iter()
        .try_for_each(|token| decoder.push(token).map(drop));
    let read = pushed.and_then(|()| decoder.finish(finish));
    fs::remove_dir_all(root).unwrap();
    read.map(|events| output_items(events, id).0)
        .map_err(|error| error.to_string())
}
