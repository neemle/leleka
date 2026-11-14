//! The two test codecs: a byte-level vocabulary with the family's special tokens and a few multi-byte tokens.
//!
//! Token ids are the byte values 0..=255. Qwen3.5 continues with its four specials (256..=259), gpt-oss with the eight
//! Harmony markers (256..=263); the extra tokens follow, in the order of [`EXTRA`].

use std::{fs, path::PathBuf, sync::Arc};

use leleka_tokenizer::gguf_bpe::SpecialIds;
use serde_json::{Map, json};
use leleka_control_plane::{
    codec::{QwenCodec, qwen_codec},
    harmony_family::GptOssCodec,
    tokenizer::{Tokenizer, byte_alphabet},
};

/// Extra tokens: a name for the scripts and the bytes the token stands for.
pub const EXTRA: [(&str, &[u8]); 5] = [
    ("euro", "\u{20ac}".as_bytes()),
    ("grin", "\u{1f600}".as_bytes()),
    ("eacute_end", "\u{e9}</think>".as_bytes()),
    ("mid_open", b"x</thi"),
    ("mid_close", b"nk>y"),
];

const QWEN_SPECIALS: [&str; 4] = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];
const OSS_MARKERS: [&str; 8] = [
    "<|start|>",
    "<|end|>",
    "<|message|>",
    "<|channel|>",
    "<|call|>",
    "<|return|>",
    "<|constrain|>",
    "<|endoftext|>",
];

/// The codecs of both families and what a script needs to name their tokens.
pub struct Codecs {
    pub qwen: Arc<QwenCodec>,
    pub gptoss: Arc<GptOssCodec>,
    pub gptoss_vocabulary: leleka_tokenizer::gguf_bpe::GgufBpe,
    root: PathBuf,
}

impl Drop for Codecs {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The byte-alphabet spelling of `bytes`, which is how a vocabulary file names a token.
fn spell(bytes: &[u8]) -> String {
    let alphabet = byte_alphabet().0;
    bytes.iter().map(|byte| alphabet[*byte as usize]).collect()
}

/// The Qwen vocabulary: the byte tokens, the four specials, the extra tokens; `vocab.json` as a map.
fn qwen_vocabulary() -> Map<String, serde_json::Value> {
    let mut vocabulary = Map::new();
    for (id, ch) in byte_alphabet().0.iter().enumerate() {
        vocabulary.insert(ch.to_string(), json!(id));
    }
    for (offset, token) in QWEN_SPECIALS.iter().enumerate() {
        vocabulary.insert((*token).into(), json!(256 + offset));
    }
    for (offset, (_, bytes)) in EXTRA.iter().enumerate() {
        vocabulary.insert(spell(bytes), json!(256 + QWEN_SPECIALS.len() + offset));
    }
    vocabulary
}

fn write_json(root: &std::path::Path, name: &str, value: &impl serde::Serialize) {
    fs::write(root.join(name), serde_json::to_vec(value).unwrap()).unwrap();
}

fn write_qwen_assets(root: &std::path::Path) {
    let vocabulary = qwen_vocabulary();
    let size = vocabulary.len();
    let mut types = vec![1u8; size];
    types[256..256 + QWEN_SPECIALS.len()].fill(3);
    let metadata = json!({
        "model": "gpt2", "pre": "qwen35", "vocab_size": size, "n_merges": 0,
        "pre_pattern": leleka_tokenizer::QWEN35_PATTERN,
        "special_ids": {"tokenizer.ggml.eos_token_id": 257}
    });
    write_json(root, "vocab.json", &vocabulary);
    fs::write(root.join("merges.txt"), "").unwrap();
    write_json(root, "token_type.json", &types);
    write_json(root, "tokenizer.json", &metadata);
}

/// The gpt-oss vocabulary: the byte tokens, the Harmony markers as control tokens, the extra tokens.
fn gptoss_vocabulary() -> leleka_tokenizer::gguf_bpe::GgufBpe {
    let mut tokens: Vec<String> = byte_alphabet().0.iter().map(|c| c.to_string()).collect();
    let mut types = vec![1i64; 256];
    for marker in OSS_MARKERS {
        tokens.push(marker.to_owned());
        types.push(3);
    }
    for (_, bytes) in EXTRA {
        tokens.push(spell(bytes));
        types.push(1);
    }
    let parts: Vec<&str> = tokens.iter().map(String::as_str).collect();
    leleka_tokenizer::gguf_bpe::GgufBpe::from_parts(&parts, &types, &[], SpecialIds::default()).unwrap()
}

impl Codecs {
    pub fn new() -> Self {
        let root =
            std::env::temp_dir().join(format!("strata-output-golden-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        write_qwen_assets(&root);
        let qwen = Arc::new(qwen_codec(Tokenizer::from_assets(&root).unwrap()));
        let gptoss = Arc::new(GptOssCodec::new(gptoss_vocabulary()).unwrap());
        Self {
            qwen,
            gptoss,
            gptoss_vocabulary: gptoss_vocabulary(),
            root,
        }
    }

    /// The id of extra token `name` under a family.
    pub fn extra_id(&self, gptoss: bool, name: &str) -> u32 {
        let index = EXTRA.iter().position(|(extra, _)| *extra == name).unwrap();
        let base = if gptoss {
            256 + OSS_MARKERS.len()
        } else {
            256 + QWEN_SPECIALS.len()
        };
        (base + index) as u32
    }
}
