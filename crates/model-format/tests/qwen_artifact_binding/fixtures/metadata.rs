//! Functions: `insert_scalar_profile`, `insert_array_profile`, `insert_tokenizer_profile`, `metadata` and 1 more.
//! Split out of `fixtures` to keep its files under the line limit.

use super::{BTreeMap, Meta};

const SCALAR_PROFILE: [(&str, u64); 29] = [
    ("block_count", 48),
    ("context_length", 262144),
    ("embedding_length", 2560),
    ("embedding_length_per_layer_input", 160),
    ("full_attention_interval", 4),
    ("expert_count", 512),
    ("expert_used_count", 10),
    ("expert_feed_forward_length", 640),
    ("expert_shared_feed_forward_length", 640),
    ("attention.head_count", 24),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 256),
    ("attention.value_length", 256),
    ("hyper_connection.count", 4),
    ("hyper_connection.low_rank", 320),
    ("rope.dimension_count", 64),
    ("attention.indexer.head_count", 4),
    ("attention.indexer.key_length", 128),
    ("attention.indexer.top_k", 2048),
    ("ssm.conv_kernel", 4),
    ("ssm.state_size", 128),
    ("ssm.group_count", 16),
    ("ssm.time_step_rank", 48),
    ("ssm.inner_size", 6144),
    ("ple.ngram_size", 3),
    ("ple.heads_per_ngram", 8),
    ("ple.conv_kernel", 4),
    ("ple.eos_token_id", 248044),
    ("ple.image_token_id", 248056),
];

fn insert_scalar_profile(map: &mut BTreeMap<String, Meta>) {
    for (key, value) in SCALAR_PROFILE {
        map.insert(format!("qwen4exp.{key}"), Meta::U64(value));
    }
    map.insert("general.architecture".to_owned(), Meta::Text("qwen4exp".to_owned()));
    map.insert("qwen4exp.attention.layer_norm_rms_epsilon".to_owned(), Meta::F32(0.000001));
    map.insert("qwen4exp.rope.freq_base".to_owned(), Meta::F32(10_000_000.));
}

fn insert_array_profile(map: &mut BTreeMap<String, Meta>) {
    for (key, values) in [
        ("attention.compress_ratios", [0, 0, 0, 4].repeat(12)),
        ("rope.dimension_sections", vec![11, 11, 10, 0]),
        ("ple.layers", vec![1]),
        (
            "ple.head_offsets",
            vec![
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455,
                200000548, 220000655, 240000802, 260000955, 280001114, 300001275,
            ],
        ),
        (
            "ple.head_vocab_sizes",
            vec![
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093,
                20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
        ),
        ("ple.layer_multipliers", vec![23703573157769, 20109073645365, 8052911324071]),
    ] {
        map.insert(format!("qwen4exp.{key}"), Meta::U64s(values));
    }
}

fn insert_tokenizer_profile(map: &mut BTreeMap<String, Meta>) {
    map.insert("tokenizer.ggml.model".to_owned(), Meta::Text("gpt2".to_owned()));
    map.insert("tokenizer.ggml.pre".to_owned(), Meta::Text("qwen35".to_owned()));
    map.insert(
        "tokenizer.ggml.tokens".to_owned(),
        Meta::Texts((0..248320).map(|i| format!("synthetic_{i}")).collect()),
    );
    map.insert("tokenizer.ggml.merges".to_owned(), Meta::Texts(vec![]));
    map.insert("tokenizer.chat_template".to_owned(), Meta::Text("synthetic template".to_owned()));
    for (key, id) in [("bos", 248044), ("padding", 248044), ("eos", 248046)] {
        map.insert(format!("tokenizer.ggml.{key}_token_id"), Meta::U64(id));
    }
}

pub fn metadata() -> BTreeMap<String, Meta> {
    let mut map = BTreeMap::new();
    insert_scalar_profile(&mut map);
    insert_array_profile(&mut map);
    insert_tokenizer_profile(&mut map);
    map
}

pub(super) fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}
