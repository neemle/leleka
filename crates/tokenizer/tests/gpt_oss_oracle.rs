//! The gpt-oss tokenizer built from a real GGUF vocabulary must give llama.cpp's own token ids.
//!
//! The expected ids in `fixtures/gpt_oss_ids.json` were produced by llama.cpp's `/tokenize` endpoint
//! (`add_special` false; `parse_special` false for "plain" and true for "special") on the strings of
//! `fixtures/gpt_oss_corpus.json`. The vocabulary is part of the model file, which is not in the
//! repository, so the test needs `LELEKA_GPTOSS_GGUF=<path to gpt-oss-20b-MXFP4.gguf>` and is skipped
//! (with a message) otherwise.

use leleka_gguf::Gguf;
use leleka_tokenizer::gguf_bpe::GgufBpe;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Corpus entries where Leleka deliberately differs from the llama.cpp build used as the oracle: the
/// pre-tokenizer here is OpenAI's o200k expression, in which combining marks (`\p{M}`) belong to the
/// word they follow; llama.cpp's rewritten expression leaves `\p{M}` out and splits such words (Indic
/// scripts, here a Hindi sentence). See docs/gpt-oss-tokenizer.md.
const KNOWN_MARK_DIVERGENCE: [usize; 1] = [27];

fn load() -> Option<GgufBpe> {
    let Some(path) = std::env::var_os("LELEKA_GPTOSS_GGUF") else {
        eprintln!("skipped: set LELEKA_GPTOSS_GGUF to the gpt-oss-20b GGUF to run this test");
        return None;
    };
    let size = std::fs::metadata(&path).expect("model file").len();
    let gguf = Gguf::read(
        BufReader::with_capacity(1 << 20, File::open(Path::new(&path)).expect("open")),
        size,
    )
    .expect("valid GGUF");
    Some(GgufBpe::from_gguf(&gguf).expect("tokenizer"))
}

fn fixture(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).expect("fixture")).expect("fixture JSON")
}

fn ids(value: &serde_json::Value) -> Vec<u32> {
    match value {
        serde_json::Value::Array(a) => a
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("integer id")).expect("id range"))
            .collect(),
        // a one-element list that the fixture writer flattened
        serde_json::Value::Number(n) => vec![u32::try_from(n.as_u64().expect("id")).expect("id")],
        serde_json::Value::Null => Vec::new(),
        other => panic!("unexpected id list {other}"),
    }
}

/// Compare one corpus case in both modes; mismatches go to `failures`.
fn check_case(tok: &GgufBpe, i: usize, text: &str, case: &serde_json::Value, failures: &mut Vec<String>) {
    for (mode, special) in [("plain", false), ("special", true)] {
        let want = ids(&case[mode]);
        let got = tok.encode(text, special);
        if !special && want.iter().any(|id| *id >= 199_998) {
            // llama.cpp's server forges Harmony markers from text even when special parsing is
            // off; Leleka must not (user text cannot create role markers)
            if got.iter().any(|id| tok.is_special(*id)) {
                failures.push(format!("case {i}: plain text produced a special token"));
            }
            continue;
        }
        if got != want {
            failures.push(format!(
                "case {i} ({mode}) {text:?}\n   ours   {got:?}\n   llama  {want:?}"
            ));
        }
    }
}

#[test]
fn token_ids_equal_llama_cpp_on_the_corpus() {
    let Some(tok) = load() else { return };
    let corpus = fixture("gpt_oss_corpus.json");
    let expected = fixture("gpt_oss_ids.json");
    let cases = expected["cases"].as_array().expect("cases");
    let texts = corpus.as_array().expect("corpus");
    assert_eq!(texts.len(), cases.len(), "fixture lengths");
    let mut failures = Vec::new();
    for (i, (text, case)) in texts.iter().zip(cases).enumerate() {
        let text = text.as_str().expect("string");
        if KNOWN_MARK_DIVERGENCE.contains(&i) {
            continue;
        }
        check_case(&tok, i, text, case, &mut failures);
    }
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn the_vocabulary_has_the_harmony_special_tokens() {
    let Some(tok) = load() else { return };
    for (text, id) in [
        ("<|start|>", 200006),
        ("<|end|>", 200007),
        ("<|message|>", 200008),
        ("<|channel|>", 200005),
        ("<|return|>", 200002),
        ("<|call|>", 200012),
        ("<|constrain|>", 200003),
    ] {
        assert_eq!(tok.token_id(text), Some(id), "{text}");
        assert!(tok.is_special(id));
    }
    assert_eq!(tok.eos, Some(200002));
}
