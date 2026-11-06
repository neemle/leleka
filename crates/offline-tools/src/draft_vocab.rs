//! `tools/draft_vocab.py`: the MTP draft head's token subset (`rt/draft_vocab.bin`, int32 ids) extended with whole
//! scripts. The base ids keep their order; the added ones follow in id order.
use std::{collections::BTreeSet, fs, path::Path};

use crate::Result;

pub const SCRIPTS: &[(&str, &[(u32, u32)])] = &[
    (
        "han",
        &[
            (0x3400, 0x4DBF),
            (0x4E00, 0x9FFF),
            (0xF900, 0xFAFF),
            (0x20000, 0x2FA1F),
        ],
    ),
    (
        "kana",
        &[(0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)],
    ),
    (
        "hangul",
        &[(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)],
    ),
    (
        "cjk_punct",
        &[(0x3000, 0x303F), (0xFF00, 0xFF65), (0xFFA0, 0xFFEF)],
    ),
    (
        "cyrillic",
        &[
            (0x0400, 0x04FF),
            (0x0500, 0x052F),
            (0x1C80, 0x1C8F),
            (0x2DE0, 0x2DFF),
            (0xA640, 0xA69F),
        ],
    ),
];

fn group(name: &str) -> Option<Vec<&str>> {
    (name == "cjk").then(|| vec!["han", "kana", "hangul", "cjk_punct"])
}

/// Which scripts occur in `text` (as indices into [`SCRIPTS`]).
fn scripts_of(text: &str) -> u32 {
    let mut found = 0u32;
    for ch in text.chars() {
        let c = ch as u32;
        for (i, (_, ranges)) in SCRIPTS.iter().enumerate() {
            if ranges.iter().any(|&(a, b)| a <= c && c <= b) {
                found |= 1 << i;
            }
        }
    }
    found
}

/// A token's text, or `None` when its bytes are not whole UTF-8 characters or it is outside the byte alphabet.
fn token_text(token: &str, chars: &std::collections::HashMap<char, u8>) -> Option<String> {
    let bytes = token
        .chars()
        .map(|c| chars.get(&c).copied())
        .collect::<Option<Vec<u8>>>()?;
    String::from_utf8(bytes).ok()
}

pub struct Options<'a> {
    pub gguf: &'a Path,
    pub base: Option<&'a Path>,
    pub add: &'a str,
    pub out: Option<&'a Path>,
    pub stats: bool,
}

fn read_base_ids(base: Option<&Path>) -> Result<Vec<i32>> {
    let Some(path) = base else {
        return Ok(Vec::new());
    };
    let blob = fs::read(path)?;
    if blob.len() % 4 != 0 {
        return Err(format!("{}: not an int32 array", path.display()).into());
    }
    Ok(blob
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect())
}

/// The bit set of the scripts named by `--add`.
fn wanted_scripts(add: &str) -> Result<u32> {
    let mut want = 0u32;
    for item in add.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let names = group(item).unwrap_or_else(|| vec![item]);
        for name in names {
            let index = SCRIPTS
                .iter()
                .position(|(s, _)| *s == name)
                .ok_or_else(|| {
                    format!(
                        "--add {item}: expected one of han, kana, hangul, cjk_punct, cyrillic, cjk"
                    )
                })?;
            want |= 1 << index;
        }
    }
    Ok(want)
}

/// One report line: how many of the selected ids (and of all tokens) fall in each script.
fn script_stats(kinds: &[u32], label: &str, selected: &[i32]) -> String {
    let cells: Vec<String> = SCRIPTS
        .iter()
        .enumerate()
        .map(|(i, (name, _))| {
            let counted = selected
                .iter()
                .filter(|&&id| kinds[id as usize] & (1 << i) != 0)
                .count();
            let full = kinds.iter().filter(|&&k| k & (1 << i) != 0).count();
            format!("{name} {counted}/{full}")
        })
        .collect();
    format!("{label}: {} ids; {}\n", selected.len(), cells.join(", "))
}

fn token_kinds(tokens: &[String]) -> Vec<u32> {
    let (_, chars) = leleka_tokenizer::byte_alphabet();
    tokens
        .iter()
        .map(|t| token_text(t, &chars).map_or(0, |text| scripts_of(&text)))
        .collect()
}

fn check_base_ids(path: Option<&Path>, base: &[i32], n: usize) -> Result<()> {
    if base.iter().any(|&i| i < 0 || i as usize >= n) {
        return Err(format!(
            "{} has ids outside the vocabulary ({n})",
            path.map(|p| p.display().to_string()).unwrap_or_default()
        )
        .into());
    }
    Ok(())
}

/// The stats lines of the base ids and of the base plus the added ids.
fn selection_stats(kinds: &[u32], base: &[i32], added: &[i32], ids: &[i32]) -> String {
    let mut report = String::new();
    if !base.is_empty() {
        report += &script_stats(kinds, "base", base);
    }
    if !added.is_empty() {
        report += &script_stats(kinds, "new", ids);
    }
    report
}

fn write_ids(out: &Path, ids: &[i32], n_added: usize) -> Result<String> {
    let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    fs::write(out, bytes)?;
    Ok(format!(
        "wrote {}: {} ids ({} added)\n",
        out.display(),
        ids.len(),
        n_added
    ))
}

/// Returns what the Python tool prints; writes `out` when given.
pub fn run(options: &Options) -> Result<String> {
    let metadata = leleka_model_format::gguf::tokenizer_metadata(options.gguf)?;
    let n = metadata.tokens.len();
    let kinds = token_kinds(&metadata.tokens);
    let base = read_base_ids(options.base)?;
    check_base_ids(options.base, &base, n)?;
    let want = wanted_scripts(options.add)?;
    let have: BTreeSet<i32> = base.iter().copied().collect();
    let added: Vec<i32> = (0..n as i32)
        .filter(|i| !have.contains(i) && kinds[*i as usize] & want != 0)
        .collect();
    let mut ids = base.clone();
    ids.extend(&added);

    let mut report = String::new();
    if options.stats || options.out.is_none() {
        report += &selection_stats(&kinds, &base, &added, &ids);
    }
    if let Some(out) = options.out {
        report += &write_ids(out, &ids, added.len())?;
    }
    Ok(report)
}
