//! Start-up metadata lines of the serving engine: `leleka-serve meta: <section> v=1 key=value ...` (STRA-325).
//!
//! Operator log only. The lines are written to stderr beside the `leleka-serve cpu:` / `gpu:` kernel lines, change no
//! state and no result, and are machine-parsable: one line per section, the section name is the first token after
//! `meta:`, then `key=value` tokens separated by single blanks. A value never contains a blank or `=` (see `token`).
//! The first token after the section is `v=1`; a change of a key or of its meaning raises it. Sections:
//!
//! * `build` - the build id: git commit, dirty flag, target triple, cargo features, cargo profile, plus the effective
//!   profile name and the hashes `profile_sha256` (of the profile file, handed in by the launcher through
//!   `LELEKA_PROFILE_SHA256`, `unset` without one) and `values_sha256` (of the effective tuning values of the `config`
//!   section, computed here).
//! * `model` - the model digest as RECORDED (the pinned constant of this build; nothing is hashed here), and size and
//!   mtime of the model files.
//! * `config` - the effective tuning: context, prompt chunk, prefix block and tail, cpu workers, KV mode, expert tier,
//!   speculation.
//! * `cache` - the engine's own caches at the moment the stack opened: prefix-cache entries and bytes,
//!   `engine_state=EMPTY|WARM`. The OS page cache is not the engine's to know and is not probed here (the runner
//!   records it, `scripts/e2e/evidence/engine_meta_lines.md`).
//!
//! The field list and its use by `scripts/e2e/evidence/capture.py` are in `scripts/e2e/evidence/engine_meta_lines.md`;
//! the golden sample `scripts/e2e/evidence/golden/engine_meta_sample.txt` is pinned by a test here and parsed by a test
//! there.
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Version of every section (`v=`).
pub(crate) const META_VERSION: u32 = 1;
/// The text of `mapping=` in the model section: how `digest=` is made from the recorded shard digests.
pub(crate) const MODEL_DIGEST_MAPPING: &str = "pinned-constant:sha256(shard0.raw32||shard1.raw32)";

/// A value as one token: blanks, `=` and control characters become `_`; empty becomes `-`.
fn token(value: &str) -> String {
    let cleaned: String =
        value.chars().map(|c| if c.is_whitespace() || c == '=' || c.is_control() { '_' } else { c }).collect();
    if cleaned.is_empty() { "-".to_owned() } else { cleaned }
}

fn line(section: &str, fields: &[(&str, String)]) -> String {
    let mut out = format!("meta: {section} v={META_VERSION}");
    for (key, value) in fields {
        out.push(' ');
        out.push_str(key);
        out.push('=');
        out.push_str(&token(value));
    }
    out
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// What the binary was built from (`build.rs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BuildInfo {
    pub(crate) commit: String,
    /// `0`, `1` or `unknown`.
    pub(crate) dirty: String,
    pub(crate) target: String,
    /// Comma separated, `-` when none.
    pub(crate) features: String,
    pub(crate) cargo_profile: String,
}
impl BuildInfo {
    pub(crate) fn current() -> Self {
        Self {
            commit: env!("LELEKA_BUILD_COMMIT").to_owned(),
            dirty: env!("LELEKA_BUILD_DIRTY").to_owned(),
            target: env!("LELEKA_BUILD_TARGET").to_owned(),
            features: env!("LELEKA_BUILD_FEATURES").to_owned(),
            cargo_profile: env!("LELEKA_BUILD_PROFILE").to_owned(),
        }
    }
}

/// The profile the launcher selected. The engine itself only receives the profile's VALUES (arguments and environment);
/// the name and the hash of the file come from `LELEKA_PROFILE` and `LELEKA_PROFILE_SHA256` when the launcher sets
/// them. Unset is printed as `none` / `unset`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProfileInfo {
    pub(crate) name: Option<String>,
    pub(crate) sha256: Option<String>,
}
impl ProfileInfo {
    pub(crate) fn from_values(name: Option<&str>, sha256: Option<&str>) -> Self {
        Self {
            name: name.map(str::trim).filter(|v| !v.is_empty()).map(str::to_owned),
            sha256: sha256.map(|v| v.trim().to_ascii_lowercase()).filter(|v| is_sha256_hex(v)),
        }
    }
    pub(crate) fn from_settings(settings: &crate::settings::Settings) -> Self {
        Self::from_values(settings.serve.profile.as_deref(), settings.serve.profile_sha256.as_deref())
    }
}

/// One model file: stat only (size and mtime), never its content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ModelFile {
    /// File name without directory.
    pub(crate) name: String,
    pub(crate) bytes: Option<u64>,
    pub(crate) mtime_unix_s: Option<u64>,
}
impl ModelFile {
    pub(crate) fn stat(path: &Path) -> Self {
        let name = path.file_name().map_or_else(|| "-".to_owned(), |n| n.to_string_lossy().into_owned());
        let meta = std::fs::metadata(path).ok();
        Self {
            name,
            bytes: meta.as_ref().map(|m| m.len()),
            mtime_unix_s: meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ModelInfo {
    /// The recorded digest (`sha256:<hex>`), not computed here.
    pub(crate) digest: String,
    pub(crate) files: Vec<ModelFile>,
}
impl ModelInfo {
    pub(crate) fn recorded(digest: &str, paths: &[PathBuf]) -> Self {
        Self { digest: digest.to_owned(), files: paths.iter().map(|p| ModelFile::stat(p)).collect() }
    }
}

/// The effective tuning values. Every field is a plain value so the formatting is testable without a model or a GPU.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConfigFacts {
    pub(crate) context_tokens: u32,
    /// Prompt chunk (`--original-prefill-capacity`).
    pub(crate) chunk: usize,
    /// Tokens per prefix block; `None` when the prefix cache is off.
    pub(crate) prefix_block: Option<usize>,
    /// `off`, `prompt` or `reply`; `none` without a prefix cache.
    pub(crate) prefix_tail: &'static str,
    pub(crate) cpu_workers: i32,
    /// KV storage name (`int8`).
    pub(crate) kv: String,
    pub(crate) kv_resident_cells: usize,
    /// `off`, `auto` or the slot count.
    pub(crate) expert_tier: String,
    pub(crate) expert_per_layer: bool,
    pub(crate) expert_profile: bool,
    pub(crate) pcie_frac: f64,
    pub(crate) spec_min_p: f32,
}
impl ConfigFacts {
    /// The (key, value) pairs of the section in their fixed order; also the text `values_sha256` is taken over.
    fn fields(&self) -> Vec<(&'static str, String)> {
        let flag = |b: bool| (if b { "1" } else { "0" }).to_owned();
        vec![
            ("context_tokens", self.context_tokens.to_string()),
            ("kv", self.kv.clone()),
            // the engine serves one request at a time
            ("slots", "1".to_owned()),
            // the prompt batch is the prefill chunk
            ("batch", self.chunk.to_string()),
            ("speculation", "mtp".to_owned()),
            ("spec_min_p", self.spec_min_p.to_string()),
            ("chunk", self.chunk.to_string()),
            ("prefix_cache", (if self.prefix_block.is_some() { "on" } else { "off" }).to_owned()),
            ("prefix_block", self.prefix_block.map_or_else(|| "-".to_owned(), |b| b.to_string())),
            ("prefix_tail", self.prefix_tail.to_owned()),
            ("cpu_workers", self.cpu_workers.to_string()),
            ("kv_resident", self.kv_resident_cells.to_string()),
            ("expert_tier", self.expert_tier.clone()),
            ("expert_per_layer", flag(self.expert_per_layer)),
            ("expert_profile", flag(self.expert_profile)),
            ("pcie_frac", self.pcie_frac.to_string()),
        ]
    }
    /// SHA-256 of `key=value\n` for every field (lower-case hex). Two runs with the same effective values have the same
    /// hash.
    pub(crate) fn values_sha256(&self) -> String {
        let mut text = String::new();
        for (key, value) in self.fields() {
            text.push_str(key);
            text.push('=');
            text.push_str(&value);
            text.push('\n');
        }
        let digest = Sha256::digest(text.as_bytes());
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// The engine's own caches when the stack has opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CacheFacts {
    pub(crate) prefix_on: bool,
    pub(crate) prefix_entries: u32,
    pub(crate) prefix_blocks: u32,
    pub(crate) prefix_used_bytes: u64,
    pub(crate) prefix_budget_bytes: u64,
}

/// The `build` line.
fn build_line(build: &BuildInfo, profile: &ProfileInfo, config: &ConfigFacts) -> String {
    line(
        "build",
        &[
            ("commit", build.commit.clone()),
            ("dirty", build.dirty.clone()),
            ("target", build.target.clone()),
            ("features", build.features.clone()),
            ("cargo_profile", build.cargo_profile.clone()),
            ("profile", profile.name.clone().unwrap_or_else(|| "none".to_owned())),
            ("profile_sha256", profile.sha256.clone().unwrap_or_else(|| "unset".to_owned())),
            ("values_sha256", config.values_sha256()),
        ],
    )
}
/// The `model` line.
fn model_line(model: &ModelInfo) -> String {
    let mut model_fields = vec![
        ("digest", model.digest.clone()),
        ("mapping", MODEL_DIGEST_MAPPING.to_owned()),
        ("verify", "recorded-no-rehash".to_owned()),
        ("files", model.files.len().to_string()),
    ];
    let mut file_keys: Vec<(String, String)> = Vec::new();
    for (index, file) in model.files.iter().enumerate() {
        let number = |v: Option<u64>| v.map_or_else(|| "-".to_owned(), |n| n.to_string());
        file_keys.push((
            format!("file{index}"),
            format!("{}:{}:{}", token(&file.name).replace(':', "_"), number(file.bytes), number(file.mtime_unix_s)),
        ));
    }
    let owned: Vec<(&str, String)> = file_keys.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    model_fields.extend(owned);
    line("model", &model_fields)
}

/// The `build`, `model` and `config` lines (without the `leleka-serve ` prefix), in this order.
pub(crate) fn startup_lines(
    build: &BuildInfo,
    profile: &ProfileInfo,
    model: &ModelInfo,
    config: &ConfigFacts,
) -> Vec<String> {
    vec![build_line(build, profile, config), model_line(model), line("config", &config.fields())]
}

/// The `cache` line.
pub(crate) fn cache_line(cache: &CacheFacts) -> String {
    let warm = cache.prefix_entries > 0 || cache.prefix_blocks > 0;
    line(
        "cache",
        &[
            ("engine_state", (if warm { "WARM" } else { "EMPTY" }).to_owned()),
            ("prefix_cache", (if cache.prefix_on { "on" } else { "off" }).to_owned()),
            ("prefix_entries", cache.prefix_entries.to_string()),
            ("prefix_blocks", cache.prefix_blocks.to_string()),
            ("prefix_used_bytes", cache.prefix_used_bytes.to_string()),
            ("prefix_budget_bytes", cache.prefix_budget_bytes.to_string()),
            ("os_page_cache", "not-probed".to_owned()),
        ],
    )
}

/// Write lines to stderr with the engine's prefix.
pub(crate) fn emit(lines: &[String]) {
    use std::io::Write;
    let mut err = std::io::stderr().lock();
    for l in lines {
        let _ = writeln!(err, "leleka-serve {l}");
    }
}

#[cfg(test)]
mod tests;
