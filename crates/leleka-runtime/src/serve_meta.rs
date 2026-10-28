//! Start-up metadata lines of the serving engine: `leleka-serve meta: <section> v=1 key=value ...` (STRA-325).
//!
//! Operator log only. The lines are written to stderr beside the `leleka-serve cpu:` / `gpu:` kernel lines, change no state and no result, and
//! are machine-parsable: one line per section, the section name is the first token after `meta:`, then `key=value` tokens separated by single
//! blanks. A value never contains a blank or `=` (see `token`). The first token after the section is `v=1`; a change of a key or of its meaning
//! raises it. Sections:
//!
//! * `build`  - the build id: git commit, dirty flag, target triple, cargo features, cargo profile, plus the effective profile name and the hashes
//!   `profile_sha256` (of the profile file, handed in by the launcher through `LELEKA_PROFILE_SHA256`, `unset` without one) and `values_sha256`
//!   (of the effective tuning values of the `config` section, computed here).
//! * `model`  - the model digest as RECORDED (the pinned constant of this build; nothing is hashed here), and size and mtime of the model files.
//! * `config` - the effective tuning: context, prompt chunk, prefix block and tail, cpu workers, KV mode, expert tier, speculation.
//! * `cache`  - the engine's own caches at the moment the stack opened: prefix-cache entries and bytes, `engine_state=EMPTY|WARM`. The OS page
//!   cache is not the engine's to know and is not probed here (the runner records it, `scripts/e2e/evidence/engine_meta_lines.md`).
//!
//! The field list and its use by `scripts/e2e/evidence/capture.py` are in `scripts/e2e/evidence/engine_meta_lines.md`; the golden sample
//! `scripts/e2e/evidence/golden/engine_meta_sample.txt` is pinned by a test here and parsed by a test there.
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Version of every section (`v=`).
pub(crate) const META_VERSION: u32 = 1;
/// The text of `mapping=` in the model section: how `digest=` is made from the recorded shard digests.
pub(crate) const MODEL_DIGEST_MAPPING: &str = "pinned-constant:sha256(shard0.raw32||shard1.raw32)";

/// A value as one token: blanks, `=` and control characters become `_`; empty becomes `-`.
fn token(value: &str) -> String {
    let cleaned: String = value.chars().map(|c| if c.is_whitespace() || c == '=' || c.is_control() { '_' } else { c }).collect();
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

/// The profile the launcher selected. The engine itself only receives the profile's VALUES (arguments and environment); the name and the hash
/// of the file come from `LELEKA_PROFILE` and `LELEKA_PROFILE_SHA256` when the launcher sets them. Unset is printed as `none` / `unset`.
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
    pub(crate) fn from_environment() -> Self {
        Self::from_values(std::env::var("LELEKA_PROFILE").ok().as_deref(), std::env::var("LELEKA_PROFILE_SHA256").ok().as_deref())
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
            mtime_unix_s: meta.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()),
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
    /// SHA-256 of `key=value\n` for every field (lower-case hex). Two runs with the same effective values have the same hash.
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

/// The `build`, `model` and `config` lines (without the `leleka-serve ` prefix), in this order.
pub(crate) fn startup_lines(build: &BuildInfo, profile: &ProfileInfo, model: &ModelInfo, config: &ConfigFacts) -> Vec<String> {
    let mut lines = Vec::with_capacity(3);
    lines.push(line(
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
    ));
    let mut model_fields = vec![("digest", model.digest.clone()), ("mapping", MODEL_DIGEST_MAPPING.to_owned()), ("verify", "recorded-no-rehash".to_owned()), ("files", model.files.len().to_string())];
    let mut file_keys: Vec<(String, String)> = Vec::new();
    for (index, file) in model.files.iter().enumerate() {
        let number = |v: Option<u64>| v.map_or_else(|| "-".to_owned(), |n| n.to_string());
        file_keys.push((format!("file{index}"), format!("{}:{}:{}", token(&file.name).replace(':', "_"), number(file.bytes), number(file.mtime_unix_s))));
    }
    let owned: Vec<(&str, String)> = file_keys.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    model_fields.extend(owned);
    lines.push(line("model", &model_fields));
    lines.push(line("config", &config.fields()));
    lines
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
mod tests {
    use super::*;

    const DIGEST: &str = "sha256:80d5e3333801cedbca81a5c19c24ed6bb48fd56977acd190318f66b23a1766a3";
    const PROFILE_SHA: &str = "b5ebb652ad9b091e0e045e44d8adeb49fa7319c2f365c2ad150a3d567221e0cb";
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    pub(super) fn build() -> BuildInfo {
        BuildInfo {
            commit: COMMIT.to_owned(),
            dirty: "0".to_owned(),
            target: "x86_64-unknown-linux-gnu".to_owned(),
            features: "sm86".to_owned(),
            cargo_profile: "release".to_owned(),
        }
    }
    pub(super) fn config() -> ConfigFacts {
        ConfigFacts {
            context_tokens: 262_144,
            chunk: 8192,
            prefix_block: Some(8192),
            prefix_tail: "reply",
            cpu_workers: 15,
            kv: "int8".to_owned(),
            kv_resident_cells: 32_768,
            expert_tier: "auto".to_owned(),
            expert_per_layer: true,
            expert_profile: true,
            pcie_frac: 0.45,
            spec_min_p: 0.0,
        }
    }
    pub(super) fn model() -> ModelInfo {
        ModelInfo {
            digest: DIGEST.to_owned(),
            files: vec![
                ModelFile { name: "model-00001-of-00002.gguf".to_owned(), bytes: Some(54_817_524_224), mtime_unix_s: Some(1_790_000_000) },
                ModelFile { name: "model-00002-of-00002.gguf".to_owned(), bytes: Some(28_800_138_432), mtime_unix_s: Some(1_790_000_001) },
            ],
        }
    }
    pub(super) fn profile() -> ProfileInfo {
        ProfileInfo::from_values(Some("rtx5090-32g"), Some(PROFILE_SHA))
    }
    pub(super) fn cache() -> CacheFacts {
        CacheFacts { prefix_on: true, prefix_entries: 0, prefix_blocks: 0, prefix_used_bytes: 0, prefix_budget_bytes: 5_713_000_000 }
    }

    /// The golden sample is shared with `scripts/e2e/evidence` (capture.py parses the same file): this pins the format of every line.
    #[test]
    fn the_meta_lines_match_the_golden_sample_byte_for_byte() {
        let mut lines = startup_lines(&build(), &profile(), &model(), &config());
        lines.push(cache_line(&cache()));
        let produced: String = lines.iter().map(|l| format!("leleka-serve {l}\n")).collect();
        let golden = include_str!("../../../scripts/e2e/evidence/golden/engine_meta_sample.txt").replace("\r\n", "\n");
        let golden_meta: String = golden.lines().filter(|l| l.starts_with("leleka-serve meta: ")).map(|l| format!("{l}\n")).collect();
        assert_eq!(produced, golden_meta);
    }

    #[test]
    fn the_lines_are_exact() {
        let lines = startup_lines(&build(), &profile(), &model(), &config());
        assert_eq!(lines.len(), 3);
        assert_eq!(
            lines[0],
            format!(
                "meta: build v=1 commit={COMMIT} dirty=0 target=x86_64-unknown-linux-gnu features=sm86 cargo_profile=release profile=rtx5090-32g profile_sha256={PROFILE_SHA} values_sha256={}",
                config().values_sha256()
            )
        );
        assert_eq!(
            lines[1],
            format!(
                "meta: model v=1 digest={DIGEST} mapping={MODEL_DIGEST_MAPPING} verify=recorded-no-rehash files=2 file0=model-00001-of-00002.gguf:54817524224:1790000000 file1=model-00002-of-00002.gguf:28800138432:1790000001"
            )
        );
        assert_eq!(
            lines[2],
            "meta: config v=1 context_tokens=262144 kv=int8 slots=1 batch=8192 speculation=mtp spec_min_p=0 chunk=8192 prefix_cache=on prefix_block=8192 prefix_tail=reply cpu_workers=15 kv_resident=32768 expert_tier=auto expert_per_layer=1 expert_profile=1 pcie_frac=0.45"
        );
        assert_eq!(
            cache_line(&cache()),
            "meta: cache v=1 engine_state=EMPTY prefix_cache=on prefix_entries=0 prefix_blocks=0 prefix_used_bytes=0 prefix_budget_bytes=5713000000 os_page_cache=not-probed"
        );
    }

    #[test]
    fn every_line_is_one_section_of_single_blank_separated_key_value_tokens() {
        let mut lines = startup_lines(&build(), &ProfileInfo::from_values(None, None), &model(), &config());
        lines.push(cache_line(&cache()));
        for l in &lines {
            let mut tokens = l.split(' ');
            assert_eq!(tokens.next(), Some("meta:"));
            let section = tokens.next().unwrap();
            assert!(["build", "model", "config", "cache"].contains(&section), "{l}");
            assert_eq!(tokens.next(), Some("v=1"), "{l}");
            for t in tokens {
                let (key, value) = t.split_once('=').unwrap_or_else(|| panic!("token without = in {l}"));
                assert!(!key.is_empty() && !value.is_empty() && !value.contains('='), "{t} in {l}");
            }
            assert!(!l.contains("  ") && !l.contains('\n') && !l.contains('\r'));
        }
    }

    #[test]
    fn an_unset_profile_is_printed_as_none_and_unset_and_a_bad_hash_is_refused() {
        let lines = startup_lines(&build(), &ProfileInfo::from_values(None, None), &model(), &config());
        assert!(lines[0].contains(" profile=none profile_sha256=unset values_sha256="));
        assert_eq!(ProfileInfo::from_values(Some("  "), Some("not-a-hash")), ProfileInfo { name: None, sha256: None });
        assert_eq!(ProfileInfo::from_values(Some("x"), Some(&PROFILE_SHA.to_ascii_uppercase())).sha256.as_deref(), Some(PROFILE_SHA));
    }

    #[test]
    fn values_sha256_follows_the_values_and_nothing_else() {
        let base = config();
        assert_eq!(base.values_sha256(), config().values_sha256());
        assert_eq!(base.values_sha256().len(), 64);
        for changed in [
            ConfigFacts { chunk: 2048, ..config() },
            ConfigFacts { cpu_workers: 14, ..config() },
            ConfigFacts { prefix_block: None, prefix_tail: "none", ..config() },
            ConfigFacts { expert_tier: "off".to_owned(), ..config() },
            ConfigFacts { kv_resident_cells: 0, ..config() },
        ] {
            assert_ne!(base.values_sha256(), changed.values_sha256());
        }
    }

    #[test]
    fn values_with_blanks_or_equals_cannot_split_a_token() {
        let odd = ModelInfo { digest: "sha256:a b=c".to_owned(), files: vec![ModelFile { name: "my model=1.gguf".to_owned(), bytes: None, mtime_unix_s: None }] };
        let lines = startup_lines(&build(), &profile(), &odd, &config());
        assert!(lines[1].contains(" digest=sha256:a_b_c "), "{}", lines[1]);
        assert!(lines[1].ends_with(" file0=my_model_1.gguf:-:-"), "{}", lines[1]);
        assert_eq!(token(""), "-");
    }

    #[test]
    fn a_cache_with_entries_is_warm() {
        let warm = CacheFacts { prefix_entries: 3, prefix_blocks: 12, prefix_used_bytes: 7, ..cache() };
        assert!(cache_line(&warm).contains(" engine_state=WARM "));
        let off = CacheFacts { prefix_on: false, prefix_budget_bytes: 0, ..cache() };
        assert!(cache_line(&off).contains(" engine_state=EMPTY prefix_cache=off "));
    }

    /// Start-up reads file metadata only: a missing file is `-`, an existing one is its length and mtime, and nothing reads its content.
    #[test]
    fn model_files_are_statted_never_read() {
        let missing = ModelFile::stat(Path::new("/definitely/not/here/model.gguf"));
        assert_eq!((missing.name.as_str(), missing.bytes, missing.mtime_unix_s), ("model.gguf", None, None));
        let here = ModelFile::stat(Path::new(file!()));
        assert!(here.bytes.is_none() || here.bytes.unwrap() > 0);
    }

    /// The formatting is a pure function of its inputs (no clock, no environment, no file): the same inputs give the same lines, so enabling the
    /// report cannot change a result that does not read stderr.
    #[test]
    fn formatting_is_deterministic() {
        let a = startup_lines(&build(), &profile(), &model(), &config());
        let b = startup_lines(&build(), &profile(), &model(), &config());
        assert_eq!(a, b);
    }

    #[test]
    fn this_build_reports_its_own_identity() {
        let current = BuildInfo::current();
        assert!(!current.commit.is_empty() && !current.target.is_empty() && !current.features.is_empty());
        assert!(["0", "1", "unknown"].contains(&current.dirty.as_str()));
        assert!(current.commit == "unknown" || current.commit.len() >= 7, "{}", current.commit);
        assert!(!current.commit.contains(char::is_whitespace) && !current.features.contains(char::is_whitespace));
    }
}
