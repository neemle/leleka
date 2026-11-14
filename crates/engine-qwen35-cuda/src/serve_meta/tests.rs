//! Pins the start-up meta lines: they match the golden sample byte for byte, each is one section of single-blank
//! separated key=value tokens, an unset profile prints as `none`, values cannot split a token, the values hash
//! follows only the values, model files are statted and never read, and formatting is deterministic.

use super::{
    BuildInfo, CacheFacts, ConfigFacts, MODEL_DIGEST_MAPPING, ModelFile, ModelInfo, Path, ProfileInfo, cache_line,
    startup_lines, token,
};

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
            ModelFile {
                name: "model-00001-of-00002.gguf".to_owned(),
                bytes: Some(54_817_524_224),
                mtime_unix_s: Some(1_790_000_000),
            },
            ModelFile {
                name: "model-00002-of-00002.gguf".to_owned(),
                bytes: Some(28_800_138_432),
                mtime_unix_s: Some(1_790_000_001),
            },
        ],
    }
}
pub(super) fn profile() -> ProfileInfo {
    ProfileInfo::from_values(Some("rtx5090-32g"), Some(PROFILE_SHA))
}
pub(super) fn cache() -> CacheFacts {
    CacheFacts {
        prefix_on: true,
        prefix_entries: 0,
        prefix_blocks: 0,
        prefix_used_bytes: 0,
        prefix_budget_bytes: 5_713_000_000,
    }
}

/// The golden sample is shared with `scripts/e2e/evidence` (capture.py parses the same file): this pins the format of
/// every line.
#[test]
fn the_meta_lines_match_the_golden_sample_byte_for_byte() {
    let mut lines = startup_lines(&build(), &profile(), &model(), &config());
    lines.push(cache_line(&cache()));
    let produced: String = lines.iter().map(|l| format!("leleka-serve {l}\n")).collect();
    let golden = include_str!("../../../../scripts/e2e/evidence/golden/engine_meta_sample.txt").replace("\r\n", "\n");
    let golden_meta: String =
        golden.lines().filter(|l| l.starts_with("leleka-serve meta: ")).map(|l| format!("{l}\n")).collect();
    assert_eq!(produced, golden_meta);
}

fn expected_build_line() -> String {
    format!(
        "meta: build v=1 commit={COMMIT} dirty=0 target=x86_64-unknown-linux-gnu features=sm86 \
         cargo_profile=release profile=rtx5090-32g profile_sha256={PROFILE_SHA} values_sha256={}",
        config().values_sha256()
    )
}

fn expected_model_line() -> String {
    format!(
        "meta: model v=1 digest={DIGEST} mapping={MODEL_DIGEST_MAPPING} verify=recorded-no-rehash files=2 \
         file0=model-00001-of-00002.gguf:54817524224:1790000000 \
         file1=model-00002-of-00002.gguf:28800138432:1790000001"
    )
}

const EXPECTED_CONFIG_LINE: &str = "meta: config v=1 context_tokens=262144 kv=int8 slots=1 batch=8192 \
     speculation=mtp spec_min_p=0 chunk=8192 prefix_cache=on prefix_block=8192 prefix_tail=reply cpu_workers=15 \
     kv_resident=32768 expert_tier=auto expert_per_layer=1 expert_profile=1 pcie_frac=0.45";

const EXPECTED_CACHE_LINE: &str = "meta: cache v=1 engine_state=EMPTY prefix_cache=on prefix_entries=0 \
     prefix_blocks=0 prefix_used_bytes=0 prefix_budget_bytes=5713000000 os_page_cache=not-probed";

#[test]
fn the_lines_are_exact() {
    let lines = startup_lines(&build(), &profile(), &model(), &config());
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0], expected_build_line());
    assert_eq!(lines[1], expected_model_line());
    assert_eq!(lines[2], EXPECTED_CONFIG_LINE);
    assert_eq!(cache_line(&cache()), EXPECTED_CACHE_LINE);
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
    assert_eq!(
        ProfileInfo::from_values(Some("x"), Some(&PROFILE_SHA.to_ascii_uppercase())).sha256.as_deref(),
        Some(PROFILE_SHA)
    );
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
    let odd = ModelInfo {
        digest: "sha256:a b=c".to_owned(),
        files: vec![ModelFile { name: "my model=1.gguf".to_owned(), bytes: None, mtime_unix_s: None }],
    };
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

/// Start-up reads file metadata only: a missing file is `-`, an existing one is its length and mtime, and nothing
/// reads its content.
#[test]
fn model_files_are_statted_never_read() {
    let missing = ModelFile::stat(Path::new("/definitely/not/here/model.gguf"));
    assert_eq!((missing.name.as_str(), missing.bytes, missing.mtime_unix_s), ("model.gguf", None, None));
    let here = ModelFile::stat(Path::new(file!()));
    assert!(here.bytes.is_none() || here.bytes.unwrap() > 0);
}

/// The formatting is a pure function of its inputs (no clock, no environment, no file): the same inputs give the same
/// lines, so enabling the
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
