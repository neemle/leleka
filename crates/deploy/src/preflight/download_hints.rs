//! Hints about what the first run downloads: the Hugging Face token and the VRAM expert tier.

use super::{Check, ExpertProfileState, Facts, Level, Needs, Profile, check};

pub(super) fn check_hf_token(facts: &Facts, needs: &Needs, checks: &mut Vec<Check>) {
    if needs.shard_bytes_missing > 0 && !facts.hf_token_set {
        checks.push(check(
            "hf-token",
            Level::Warn,
            "Hugging Face token",
            "HF_TOKEN is not set; the pinned shard repository is fetched anonymously".into(),
            Some(
                "if the download answers 401/403, export HF_TOKEN=... \
                 (it is only sent to https://huggingface.co and never printed)"
                    .into(),
            ),
        ));
    }
}

pub(super) fn check_expert_tier(profile: &Profile, needs: &Needs, checks: &mut Vec<Check>) {
    let Some(relative) = profile.expert_profile.as_deref() else {
        return;
    };
    let pinned =
        crate::expert_profile::short_digest(crate::expert_profile::expected_digest(profile));
    let path = needs.assets_dir.join(relative).display().to_string();
    checks.extend(expert_tier(needs.expert_profile.as_ref(), &path, &pinned));
}

const WAY_OUT: &str = "run `leleka up` (it installs the pinned table that is embedded in the binary, or downloads it, \
    and checks the digest), or pass --expert-profile-file PATH offline; \
    --no-expert-tier accepts the slower decode";

fn expert_tier(state: Option<&ExpertProfileState>, path: &str, pinned: &str) -> Option<Check> {
    Some(match state? {
        ExpertProfileState::Valid => tier(
            Level::Pass,
            format!("ON: {path} has the pinned sha256 {pinned}"),
            None,
        ),
        ExpertProfileState::Absent => tier_off(
            format!(
                "OFF until installed: {path} is not in the assets directory; \
                 without the ranked table the engine runs without the VRAM expert tier (much slower)"
            ),
            Some(WAY_OUT.into()),
        ),
        ExpertProfileState::WrongDigest => tier_off(
            format!(
                "OFF: {path} does not have the pinned sha256 {pinned}; it will not be used (much slower)"
            ),
            Some(format!("move that file aside, then {WAY_OUT}")),
        ),
        ExpertProfileState::OptedOut => tier_off(
            "OFF: --no-expert-tier was given; decode is much slower than with the ranked table"
                .into(),
            None,
        ),
    })
}

fn tier(level: Level, detail: String, fix: Option<String>) -> Check {
    check("expert-profile", level, "VRAM expert tier", detail, fix)
}

fn tier_off(detail: String, fix: Option<String>) -> Check {
    tier(Level::Warn, detail, fix)
}
