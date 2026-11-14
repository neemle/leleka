//! The `expert-profile` step: the ranked VRAM expert tier's table is fetched (or installed from
//! `--expert-profile-file`) and verified before any large download, so that a failure costs seconds and the
//! configuration is never written without it.

use super::{Context, ExpertProfileState, Step, StepState, step};
use crate::expert_profile::{
    PINNED_BYTES, PINNED_SHA256, SOURCES, embedded_for, expected_digest, short_digest,
};
use std::path::Path;

const ID: &str = "expert-profile";
const TITLE: &str = "ranked VRAM expert profile (data/expert-profile.bin)";
const FLAG_HINT: &str = "pass --expert-profile-file PATH (a copy of the upstream data/expert-profile.bin) \
                         or --no-expert-tier";

pub(super) fn expert_profile_step(ctx: &Context) -> Step {
    let Ok(profile) = &ctx.profile else {
        return step(ID, TITLE, StepState::Skip("no profile".into()), vec![]);
    };
    let Some(relative) = &profile.expert_profile else {
        let why = format!("profile {} has no VRAM expert tier", profile.name);
        return step(ID, TITLE, StepState::Skip(why), vec![]);
    };
    let dest = ctx.opts.dirs.assets.join(relative);
    let expected = expected_digest(profile);
    let embedded = embedded_for(expected);
    let state = tier_state(ctx, &dest, expected, embedded);
    step(
        ID,
        TITLE,
        state,
        vec![install_command(&dest, expected, embedded.is_some())],
    )
}

fn tier_state(ctx: &Context, dest: &Path, expected: &str, embedded: Option<&[u8]>) -> StepState {
    let shown = short_digest(expected);
    match &ctx.needs.expert_profile {
        Some(ExpertProfileState::OptedOut) => StepState::Skip(
            "--no-expert-tier: the VRAM expert tier is OFF (explicit opt-out; decode is much slower)".into(),
        ),
        Some(ExpertProfileState::Valid) => {
            StepState::Done(format!("{} has sha256 {shown}, tier ON", dest.display()))
        }
        Some(other) => {
            let wrong = *other == ExpertProfileState::WrongDigest;
            missing_table_state(ctx, dest, (expected, &shown), embedded, wrong)
        }
        None => StepState::Skip("no expert profile".into()),
    }
}

/// The table is absent or has the wrong digest; `digests` is the expected digest and its short form.
fn missing_table_state(
    ctx: &Context,
    dest: &Path,
    digests: (&str, &str),
    embedded: Option<&[u8]>,
    wrong: bool,
) -> StepState {
    let opts = &ctx.opts;
    let (expected, shown) = digests;
    if let Some(file) = &opts.expert_profile_file {
        let aside = if wrong {
            "; the file in the way is moved aside, not deleted"
        } else {
            ""
        };
        StepState::Todo(format!(
            "install {} (sha256 checked){aside}",
            file.display()
        ))
    } else if wrong {
        wrong_digest_state(dest, shown)
    } else if let Some(bytes) = embedded {
        StepState::Todo(format!(
            "install the {}-byte table embedded in this binary (sha256 {shown} checked; no network needed)",
            bytes.len()
        ))
    } else {
        download_state(ctx, dest, expected, shown)
    }
}

fn wrong_digest_state(dest: &Path, shown: &str) -> StepState {
    StepState::Blocked(format!(
        "{} does not have the expected sha256 {shown} and is not used. Move it aside and rerun \
         (`up` then installs the pinned table), or {FLAG_HINT}. A table of your own needs a profile with \
         its own expert_profile_sha256 and a quality gate",
        dest.display()
    ))
}

/// No file and no embedded table: what is left is a download, if one is possible.
fn download_state(ctx: &Context, dest: &Path, expected: &str, shown: &str) -> StepState {
    let path = dest.display();
    if !ctx.opts.fetch {
        StepState::Blocked(format!(
            "{path} is missing and --no-fetch was given; {FLAG_HINT}"
        ))
    } else if expected != PINNED_SHA256 {
        StepState::Blocked(format!(
            "{path} is missing and this profile pins another digest ({shown}), which has no download source; \
             copy the file there or {FLAG_HINT}"
        ))
    } else if ctx.facts.os != "windows" && !ctx.facts.tool("curl") && !ctx.facts.tool("wget") {
        StepState::Blocked(format!(
            "{path} is missing and neither curl nor wget is installed (apt install curl); {FLAG_HINT}"
        ))
    } else {
        StepState::Todo(format!(
            "download the {PINNED_BYTES}-byte table from the pinned upstream commit and check sha256 {shown}"
        ))
    }
}

fn install_command(dest: &Path, expected: &str, embedded: bool) -> String {
    if embedded {
        format!(
            "write {0}.part from the embedded table, check sha256 {1}, rename to {0}",
            dest.display(),
            expected
        )
    } else {
        format!(
            "curl -fsSL --proto =https -o {}.part {}  (sha256 {})",
            dest.display(),
            SOURCES[0],
            expected
        )
    }
}
