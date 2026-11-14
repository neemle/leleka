//! The ordered install plan: every step the `up` command may run, with its state.

use super::{
    Context, FsState, Paths, Step, StepState, binaries_step, config_step, cublas_step, expert_profile_step, kar_state,
    kar_step, layout_step, model_step, mtp_pack_step, preflight_step, ready_step, secrets_step, service_steps,
    tokenizer_step, trusts_archive,
};

pub fn plan_steps(ctx: &Context, fs: &FsState) -> Vec<Step> {
    let mut steps = vec![
        preflight_step(ctx),
        layout_step(ctx, fs),
        binaries_step(ctx, fs),
        expert_profile_step(ctx),
        cublas_step(ctx, fs),
        secrets_step(ctx, fs),
    ];
    let trusted = trusts_archive(ctx, fs);
    let kar_state = kar_state(ctx, fs, trusted);
    let kar_runs_tool = matches!(kar_state, StepState::Todo(_)) && !trusted;
    steps.push(model_step(ctx, fs, kar_runs_tool));
    steps.push(kar_step(ctx, kar_state));
    steps.push(mtp_pack_step(ctx, fs));
    steps.push(tokenizer_step(ctx, fs));
    steps.push(config_step(ctx, fs));
    steps.extend(service_steps(ctx, fs));
    steps.push(ready_step(ctx, fs));
    steps
}

/// Both shards exist with their pinned sizes.
pub(super) fn windows_shards_present(paths: &Paths) -> bool {
    crate::profile::SHARD_BYTES
        .iter()
        .enumerate()
        .all(|(index, expected)| {
            std::fs::metadata(paths.shard(index)).is_ok_and(|m| m.len() == *expected)
        })
}

pub(super) fn gib_text(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}
