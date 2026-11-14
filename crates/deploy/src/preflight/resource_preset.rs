//! The resource preset: its numbers, and its shortfalls and warnings as checks.

use super::{Check, Level, Needs, check, pass};
use crate::resources::ResourcePlan;

pub(super) fn check_resource_preset(needs: &Needs, checks: &mut Vec<Check>) {
    let Some(plan) = &needs.resources else {
        return;
    };
    if plan.problems.is_empty() {
        checks.push(preset_summary(plan));
    }
    for problem in &plan.problems {
        checks.push(check(
            "resources",
            Level::Fail,
            "resource preset",
            problem.clone(),
            Some("rerun with --preset dedicated, or free the resource named above".into()),
        ));
    }
    for warning in &plan.warnings {
        checks.push(check(
            "resources",
            Level::Warn,
            "resource preset",
            warning.clone(),
            None,
        ));
    }
}

fn preset_summary(plan: &ResourcePlan) -> Check {
    let workers = plan
        .cpu_workers
        .map_or("default".to_owned(), |w| w.to_string());
    pass(
        "resources",
        "resource preset",
        format!(
            "{}: {workers} CPU workers, VRAM budget {} MiB",
            plan.preset.as_str(),
            plan.gpu_budget_bytes / (1 << 20)
        ),
    )
}
