//! `model` commands that read a KAR file: row checksums, inspection and memory plans.

use std::path::Path;

use leleka_control_plane::{BoxError, kar, kar_memory};

use super::args::{Outcome, flags, model_action};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let Some((action, rest)) = model_action(args) else {
        return Ok(false);
    };
    if let Some(handled) = kar_commands(action, rest) {
        return handled.map(|()| true);
    }
    match plan_commands(action, rest) {
        Some(handled) => handled.map(|()| true),
        None => Ok(false),
    }
}

fn kar_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("checksum-kar-preview", [path, tensor, level]) => {
            Some(checksum_preview(path, tensor, level))
        }
        ("checksum-kar-row", [path, tensor, level, row_flag, row_id])
            if flags(&[(row_flag, "--row")]) =>
        {
            Some(checksum_row(path, tensor, level, row_id))
        }
        ("inspect-kar", [path]) => Some(inspect(path)),
        _ => None,
    }
}

fn plan_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("plan-kar-memory", [path, level_flag, level, budget_flag, budget])
            if flags(&[(level_flag, "--level"), (budget_flag, "--budget-mib")]) =>
        {
            Some(plan_memory(path, level, budget))
        }
        ("plan-kar-overlay-memory", _) => overlay_memory_command(rest),
        _ => None,
    }
}

fn overlay_memory_command(rest: &[String]) -> Outcome {
    let [
        bf,
        base,
        of,
        overlay,
        blf,
        base_level,
        olf,
        overlay_level,
        budget_flag,
        budget,
    ] = rest
    else {
        return None;
    };
    let named = [
        (bf, "--base"),
        (of, "--overlay"),
        (blf, "--base-level"),
        (olf, "--overlay-level"),
        (budget_flag, "--budget-mib"),
    ];
    flags(&named).then(|| plan_overlay_memory(base, overlay, base_level, overlay_level, budget))
}

fn print_checksum(values: &[f32]) {
    println!("output_fnv1a64={:x}", kar::f32_fnv1a64(values));
    println!("first={} last={}", values[0], values[values.len() - 1]);
}

fn checksum_preview(path: &str, tensor: &str, level: &str) -> Result<(), BoxError> {
    let values = kar::decode_preview_tensor(Path::new(path), tensor, level.parse()?)?;
    println!("tensor={tensor} elements={} level={level}", values.len());
    print_checksum(&values);
    Ok(())
}

fn checksum_row(path: &str, tensor: &str, level: &str, row_id: &str) -> Result<(), BoxError> {
    let row_id: u32 = row_id.parse()?;
    let values = kar::decode_tensor_row(Path::new(path), tensor, level.parse()?, row_id)?;
    println!(
        "tensor={tensor} row_id={row_id} elements={} level={level}",
        values.len()
    );
    print_checksum(&values);
    Ok(())
}

fn inspect(path: &str) -> Result<(), BoxError> {
    let summary = kar::inspect(Path::new(path))?;
    println!("KAR-2: {path}");
    println!("size: {} bytes", summary.archive_bytes);
    println!(
        "tensors: {}; elements: {}",
        summary.tensor_count, summary.total_elements
    );
    println!("source elements: {}", summary.source_total_elements);
    println!("accounted bpw: {}", summary.accounted_bpw);
    println!("source SHA-256: {}", hex::encode(summary.source_digest));
    println!("source bytes: {}", summary.source_bytes);
    println!("bounded metadata checks passed; payload CRCs and padding not checked");
    Ok(())
}

/// The GPU budget in bytes from its `--budget-mib` text.
fn budget_bytes(budget: &str) -> Result<u64, BoxError> {
    let budget_mib: u64 = budget.parse()?;
    Ok(budget_mib
        .checked_mul(1 << 20)
        .ok_or("GPU budget overflow")?)
}

fn plan_memory(path: &str, level: &str, budget: &str) -> Result<(), BoxError> {
    let budget_bytes = budget_bytes(budget)?;
    let report = kar_memory::plan(Path::new(path), level.parse()?, budget_bytes)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn plan_overlay_memory(
    base: &str,
    overlay: &str,
    base_level: &str,
    overlay_level: &str,
    budget: &str,
) -> Result<(), BoxError> {
    let budget_bytes = budget_bytes(budget)?;
    let report = kar_memory::plan_selected(
        Path::new(base),
        Path::new(overlay),
        base_level.parse()?,
        overlay_level.parse()?,
        budget_bytes,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
