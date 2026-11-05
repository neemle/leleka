//! `model` commands that read a KAR file: row checksums, inspection and memory plans.

use std::path::Path;

use strata_control::{BoxError, kar, kar_memory};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let handled: Result<(), BoxError> = match args {
        [model, action, path, tensor, level]
            if model == "model" && action == "checksum-kar-preview" =>
        {
            let values = kar::decode_preview_tensor(Path::new(path), tensor, level.parse()?)?;
            println!("tensor={tensor} elements={} level={level}", values.len());
            println!("output_fnv1a64={:x}", kar::f32_fnv1a64(&values));
            println!("first={} last={}", values[0], values[values.len() - 1]);
            Ok(())
        }
        [model, action, path, tensor, level, row_flag, row_id]
            if model == "model" && action == "checksum-kar-row" && row_flag == "--row" =>
        {
            let row_id: u32 = row_id.parse()?;
            let values = kar::decode_tensor_row(Path::new(path), tensor, level.parse()?, row_id)?;
            println!(
                "tensor={tensor} row_id={row_id} elements={} level={level}",
                values.len()
            );
            println!("output_fnv1a64={:x}", kar::f32_fnv1a64(&values));
            println!("first={} last={}", values[0], values[values.len() - 1]);
            Ok(())
        }
        [model, action, path] if model == "model" && action == "inspect-kar" => {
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
        [model, action, path, level_flag, level, budget_flag, budget]
            if model == "model"
                && action == "plan-kar-memory"
                && level_flag == "--level"
                && budget_flag == "--budget-mib" =>
        {
            let budget_mib: u64 = budget.parse()?;
            let budget_bytes = budget_mib
                .checked_mul(1 << 20)
                .ok_or("GPU budget overflow")?;
            let report = kar_memory::plan(Path::new(path), level.parse()?, budget_bytes)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        [
            model,
            action,
            base_flag,
            base,
            overlay_flag,
            overlay,
            base_level_flag,
            base_level,
            overlay_level_flag,
            overlay_level,
            budget_flag,
            budget,
        ] if model == "model"
            && action == "plan-kar-overlay-memory"
            && base_flag == "--base"
            && overlay_flag == "--overlay"
            && base_level_flag == "--base-level"
            && overlay_level_flag == "--overlay-level"
            && budget_flag == "--budget-mib" =>
        {
            let budget_mib: u64 = budget.parse()?;
            let budget_bytes = budget_mib
                .checked_mul(1 << 20)
                .ok_or("GPU budget overflow")?;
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
        _ => return Ok(false),
    };
    handled.map(|()| true)
}
