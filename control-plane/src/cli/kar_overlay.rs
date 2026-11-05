//! `model` commands on KAR overlays: prepare, compare and resolve.

use std::path::Path;

use strata_control::{BoxError, kar_overlay, model};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let handled: Result<(), BoxError> = match args {
        [
            model,
            action,
            manifest_spec,
            source_flag,
            source_dir,
            base_flag,
            base_archive,
            candidates_flag,
            candidates_path,
            output_flag,
            destination,
        ] if model == "model"
            && action == "prepare-kar-overlay"
            && source_flag == "--source-dir"
            && base_flag == "--base"
            && candidates_flag == "--candidates"
            && output_flag == "--output" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let result = kar_overlay::prepare(
                &manifest,
                Path::new(source_dir),
                Path::new(base_archive),
                Path::new(candidates_path),
                Path::new(destination),
            )?;
            println!("EXPERIMENTAL KAR precision overlay: {destination}");
            println!(
                "records: {}; bytes: {}",
                result.record_count, result.archive_bytes
            );
            println!("overlay SHA-256: {}", hex::encode(result.archive_sha256));
            println!(
                "maximum selected-record relative L2: {:.8}",
                result.maximum_relative_l2
            );
            println!("provenance: {}", result.provenance_path.display());
            println!("not eligible for serving without model-quality and GPU gates");
            Ok(())
        }
        [
            model,
            action,
            manifest_spec,
            source_flag,
            source_dir,
            base_flag,
            base_archive,
            overlay_flag,
            overlay_archive,
            output_flag,
            report_path,
        ] if model == "model"
            && action == "compare-kar-overlay"
            && source_flag == "--source-dir"
            && base_flag == "--base"
            && overlay_flag == "--overlay"
            && output_flag == "--output" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let comparison = kar_overlay::compare(
                &manifest,
                Path::new(source_dir),
                Path::new(base_archive),
                Path::new(overlay_archive),
            )?;
            kar_overlay::write_comparison(Path::new(report_path), &comparison)?;
            println!("complete selected-tensor L2/L3 comparison: {report_path}");
            println!("records: {}", comparison.records.len());
            println!("not a full-model quality or GPU performance result");
            Ok(())
        }
        [
            model,
            action,
            base_flag,
            base_archive,
            overlay_flag,
            overlay_archive,
        ] if model == "model"
            && action == "resolve-kar-overlay"
            && base_flag == "--base"
            && overlay_flag == "--overlay" =>
        {
            let resolution =
                kar_overlay::resolve_verified(Path::new(base_archive), Path::new(overlay_archive))?;
            println!("{}", serde_json::to_string_pretty(&resolution)?);
            Ok(())
        }
        _ => return Ok(false),
    };
    handled.map(|()| true)
}
