//! `model` commands on KAR overlays: prepare, compare and resolve.

use std::path::Path;

use leleka_control_plane::{BoxError, kar_overlay, model};

use super::args::{Outcome, flags, model_action};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let Some((action, rest)) = model_action(args) else {
        return Ok(false);
    };
    match overlay_commands(action, rest).await {
        Some(handled) => handled.map(|()| true),
        None => Ok(false),
    }
}

async fn overlay_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("prepare-kar-overlay", [spec, sf, dir, bf, base, cf, candidates, of, destination])
            if flags(&[
                (sf, "--source-dir"),
                (bf, "--base"),
                (cf, "--candidates"),
                (of, "--output"),
            ]) =>
        {
            Some(prepare(spec, dir, base, candidates, destination).await)
        }
        ("compare-kar-overlay", [spec, sf, dir, bf, base, of, overlay, outf, report_path])
            if flags(&[
                (sf, "--source-dir"),
                (bf, "--base"),
                (of, "--overlay"),
                (outf, "--output"),
            ]) =>
        {
            Some(compare(spec, dir, base, overlay, report_path).await)
        }
        ("resolve-kar-overlay", [bf, base, of, overlay])
            if flags(&[(bf, "--base"), (of, "--overlay")]) =>
        {
            Some(resolve(base, overlay))
        }
        _ => None,
    }
}

async fn prepare(
    manifest_spec: &str,
    source_dir: &str,
    base_archive: &str,
    candidates_path: &str,
    destination: &str,
) -> Result<(), BoxError> {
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

async fn compare(
    manifest_spec: &str,
    source_dir: &str,
    base_archive: &str,
    overlay_archive: &str,
    report_path: &str,
) -> Result<(), BoxError> {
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

fn resolve(base_archive: &str, overlay_archive: &str) -> Result<(), BoxError> {
    let resolution =
        kar_overlay::resolve_verified(Path::new(base_archive), Path::new(overlay_archive))?;
    println!("{}", serde_json::to_string_pretty(&resolution)?);
    Ok(())
}
