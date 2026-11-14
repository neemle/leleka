//! `model` commands that verify KAR files against their sources and analyze sharded KARs.

use std::path::Path;

use leleka_control_plane::{BoxError, kar, kar_quality, model, prepare_preview};

use super::args::{Outcome, flags, model_action};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let Some((action, rest)) = model_action(args) else {
        return Ok(false);
    };
    if let Some(handled) = verify_single(action, rest).await {
        return handled.map(|()| true);
    }
    if let Some(handled) = verify_sharded(action, rest).await {
        return handled.map(|()| true);
    }
    if let Some(handled) = analyze_sharded(action, rest).await {
        return handled.map(|()| true);
    }
    Ok(false)
}

/// The summary lines shared by the preview verifications.
fn print_preview_summary(kind: &str, archive: &str, summary: &kar::Summary) {
    println!("verified {kind}: {archive}");
    println!("tensors: {}", summary.tensor_count);
    println!(
        "derived F32 SHA-256: {}",
        hex::encode(summary.source_digest)
    );
}

fn print_preview_tail(identity: &str) {
    println!("{identity}, provenance, KAR source records, and payload CRCs match");
    println!("not a model quality or GPU execution result");
}

async fn verify_single(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("verify-kar", [path]) => Some(verify_kar(path)),
        ("verify-kar", [path, mf, spec, sf, dir])
            if flags(&[(mf, "--manifest"), (sf, "--source-dir")]) =>
        {
            Some(verify_kar_with_sources(path, spec, dir).await)
        }
        ("verify-iq3-preview", [archive, sf, source]) if flags(&[(sf, "--source")]) => {
            Some(verify_iq3_preview(archive, source))
        }
        ("verify-mixed-preview", [archive, sf, source]) if flags(&[(sf, "--source")]) => {
            Some(verify_mixed_preview(archive, source))
        }
        _ => None,
    }
}

fn verify_kar(path: &str) -> Result<(), BoxError> {
    let summary = kar::verify(Path::new(path))?;
    println!(
        "verified KAR-2 metadata and {} payload CRCs",
        summary.tensor_count
    );
    println!("source SHA-256: {}", hex::encode(summary.source_digest));
    println!("source files not checked; use --manifest SPEC --source-dir DIR");
    Ok(())
}

async fn verify_kar_with_sources(
    path: &str,
    manifest_spec: &str,
    source_dir: &str,
) -> Result<(), BoxError> {
    let summary = kar::verify(Path::new(path))?;
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    kar::verify_source_files(&summary, &manifest, Path::new(source_dir))?;
    println!(
        "verified KAR-2 metadata, {} payload CRCs, and source identity",
        summary.tensor_count
    );
    Ok(())
}

fn verify_iq3_preview(archive: &str, source: &str) -> Result<(), BoxError> {
    let summary = prepare_preview::verify_iq3(Path::new(source), Path::new(archive))?;
    print_preview_summary("IQ3 preview", archive, &summary);
    print_preview_tail("original GGUF");
    Ok(())
}

fn verify_mixed_preview(archive: &str, source: &str) -> Result<(), BoxError> {
    let summary = prepare_preview::verify_mixed(Path::new(source), Path::new(archive))?;
    print_preview_summary("mixed preview", archive, &summary);
    print_preview_tail("original GGUF");
    Ok(())
}

async fn verify_sharded(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("verify-sharded-preview", [archive, mf, spec, sf, dir])
            if flags(&[(mf, "--manifest"), (sf, "--source-dir")]) =>
        {
            Some(verify_sharded_preview(archive, spec, dir).await)
        }
        ("verify-sharded-streamed", [archive, mf, spec, sf, dir, lf, levels])
            if flags(&[(mf, "--manifest"), (sf, "--source-dir"), (lf, "--levels")]) =>
        {
            Some(verify_sharded_streamed(archive, spec, dir, levels).await)
        }
        ("verify-sharded-streamed", [archive, mf, spec, sf, dir, lf, levels, pf, limit])
            if flags(&[
                (mf, "--manifest"),
                (sf, "--source-dir"),
                (lf, "--levels"),
                (pf, "--ple-part-elements"),
            ]) =>
        {
            Some(verify_sharded_streamed_ple(archive, spec, dir, levels, limit).await)
        }
        _ => None,
    }
}

async fn verify_sharded_preview(
    archive: &str,
    manifest_spec: &str,
    source_dir: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let summary =
        prepare_preview::verify_sharded(&manifest, Path::new(source_dir), Path::new(archive))?;
    print_preview_summary("sharded preview", archive, &summary);
    print_preview_tail("manifest shards");
    Ok(())
}

async fn verify_sharded_streamed(
    archive: &str,
    manifest_spec: &str,
    source_dir: &str,
    levels: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let levels = levels.parse()?;
    let summary = prepare_preview::verify_sharded_streamed(
        &manifest,
        Path::new(source_dir),
        Path::new(archive),
        levels,
    )?;
    print_preview_summary("experimental streamed sharded KAR-2", archive, &summary);
    print_preview_tail("manifest shards");
    Ok(())
}

async fn verify_sharded_streamed_ple(
    archive: &str,
    manifest_spec: &str,
    source_dir: &str,
    levels: &str,
    ple_limit: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let limit: u64 = ple_limit.parse()?;
    let summary = prepare_preview::verify_sharded_streamed_ple(
        &manifest,
        Path::new(source_dir),
        Path::new(archive),
        levels.parse()?,
        limit,
    )?;
    print_preview_summary("experimental PLE-partitioned KAR-2", archive, &summary);
    println!("PLE maximum part elements: {limit}");
    print_preview_tail("manifest shards");
    Ok(())
}

async fn analyze_sharded(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("analyze-sharded-kar", [archive, mf, spec, sf, dir, lf, levels, of, report_path])
            if flags(&[
                (mf, "--manifest"),
                (sf, "--source-dir"),
                (lf, "--levels"),
                (of, "--output"),
            ]) =>
        {
            Some(analyze_sharded_kar(archive, spec, dir, levels, report_path).await)
        }
        ("analyze-sharded-kar", [archive, mf, spec, sf, dir, lf, levels, of, report_path, af])
            if flags(&[
                (mf, "--manifest"),
                (sf, "--source-dir"),
                (lf, "--levels"),
                (of, "--output"),
                (af, "--assume-verified"),
            ]) =>
        {
            Some(analyze_previously_verified(archive, spec, dir, levels, report_path).await)
        }
        _ => None,
    }
}

async fn analyze_sharded_kar(
    archive: &str,
    manifest_spec: &str,
    source_dir: &str,
    levels: &str,
    report_path: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let report = kar_quality::analyze(
        &manifest,
        Path::new(source_dir),
        Path::new(archive),
        levels.parse()?,
    )?;
    kar_quality::write_report(Path::new(report_path), &report)?;
    println!("sampled KAR reconstruction report: {report_path}");
    println!("records: {}", report.records.len());
    println!("archive SHA-256: {}", report.archive_sha256);
    println!("samples are not a full-tensor or model-quality gate");
    Ok(())
}

async fn analyze_previously_verified(
    archive: &str,
    manifest_spec: &str,
    source_dir: &str,
    levels: &str,
    report_path: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let report = kar_quality::analyze_previously_verified(
        &manifest,
        Path::new(source_dir),
        Path::new(archive),
        levels.parse()?,
    )?;
    kar_quality::write_report(Path::new(report_path), &report)?;
    println!("sampled KAR reconstruction report: {report_path}");
    println!("records: {}", report.records.len());
    println!(
        "archive SHA-256 from previously verified provenance: {}",
        report.archive_sha256
    );
    println!("full archive and source hashes were not recomputed in this run");
    println!("samples are not a full-tensor or model-quality gate");
    Ok(())
}
