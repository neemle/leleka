//! `model ensure-sharded-*`: build a KAR from a sharded manifest unless it is already there and valid.

use std::path::Path;

use leleka_control_plane::{BoxError, kar, model, model_pipeline};

use super::args::{Outcome, flags, model_action, sharded_source_bytes};
use super::report::print_top_tensor_distortions;

type Preview = leleka_control_plane::prepare_preview::PreviewSummary;

const NOT_ELIGIBLE: &str = "not eligible for serving without a full-model quality gate";

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let Some((action, rest)) = model_action(args) else {
        return Ok(false);
    };
    match ensure_sharded(action, rest).await {
        Some(handled) => handled.map(|()| true),
        None => Ok(false),
    }
}

async fn ensure_sharded(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("ensure-sharded-preview", [spec, sf, dir, of, destination, lf, levels])
            if flags(&[(sf, "--source-dir"), (of, "--output"), (lf, "--levels")]) =>
        {
            Some(ensure_preview(spec, dir, destination, levels).await)
        }
        ("ensure-sharded-streamed", [spec, sf, dir, of, destination, lf, levels])
            if flags(&[(sf, "--source-dir"), (of, "--output"), (lf, "--levels")]) =>
        {
            Some(ensure_streamed(spec, dir, destination, levels).await)
        }
        ("ensure-sharded-streamed", [spec, sf, dir, of, destination, lf, levels, pf, limit])
            if flags(&[
                (sf, "--source-dir"),
                (of, "--output"),
                (lf, "--levels"),
                (pf, "--ple-part-elements"),
            ]) =>
        {
            Some(ensure_streamed_ple(spec, dir, destination, levels, limit).await)
        }
        _ => None,
    }
}

fn print_maximum_relative_l2(result: &Preview) {
    println!(
        "maximum tensor relative L2: {:.8}",
        result.maximum_relative_l2
    );
}

fn print_archive_digest(result: &Preview) {
    println!("archive SHA-256: {}", hex::encode(result.archive_digest));
}

async fn ensure_preview(
    manifest_spec: &str,
    source_dir: &str,
    destination: &str,
    levels: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let outcome = model_pipeline::ensure_sharded_preview(
        &manifest,
        Path::new(source_dir),
        Path::new(destination),
        levels.parse()?,
    )
    .await?;
    match outcome {
        model_pipeline::PreviewOutcome::Created(result) => {
            println!("created and verified experimental KAR-2: {destination}");
            print_archive_digest(&result);
            print_maximum_relative_l2(&result);
        }
        model_pipeline::PreviewOutcome::Reused(summary) => {
            println!("reused verified experimental KAR-2: {destination}");
            println!("tensors: {}", summary.tensor_count);
        }
    }
    println!("{NOT_ELIGIBLE}");
    Ok(())
}

async fn ensure_streamed(
    manifest_spec: &str,
    source_dir: &str,
    destination: &str,
    levels: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let outcome = model_pipeline::ensure_sharded_streamed(
        &manifest,
        Path::new(source_dir),
        Path::new(destination),
        levels.parse()?,
    )
    .await?;
    let source_bytes = sharded_source_bytes(&manifest)?;
    match outcome {
        model_pipeline::PreviewOutcome::Created(result) => {
            print_streamed_created(destination, source_bytes, &result)
        }
        model_pipeline::PreviewOutcome::Reused(summary) => {
            print_streamed_reused(destination, source_bytes, &summary)
        }
    }
    println!("{NOT_ELIGIBLE}");
    Ok(())
}

fn print_streamed_created(destination: &str, source_bytes: u64, result: &Preview) {
    println!("created and verified experimental streamed KAR-2: {destination}");
    println!("archive bytes: {}", result.archive.archive_bytes);
    println!("source GGUF bytes: {source_bytes}");
    println!(
        "archive/source ratio: {:.6}",
        result.archive.archive_bytes as f64 / source_bytes as f64
    );
    println!(
        "accounted bits per weight: {:.6}",
        result.archive.accounted_bpw
    );
    print_archive_digest(result);
    print_maximum_relative_l2(result);
    print_top_tensor_distortions(&result.tensor_distortions);
}

fn print_streamed_reused(destination: &str, source_bytes: u64, summary: &kar::Summary) {
    println!("reused verified experimental streamed KAR-2: {destination}");
    println!("archive bytes: {}", summary.archive_bytes);
    println!("source GGUF bytes: {source_bytes}");
    println!(
        "archive/source ratio: {:.6}",
        summary.archive_bytes as f64 / source_bytes as f64
    );
    println!("accounted bits per weight: {:.6}", summary.accounted_bpw);
    println!("tensors: {}", summary.tensor_count);
}

async fn ensure_streamed_ple(
    manifest_spec: &str,
    source_dir: &str,
    destination: &str,
    levels: &str,
    ple_limit: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let limit: u64 = ple_limit.parse()?;
    let outcome = model_pipeline::ensure_sharded_streamed_ple(
        &manifest,
        Path::new(source_dir),
        Path::new(destination),
        levels.parse()?,
        limit,
    )
    .await?;
    match outcome {
        model_pipeline::PreviewOutcome::Created(result) => print_ple_created(destination, &result),
        model_pipeline::PreviewOutcome::Reused(summary) => print_ple_reused(destination, &summary),
    }
    println!("PLE maximum part elements: {limit}");
    println!("{NOT_ELIGIBLE}");
    Ok(())
}

fn print_ple_created(destination: &str, result: &Preview) {
    println!("created and verified experimental PLE-partitioned KAR-2: {destination}");
    println!("archive bytes: {}", result.archive.archive_bytes);
    print_archive_digest(result);
    print_maximum_relative_l2(result);
    print_top_tensor_distortions(&result.tensor_distortions);
}

fn print_ple_reused(destination: &str, summary: &kar::Summary) {
    println!("reused verified experimental PLE-partitioned KAR-2: {destination}");
    println!("archive bytes: {}", summary.archive_bytes);
    println!("tensors: {}", summary.tensor_count);
}
