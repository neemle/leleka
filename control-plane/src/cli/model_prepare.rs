//! `model prepare-*`: build a KAR preview from a GGUF or a sharded manifest.

use std::path::Path;

use leleka_control_plane::{BoxError, model, prepare_preview};

use super::args::{Outcome, flags, model_action, sharded_source_bytes};
use super::report::print_top_tensor_distortions;

type Preview = prepare_preview::PreviewSummary;

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let Some((action, rest)) = model_action(args) else {
        return Ok(false);
    };
    if let Some(handled) = prepare_single(action, rest) {
        return handled.map(|()| true);
    }
    if let Some(handled) = prepare_sharded(action, rest).await {
        return handled.map(|()| true);
    }
    Ok(false)
}

fn print_header(header: &str, destination: &str, result: &Preview) {
    println!("{header}: {destination}");
    println!("tensors: {}", result.archive.tensor_count);
}

fn print_archive_digest(result: &Preview) {
    println!("archive SHA-256: {}", hex::encode(result.archive_digest));
}

fn print_derived_digest(result: &Preview) {
    println!(
        "derived F32 SHA-256: {}",
        hex::encode(result.archive.source_digest)
    );
}

fn print_provenance(result: &Preview) {
    println!(
        "provenance: {}",
        result.provenance_path.as_ref().unwrap().display()
    );
}

fn print_maximum_relative_l2(result: &Preview) {
    println!(
        "maximum tensor relative L2: {:.8}",
        result.maximum_relative_l2
    );
}

const NOT_ELIGIBLE: &str = "not eligible for serving without a full-model quality gate";

fn prepare_single(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("prepare-f32-preview", [source, of, destination, lf, levels])
            if flags(&[(of, "--output"), (lf, "--levels")]) =>
        {
            Some(prepare_f32(source, destination, levels))
        }
        ("prepare-iq3-preview", [source, of, destination, lf, levels])
            if flags(&[(of, "--output"), (lf, "--levels")]) =>
        {
            Some(prepare_iq3(source, destination, levels))
        }
        ("prepare-mixed-preview", [source, of, destination, lf, levels])
            if flags(&[(of, "--output"), (lf, "--levels")]) =>
        {
            Some(prepare_mixed(source, destination, levels))
        }
        _ => None,
    }
}

fn prepare_f32(source: &str, destination: &str, levels: &str) -> Result<(), BoxError> {
    let result =
        prepare_preview::prepare_f32(Path::new(source), Path::new(destination), levels.parse()?)?;
    print_header("EXPERIMENTAL F32 preview KAR-2", destination, &result);
    println!(
        "source SHA-256: {}",
        hex::encode(result.archive.source_digest)
    );
    print_archive_digest(&result);
    print_maximum_relative_l2(&result);
    println!("{NOT_ELIGIBLE}");
    Ok(())
}

/// The summary lines of a preview that records its provenance.
fn print_derived_preview(header: &str, destination: &str, result: &Preview) {
    print_header(header, destination, result);
    print_derived_digest(result);
    print_archive_digest(result);
    print_provenance(result);
    print_maximum_relative_l2(result);
    println!("{NOT_ELIGIBLE}");
}

fn prepare_iq3(source: &str, destination: &str, levels: &str) -> Result<(), BoxError> {
    let result =
        prepare_preview::prepare_iq3(Path::new(source), Path::new(destination), levels.parse()?)?;
    print_derived_preview("EXPERIMENTAL IQ3_S-derived F32 KAR-2", destination, &result);
    Ok(())
}

fn prepare_mixed(source: &str, destination: &str, levels: &str) -> Result<(), BoxError> {
    let result =
        prepare_preview::prepare_mixed(Path::new(source), Path::new(destination), levels.parse()?)?;
    print_derived_preview(
        "EXPERIMENTAL mixed GGUF-derived F32 KAR-2",
        destination,
        &result,
    );
    Ok(())
}

async fn prepare_sharded(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("prepare-sharded-preview", [spec, sf, dir, of, destination, lf, levels])
            if flags(&[(sf, "--source-dir"), (of, "--output"), (lf, "--levels")]) =>
        {
            Some(prepare_sharded_preview(spec, dir, destination, levels).await)
        }
        ("prepare-sharded-streamed", [spec, sf, dir, of, destination, lf, levels])
            if flags(&[(sf, "--source-dir"), (of, "--output"), (lf, "--levels")]) =>
        {
            Some(prepare_sharded_streamed(spec, dir, destination, levels).await)
        }
        ("prepare-sharded-streamed", [spec, sf, dir, of, destination, lf, levels, pf, limit])
            if flags(&[
                (sf, "--source-dir"),
                (of, "--output"),
                (lf, "--levels"),
                (pf, "--ple-part-elements"),
            ]) =>
        {
            Some(prepare_sharded_streamed_ple(spec, dir, destination, levels, limit).await)
        }
        _ => None,
    }
}

async fn prepare_sharded_preview(
    manifest_spec: &str,
    source_dir: &str,
    destination: &str,
    levels: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let result = prepare_preview::prepare_sharded(
        &manifest,
        Path::new(source_dir),
        Path::new(destination),
        levels.parse()?,
    )?;
    print_derived_preview(
        "EXPERIMENTAL sharded GGUF-derived F32 KAR-2",
        destination,
        &result,
    );
    Ok(())
}

async fn prepare_sharded_streamed(
    manifest_spec: &str,
    source_dir: &str,
    destination: &str,
    levels: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let result = prepare_preview::prepare_sharded_streamed(
        &manifest,
        Path::new(source_dir),
        Path::new(destination),
        levels.parse()?,
    )?;
    let source_bytes = sharded_source_bytes(&manifest)?;
    print_header(
        "EXPERIMENTAL streamed sharded GGUF-derived F32 KAR-2",
        destination,
        &result,
    );
    print_streamed_sizes(&result, source_bytes);
    print_derived_digest(&result);
    print_archive_digest(&result);
    print_provenance(&result);
    print_maximum_relative_l2(&result);
    print_top_tensor_distortions(&result.tensor_distortions);
    println!("{NOT_ELIGIBLE}");
    Ok(())
}

fn print_streamed_sizes(result: &Preview, source_bytes: u64) {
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
}

async fn prepare_sharded_streamed_ple(
    manifest_spec: &str,
    source_dir: &str,
    destination: &str,
    levels: &str,
    ple_limit: &str,
) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest_spec).await?;
    let limit: u64 = ple_limit.parse()?;
    let result = prepare_preview::prepare_sharded_streamed_ple(
        &manifest,
        Path::new(source_dir),
        Path::new(destination),
        levels.parse()?,
        limit,
    )?;
    print_header("EXPERIMENTAL PLE-partitioned KAR-2", destination, &result);
    println!("archive bytes: {}", result.archive.archive_bytes);
    print_archive_digest(&result);
    println!("PLE maximum part elements: {limit}");
    print_maximum_relative_l2(&result);
    print_top_tensor_distortions(&result.tensor_distortions);
    println!("{NOT_ELIGIBLE}");
    Ok(())
}
