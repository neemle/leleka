//! `model ensure-sharded-*`: build a KAR from a sharded manifest unless it is already there and valid.

use std::path::Path;

use strata_control::{BoxError, model, model_pipeline};

use super::report::print_top_tensor_distortions;

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let handled: Result<(), BoxError> = match args {
        [
            model,
            action,
            manifest_spec,
            source_flag,
            source_dir,
            output_flag,
            destination,
            levels_flag,
            levels,
        ] if model == "model"
            && action == "ensure-sharded-preview"
            && source_flag == "--source-dir"
            && output_flag == "--output"
            && levels_flag == "--levels" =>
        {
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
                    println!("archive SHA-256: {}", hex::encode(result.archive_digest));
                    println!(
                        "maximum tensor relative L2: {:.8}",
                        result.maximum_relative_l2
                    );
                }
                model_pipeline::PreviewOutcome::Reused(summary) => {
                    println!("reused verified experimental KAR-2: {destination}");
                    println!("tensors: {}", summary.tensor_count);
                }
            }
            println!("not eligible for serving without a full-model quality gate");
            Ok(())
        }
        [
            model,
            action,
            manifest_spec,
            source_flag,
            source_dir,
            output_flag,
            destination,
            levels_flag,
            levels,
        ] if model == "model"
            && action == "ensure-sharded-streamed"
            && source_flag == "--source-dir"
            && output_flag == "--output"
            && levels_flag == "--levels" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let outcome = model_pipeline::ensure_sharded_streamed(
                &manifest,
                Path::new(source_dir),
                Path::new(destination),
                levels.parse()?,
            )
            .await?;
            let source_bytes = manifest
                .files
                .iter()
                .try_fold(0u64, |sum, file| sum.checked_add(file.size))
                .ok_or("sharded source byte count overflow")?;
            match outcome {
                model_pipeline::PreviewOutcome::Created(result) => {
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
                    println!("archive SHA-256: {}", hex::encode(result.archive_digest));
                    println!(
                        "maximum tensor relative L2: {:.8}",
                        result.maximum_relative_l2
                    );
                    print_top_tensor_distortions(&result.tensor_distortions);
                }
                model_pipeline::PreviewOutcome::Reused(summary) => {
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
            }
            println!("not eligible for serving without a full-model quality gate");
            Ok(())
        }
        [
            model,
            action,
            manifest_spec,
            source_flag,
            source_dir,
            output_flag,
            destination,
            levels_flag,
            levels,
            ple_flag,
            ple_limit,
        ] if model == "model"
            && action == "ensure-sharded-streamed"
            && source_flag == "--source-dir"
            && output_flag == "--output"
            && levels_flag == "--levels"
            && ple_flag == "--ple-part-elements" =>
        {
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
                model_pipeline::PreviewOutcome::Created(result) => {
                    println!(
                        "created and verified experimental PLE-partitioned KAR-2: {destination}"
                    );
                    println!("archive bytes: {}", result.archive.archive_bytes);
                    println!("archive SHA-256: {}", hex::encode(result.archive_digest));
                    println!(
                        "maximum tensor relative L2: {:.8}",
                        result.maximum_relative_l2
                    );
                    print_top_tensor_distortions(&result.tensor_distortions);
                }
                model_pipeline::PreviewOutcome::Reused(summary) => {
                    println!("reused verified experimental PLE-partitioned KAR-2: {destination}");
                    println!("archive bytes: {}", summary.archive_bytes);
                    println!("tensors: {}", summary.tensor_count);
                }
            }
            println!("PLE maximum part elements: {limit}");
            println!("not eligible for serving without a full-model quality gate");
            Ok(())
        }
        _ => return Ok(false),
    };
    handled.map(|()| true)
}
