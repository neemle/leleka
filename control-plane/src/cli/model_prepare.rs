//! `model prepare-*`: build a KAR preview from a GGUF or a sharded manifest.

use std::path::Path;

use strata_control::{BoxError, model, prepare_preview};

use super::report::print_top_tensor_distortions;

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let handled: Result<(), BoxError> = match args {
        [
            model,
            action,
            source,
            output_flag,
            destination,
            levels_flag,
            levels,
        ] if model == "model"
            && action == "prepare-f32-preview"
            && output_flag == "--output"
            && levels_flag == "--levels" =>
        {
            let result = prepare_preview::prepare_f32(
                Path::new(source),
                Path::new(destination),
                levels.parse()?,
            )?;
            println!("EXPERIMENTAL F32 preview KAR-2: {destination}");
            println!("tensors: {}", result.archive.tensor_count);
            println!(
                "source SHA-256: {}",
                hex::encode(result.archive.source_digest)
            );
            println!("archive SHA-256: {}", hex::encode(result.archive_digest));
            println!(
                "maximum tensor relative L2: {:.8}",
                result.maximum_relative_l2
            );
            println!("not eligible for serving without a full-model quality gate");
            Ok(())
        }
        [
            model,
            action,
            source,
            output_flag,
            destination,
            levels_flag,
            levels,
        ] if model == "model"
            && action == "prepare-iq3-preview"
            && output_flag == "--output"
            && levels_flag == "--levels" =>
        {
            let result = prepare_preview::prepare_iq3(
                Path::new(source),
                Path::new(destination),
                levels.parse()?,
            )?;
            println!("EXPERIMENTAL IQ3_S-derived F32 KAR-2: {destination}");
            println!("tensors: {}", result.archive.tensor_count);
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(result.archive.source_digest)
            );
            println!("archive SHA-256: {}", hex::encode(result.archive_digest));
            println!("provenance: {}", result.provenance_path.unwrap().display());
            println!(
                "maximum tensor relative L2: {:.8}",
                result.maximum_relative_l2
            );
            println!("not eligible for serving without a full-model quality gate");
            Ok(())
        }
        [
            model,
            action,
            source,
            output_flag,
            destination,
            levels_flag,
            levels,
        ] if model == "model"
            && action == "prepare-mixed-preview"
            && output_flag == "--output"
            && levels_flag == "--levels" =>
        {
            let result = prepare_preview::prepare_mixed(
                Path::new(source),
                Path::new(destination),
                levels.parse()?,
            )?;
            println!("EXPERIMENTAL mixed GGUF-derived F32 KAR-2: {destination}");
            println!("tensors: {}", result.archive.tensor_count);
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(result.archive.source_digest)
            );
            println!("archive SHA-256: {}", hex::encode(result.archive_digest));
            println!("provenance: {}", result.provenance_path.unwrap().display());
            println!(
                "maximum tensor relative L2: {:.8}",
                result.maximum_relative_l2
            );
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
            && action == "prepare-sharded-preview"
            && source_flag == "--source-dir"
            && output_flag == "--output"
            && levels_flag == "--levels" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let result = prepare_preview::prepare_sharded(
                &manifest,
                Path::new(source_dir),
                Path::new(destination),
                levels.parse()?,
            )?;
            println!("EXPERIMENTAL sharded GGUF-derived F32 KAR-2: {destination}");
            println!("tensors: {}", result.archive.tensor_count);
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(result.archive.source_digest)
            );
            println!("archive SHA-256: {}", hex::encode(result.archive_digest));
            println!("provenance: {}", result.provenance_path.unwrap().display());
            println!(
                "maximum tensor relative L2: {:.8}",
                result.maximum_relative_l2
            );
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
            && action == "prepare-sharded-streamed"
            && source_flag == "--source-dir"
            && output_flag == "--output"
            && levels_flag == "--levels" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let result = prepare_preview::prepare_sharded_streamed(
                &manifest,
                Path::new(source_dir),
                Path::new(destination),
                levels.parse()?,
            )?;
            let source_bytes = manifest
                .files
                .iter()
                .try_fold(0u64, |sum, file| sum.checked_add(file.size))
                .ok_or("sharded source byte count overflow")?;
            println!("EXPERIMENTAL streamed sharded GGUF-derived F32 KAR-2: {destination}");
            println!("tensors: {}", result.archive.tensor_count);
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
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(result.archive.source_digest)
            );
            println!("archive SHA-256: {}", hex::encode(result.archive_digest));
            println!("provenance: {}", result.provenance_path.unwrap().display());
            println!(
                "maximum tensor relative L2: {:.8}",
                result.maximum_relative_l2
            );
            print_top_tensor_distortions(&result.tensor_distortions);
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
            && action == "prepare-sharded-streamed"
            && source_flag == "--source-dir"
            && output_flag == "--output"
            && levels_flag == "--levels"
            && ple_flag == "--ple-part-elements" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let limit: u64 = ple_limit.parse()?;
            let result = prepare_preview::prepare_sharded_streamed_ple(
                &manifest,
                Path::new(source_dir),
                Path::new(destination),
                levels.parse()?,
                limit,
            )?;
            println!("EXPERIMENTAL PLE-partitioned KAR-2: {destination}");
            println!("tensors: {}", result.archive.tensor_count);
            println!("archive bytes: {}", result.archive.archive_bytes);
            println!("archive SHA-256: {}", hex::encode(result.archive_digest));
            println!("PLE maximum part elements: {limit}");
            println!(
                "maximum tensor relative L2: {:.8}",
                result.maximum_relative_l2
            );
            print_top_tensor_distortions(&result.tensor_distortions);
            println!("not eligible for serving without a full-model quality gate");
            Ok(())
        }
        _ => return Ok(false),
    };
    handled.map(|()| true)
}
