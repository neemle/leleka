//! `model` commands that verify KAR files against their sources and analyze sharded KARs.

use std::path::Path;

use strata_control::{BoxError, kar, kar_quality, model, prepare_preview};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let handled: Result<(), BoxError> = match args {
        [model, action, path] if model == "model" && action == "verify-kar" => {
            let summary = kar::verify(Path::new(path))?;
            println!(
                "verified KAR-2 metadata and {} payload CRCs",
                summary.tensor_count
            );
            println!("source SHA-256: {}", hex::encode(summary.source_digest));
            println!("source files not checked; use --manifest SPEC --source-dir DIR");
            Ok(())
        }
        [model, action, archive, source_flag, source]
            if model == "model" && action == "verify-iq3-preview" && source_flag == "--source" =>
        {
            let summary = prepare_preview::verify_iq3(Path::new(source), Path::new(archive))?;
            println!("verified IQ3 preview: {archive}");
            println!("tensors: {}", summary.tensor_count);
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(summary.source_digest)
            );
            println!("original GGUF, provenance, KAR source records, and payload CRCs match");
            println!("not a model quality or GPU execution result");
            Ok(())
        }
        [model, action, archive, source_flag, source]
            if model == "model"
                && action == "verify-mixed-preview"
                && source_flag == "--source" =>
        {
            let summary = prepare_preview::verify_mixed(Path::new(source), Path::new(archive))?;
            println!("verified mixed preview: {archive}");
            println!("tensors: {}", summary.tensor_count);
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(summary.source_digest)
            );
            println!("original GGUF, provenance, KAR source records, and payload CRCs match");
            println!("not a model quality or GPU execution result");
            Ok(())
        }
        [
            model,
            action,
            archive,
            manifest_flag,
            manifest_spec,
            source_flag,
            source_dir,
        ] if model == "model"
            && action == "verify-sharded-preview"
            && manifest_flag == "--manifest"
            && source_flag == "--source-dir" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let summary = prepare_preview::verify_sharded(
                &manifest,
                Path::new(source_dir),
                Path::new(archive),
            )?;
            println!("verified sharded preview: {archive}");
            println!("tensors: {}", summary.tensor_count);
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(summary.source_digest)
            );
            println!("manifest shards, provenance, KAR source records, and payload CRCs match");
            println!("not a model quality or GPU execution result");
            Ok(())
        }
        [
            model,
            action,
            archive,
            manifest_flag,
            manifest_spec,
            source_flag,
            source_dir,
            levels_flag,
            levels,
        ] if model == "model"
            && action == "verify-sharded-streamed"
            && manifest_flag == "--manifest"
            && source_flag == "--source-dir"
            && levels_flag == "--levels" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let summary = prepare_preview::verify_sharded_streamed(
                &manifest,
                Path::new(source_dir),
                Path::new(archive),
                levels.parse()?,
            )?;
            println!("verified experimental streamed sharded KAR-2: {archive}");
            println!("tensors: {}", summary.tensor_count);
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(summary.source_digest)
            );
            println!("manifest shards, provenance, KAR source records, and payload CRCs match");
            println!("not a model quality or GPU execution result");
            Ok(())
        }
        [
            model,
            action,
            archive,
            manifest_flag,
            manifest_spec,
            source_flag,
            source_dir,
            levels_flag,
            levels,
            ple_flag,
            ple_limit,
        ] if model == "model"
            && action == "verify-sharded-streamed"
            && manifest_flag == "--manifest"
            && source_flag == "--source-dir"
            && levels_flag == "--levels"
            && ple_flag == "--ple-part-elements" =>
        {
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            let limit: u64 = ple_limit.parse()?;
            let summary = prepare_preview::verify_sharded_streamed_ple(
                &manifest,
                Path::new(source_dir),
                Path::new(archive),
                levels.parse()?,
                limit,
            )?;
            println!("verified experimental PLE-partitioned KAR-2: {archive}");
            println!("tensors: {}", summary.tensor_count);
            println!(
                "derived F32 SHA-256: {}",
                hex::encode(summary.source_digest)
            );
            println!("PLE maximum part elements: {limit}");
            println!("manifest shards, provenance, KAR source records, and payload CRCs match");
            println!("not a model quality or GPU execution result");
            Ok(())
        }
        [
            model,
            action,
            archive,
            manifest_flag,
            manifest_spec,
            source_flag,
            source_dir,
            levels_flag,
            levels,
            output_flag,
            report_path,
        ] if model == "model"
            && action == "analyze-sharded-kar"
            && manifest_flag == "--manifest"
            && source_flag == "--source-dir"
            && levels_flag == "--levels"
            && output_flag == "--output" =>
        {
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
        [
            model,
            action,
            archive,
            manifest_flag,
            manifest_spec,
            source_flag,
            source_dir,
            levels_flag,
            levels,
            output_flag,
            report_path,
            assume_flag,
        ] if model == "model"
            && action == "analyze-sharded-kar"
            && manifest_flag == "--manifest"
            && source_flag == "--source-dir"
            && levels_flag == "--levels"
            && output_flag == "--output"
            && assume_flag == "--assume-verified" =>
        {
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
        [
            model,
            action,
            path,
            manifest_flag,
            manifest_spec,
            source_flag,
            source_dir,
        ] if model == "model"
            && action == "verify-kar"
            && manifest_flag == "--manifest"
            && source_flag == "--source-dir" =>
        {
            let summary = kar::verify(Path::new(path))?;
            let manifest = model::Manifest::from_spec(manifest_spec).await?;
            kar::verify_source_files(&summary, &manifest, Path::new(source_dir))?;
            println!(
                "verified KAR-2 metadata, {} payload CRCs, and source identity",
                summary.tensor_count
            );
            Ok(())
        }
        _ => return Ok(false),
    };
    handled.map(|()| true)
}
