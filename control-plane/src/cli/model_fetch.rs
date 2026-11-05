//! `model` commands that fetch, verify and convert model files: manifests, fixtures, native packs, tensor export.

use std::path::Path;

use strata_control::{BoxError, kar_fixture, model};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let handled: Result<(), BoxError> = match args {
        [
            model,
            action,
            spec,
            source_flag,
            source,
            output_flag,
            output,
            options @ ..,
        ] if model == "model"
            && action == "prepare-native-pack"
            && source_flag == "--source-dir"
            && output_flag == "--output" =>
        {
            let manifest = strata_control::model::Manifest::from_spec(spec).await?;
            let mut pack = strata_control::native_pack::Options::default();
            let mut options = options.iter();
            while let Some(flag) = options.next() {
                match flag.as_str() {
                    "--compat-bf16" => pack.compat_bf16 = true,
                    "--experts-bin" => pack.experts_bin = true,
                    "--base" => {
                        pack.base = Some(
                            options
                                .next()
                                .ok_or("--base needs a pack directory")?
                                .into(),
                        )
                    }
                    _ => return Err(format!("unknown prepare-native-pack option {flag}").into()),
                }
            }
            println!(
                "{}",
                strata_control::native_pack::prepare_with(
                    &manifest,
                    Path::new(source),
                    Path::new(output),
                    &pack
                )
                .await?
            );
            Ok(())
        }
        [model, action, source, tensor, flag, output]
            if model == "model" && action == "export-tensor-f32" && flag == "--output" =>
        {
            let report = strata_control::tensor_export::export(
                Path::new(source),
                tensor,
                Path::new(output),
            )?;
            println!("{}", serde_json::to_string(&report)?);
            Ok(())
        }
        [model, action, flag, output]
            if model == "model" && action == "smoke-fixture" && flag == "--output" =>
        {
            let result = kar_fixture::write(Path::new(output))?;
            println!("KAR-2 smoke fixture: {output}");
            println!("tensor=smoke.expert elements=32 level=2");
            println!("archive_sha256={}", hex::encode(result.archive_digest));
            println!("output_fnv1a64={:x}", result.decoded_fnv1a64);
            Ok(())
        }
        [model, action, flag, output]
            if model == "model" && action == "ple-smoke-fixture" && flag == "--output" =>
        {
            let result = kar_fixture::write_ple(Path::new(output))?;
            println!("KAR-2 PLE smoke fixture: {output}");
            println!("archive_sha256={}", hex::encode(result.archive_digest));
            for (row, checksum) in result.row_fnv1a64.iter().enumerate() {
                println!("row={row} fnv1a64={checksum:016x}");
            }
            Ok(())
        }
        [model, action, manifest, flag, output]
            if model == "model" && flag == "--output" && action == "fetch" =>
        {
            let manifest = model::Manifest::from_spec(manifest).await?;
            model::fetch(&manifest, Path::new(output)).await?;
            Ok(())
        }
        [model, action, manifest, flag, output]
            if model == "model" && flag == "--output" && action == "verify" =>
        {
            let manifest = model::Manifest::from_spec(manifest).await?;
            model::verify(&manifest, Path::new(output)).await?;
            Ok(())
        }
        _ => return Ok(false),
    };
    handled.map(|()| true)
}
