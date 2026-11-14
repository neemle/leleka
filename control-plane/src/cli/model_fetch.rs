//! `model` commands that fetch, verify and convert model files: manifests, fixtures, native packs, tensor export.

use std::path::Path;

use leleka_control_plane::{BoxError, kar_fixture, model};

use super::args::{Outcome, flags, model_action};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let Some((action, rest)) = model_action(args) else {
        return Ok(false);
    };
    if let Some(handled) = fixture_commands(action, rest) {
        return handled.map(|()| true);
    }
    match manifest_commands(action, rest).await {
        Some(handled) => handled.map(|()| true),
        None => Ok(false),
    }
}

fn fixture_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("export-tensor-f32", [source, tensor, flag, output]) if flags(&[(flag, "--output")]) => {
            Some(export_tensor_f32(source, tensor, output))
        }
        ("smoke-fixture", [flag, output]) if flags(&[(flag, "--output")]) => {
            Some(smoke_fixture(output))
        }
        ("ple-smoke-fixture", [flag, output]) if flags(&[(flag, "--output")]) => {
            Some(ple_smoke_fixture(output))
        }
        _ => None,
    }
}

async fn manifest_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("prepare-native-pack", [spec, source_flag, source, output_flag, output, options @ ..])
            if flags(&[(source_flag, "--source-dir"), (output_flag, "--output")]) =>
        {
            Some(prepare_native_pack(spec, source, output, options).await)
        }
        ("fetch", [manifest, flag, output]) if flags(&[(flag, "--output")]) => {
            Some(fetch(manifest, output).await)
        }
        ("verify", [manifest, flag, output]) if flags(&[(flag, "--output")]) => {
            Some(verify(manifest, output).await)
        }
        _ => None,
    }
}

/// The options after `--output` of `prepare-native-pack`.
fn native_pack_options(
    options: &[String],
) -> Result<leleka_control_plane::native_pack::Options, BoxError> {
    let mut pack = leleka_control_plane::native_pack::Options::default();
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
    Ok(pack)
}

async fn prepare_native_pack(
    spec: &str,
    source: &str,
    output: &str,
    options: &[String],
) -> Result<(), BoxError> {
    let manifest = leleka_control_plane::model::Manifest::from_spec(spec).await?;
    let pack = native_pack_options(options)?;
    println!(
        "{}",
        leleka_control_plane::native_pack::prepare_with(
            &manifest,
            Path::new(source),
            Path::new(output),
            &pack
        )
        .await?
    );
    Ok(())
}

fn export_tensor_f32(source: &str, tensor: &str, output: &str) -> Result<(), BoxError> {
    let report =
        leleka_control_plane::tensor_export::export(Path::new(source), tensor, Path::new(output))?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn smoke_fixture(output: &str) -> Result<(), BoxError> {
    let result = kar_fixture::write(Path::new(output))?;
    println!("KAR-2 smoke fixture: {output}");
    println!("tensor=smoke.expert elements=32 level=2");
    println!("archive_sha256={}", hex::encode(result.archive_digest));
    println!("output_fnv1a64={:x}", result.decoded_fnv1a64);
    Ok(())
}

fn ple_smoke_fixture(output: &str) -> Result<(), BoxError> {
    let result = kar_fixture::write_ple(Path::new(output))?;
    println!("KAR-2 PLE smoke fixture: {output}");
    println!("archive_sha256={}", hex::encode(result.archive_digest));
    for (row, checksum) in result.row_fnv1a64.iter().enumerate() {
        println!("row={row} fnv1a64={checksum:016x}");
    }
    Ok(())
}

async fn fetch(manifest: &str, output: &str) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest).await?;
    model::fetch(&manifest, Path::new(output)).await?;
    Ok(())
}

async fn verify(manifest: &str, output: &str) -> Result<(), BoxError> {
    let manifest = model::Manifest::from_spec(manifest).await?;
    model::verify(&manifest, Path::new(output)).await?;
    Ok(())
}
