//! Offline converter of routed expert weights into the KAR arm files.
//!
//!   plan <model.safetensors.index.json> <tree.json> [<layers: 19,20>]
//!   validate <shard> <blocks>
//!   convert <shard> <out dir> <arms: ref,tr1,tr2> [<layers: 19,20>]
//!   manifest <out dir> <model id> <revision> <code version>
//!   check-gguf <IQ3_S GGUF of the same model> <dir with ref files> <layer>
//!   lossless <ref file> <rows> <cols>
//!   weighted <shard> <calibration dir> <out dir> <recipes> [<layers>]
//!   proxy <shard> <calibration dir> <validation dir> <gguf part 1> <gguf part 2> <recipes> <layers>
//!   gain <from dir> <to dir> <arm suffix> <tensor> <factor>

mod activity;
mod calibration;
mod check_gguf;
mod convert;
mod errors;
mod expert_source;
mod gain;
mod gpu;
mod linalg;
mod lossless;
mod manifest;
mod output;
mod parallel;
mod planes;
mod proxy;
mod recipe;
mod shard_plan;
mod spectrum;
mod validate;
mod weighted;
mod weighted_convert;

use std::path::Path;
use std::process::ExitCode;

use leleka_kar_codec::expert_file::Arm;

use crate::gpu::driver::Gpu;
use crate::gpu::trellis_encoder::TrellisEncoder;

const USAGE: &str = "usage: plan <index> <tree> [<layers>] | validate <shard> <blocks> | \
                     convert <shard> <out> <arms> [<layers>] | manifest <out> <model> <revision> <code version> | \
                     check-gguf <gguf> <dir> <layer> | lossless <ref file> <rows> <cols> | \
                     weighted <shard> <calibration> <out> <recipes> [<layers>] | \
                     proxy <shard> <calibration> <validation> <gguf 1> <gguf 2> <recipes> <layers> | \
                     gain <from> <to> <suffix> <tensor> <factor>";

fn weighted(shard: &str, dirs: [&str; 2], list: &str, layers: &str) -> Result<(), String> {
    let layers = wanted(layers)?;
    let shard = expert_source::Shard::open(Path::new(shard))?;
    let gpu = Gpu::open()?;
    let recipes = weighted_convert::recipes(list)?;
    weighted_convert::open(TrellisEncoder::new(&gpu)?, dirs.map(Path::new), recipes)?.shard(&shard, &layers)
}

fn proxy_run(shard: &str, paths: [&str; 4], list: &str, layers: &str) -> Result<(), String> {
    let layers = numbers(layers)?;
    let shard = expert_source::Shard::open(Path::new(shard))?;
    let gpu = Gpu::open()?;
    let [calibration, validation, first, second] = paths.map(Path::new);
    let recipes = weighted_convert::recipes(list)?;
    let encoder = TrellisEncoder::new(&gpu)?;
    proxy::Proxy { encoder, calibration, validation, ggufs: [first, second], recipes }.run(&shard, &layers)
}

fn arms(list: &str) -> Result<Vec<Arm>, String> {
    list.split(',').map(|s| Arm::from_suffix(s).ok_or(format!("unknown arm {s}"))).collect()
}

fn numbers(list: &str) -> Result<Vec<usize>, String> {
    list.split(',').map(|s| s.parse().map_err(|_| format!("{s} is not a layer number"))).collect()
}

fn plan(index: &str, listing: &str, layers: &str) -> Result<(), String> {
    let lines = shard_plan::lines(Path::new(index), Path::new(listing), &wanted(layers)?)?;
    lines.iter().for_each(|line| println!("{line}"));
    Ok(())
}

/// No list means every layer.
fn wanted(layers: &str) -> Result<Vec<usize>, String> {
    if layers.is_empty() { Ok(Vec::new()) } else { numbers(layers) }
}

fn convert_shard(shard: &str, out: &str, arm_list: &str, layers: &str) -> Result<(), String> {
    let layers = wanted(layers)?;
    let shard = expert_source::Shard::open(Path::new(shard))?;
    let gpu = Gpu::open()?;
    println!("device: {}", gpu.name()?);
    let converter = convert::Converter {
        encoder: TrellisEncoder::new(&gpu)?,
        out: output::OutDir::open(Path::new(out))?,
        arms: arms(arm_list)?,
    };
    converter.shard(&shard, &layers)
}

fn validate_shard(shard: &str, blocks: &str) -> Result<(), String> {
    let blocks = blocks.parse().map_err(|_| "blocks must be a number")?;
    let shard = expert_source::Shard::open(Path::new(shard))?;
    let gpu = Gpu::open()?;
    println!("device: {}", gpu.name()?);
    validate::run(&shard, &TrellisEncoder::new(&gpu)?, blocks)
}

fn run(args: &[&str]) -> Result<(), String> {
    match args {
        ["plan", index, listing] => plan(index, listing, ""),
        ["plan", index, listing, layers] => plan(index, listing, layers),
        ["validate", shard, blocks] => validate_shard(shard, blocks),
        ["spectrum", dump, layer] => {
            spectrum::run(Path::new(dump), numbers(layer)?[0], 2048)
        }
        ["weighted", shard, calibration, out, list] => weighted(shard, [calibration, out], list, ""),
        ["weighted", shard, calibration, out, list, layers] => weighted(shard, [calibration, out], list, layers),
        ["proxy", shard, calibration, validation, first, second, list, layers] => {
            proxy_run(shard, [calibration, validation, first, second], list, layers)
        }
        ["gain", from, to, suffix, tensor, factor] => {
            let factor = factor.parse().map_err(|_| "the factor must be a number")?;
            gain::run(Path::new(from), Path::new(to), (suffix, tensor), factor)
        }
        ["check-gguf", gguf, dir, layer] => check_order(gguf, dir, layer),
        ["lossless", file, rows, cols] => check_lossless(file, rows, cols),
        ["convert", shard, out, arm_list] => convert_shard(shard, out, arm_list, ""),
        ["convert", shard, out, arm_list, layers] => convert_shard(shard, out, arm_list, layers),
        ["manifest", out, model, revision, code_version] => write_manifest(out, [model, revision, code_version]),
        _ => Err(USAGE.into()),
    }
}

fn check_order(gguf: &str, dir: &str, layer: &str) -> Result<(), String> {
    let layer = layer.parse().map_err(|_| "the layer must be a number")?;
    check_gguf::run(Path::new(gguf), Path::new(dir), layer)
}

fn check_lossless(file: &str, rows: &str, cols: &str) -> Result<(), String> {
    let number = |s: &str| s.parse::<usize>().map_err(|_| format!("{s} is not a number"));
    println!("{}", lossless::check(Path::new(file), number(rows)?, number(cols)?)?);
    Ok(())
}

fn write_manifest(out: &str, origin: [&str; 3]) -> Result<(), String> {
    let [model, revision, code_version] = origin.map(str::to_string);
    let origin = manifest::Origin { model, revision, code_version };
    manifest::write(&output::OutDir::open(Path::new(out))?, &origin)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
