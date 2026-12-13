//! `gain`: a copy of an arm's directory with the block scales of one tensor multiplied by a factor. A scale fitted by
//! least squares keeps less of the output than the maker's weights give; this gives it back without a byte more.

use std::fs;
use std::path::Path;

use leleka_kar_codec::expert_file::{Arm, BLOCK_WEIGHTS};
use leleka_kar_codec::{f16_bits_to_f32, f32_to_f16_bits};
use serde_json::{Value, json};

use crate::output::{OutDir, sha256_hex};
use crate::planes::Planes;

/// The errors of a record, which describe the files before the factor.
const MEASURED: [&str; 4] = ["squared_error", "squared_norm", "squared_error_vs_reference", "squared_norm_reference"];

fn number(record: &Value, field: &str) -> Result<usize, String> {
    record[field].as_u64().map(|n| n as usize).ok_or_else(|| format!("a record without {field}"))
}

fn scaled(file: &[u8], blocks_per_expert: usize, factor: f32) -> Result<Vec<u8>, String> {
    // A trellis arm of the first stage: the only layout this is used on.
    let planes = Planes::from_file(Arm::TrellisFirst, file, blocks_per_expert)?;
    let scales = planes.scales().iter().map(|&s| f32_to_f16_bits(f16_bits_to_f32(s) * factor)).collect();
    Ok(Planes::from_blocks(Arm::TrellisFirst, planes.codes().to_vec(), scales).file_bytes(blocks_per_expert))
}

/// Writes into `to` every file of the arm `suffix` of `from`: those of `tensor` scaled, the others linked.
pub fn run(from: &Path, to: &Path, (suffix, tensor): (&str, &str), factor: f32) -> Result<(), String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err("the factor must be a positive number".into());
    }
    let (source, target) = (OutDir::open(from)?, OutDir::open(to)?);
    let mut files = 0;
    for mut record in source.records()? {
        if record["arm"] != suffix {
            continue;
        }
        let name = record["name"].as_str().ok_or("a record without a name")?.to_string();
        if record["tensor"] == tensor {
            let blocks = number(&record, "rows")? * number(&record, "cols")? / BLOCK_WEIGHTS;
            let file = fs::read(from.join(&name)).map_err(|error| format!("{name}: {error}"))?;
            let file = scaled(&file, blocks, factor)?;
            target.write(&name, &file)?;
            record["sha256"] = json!(sha256_hex(&file));
            record["scale_factor"] = json!(factor);
            MEASURED.iter().for_each(|&field| record[field] = Value::Null);
        } else {
            fs::hard_link(from.join(&name), to.join(&name)).map_err(|error| format!("{name}: {error}"))?;
        }
        target.write_record(&name, &record)?;
        files += 1;
    }
    println!("{files} files of {suffix}, {tensor} scaled by {factor}");
    Ok(())
}
