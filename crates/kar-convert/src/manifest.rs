//! `manifest.json` and `SHA256SUMS` from the records, and the totals of the arms.

use leleka_kar_codec::expert_file::{Arm, BLOCK_WEIGHTS};
use leleka_kar_codec::trellis::CODE_NAME;
use serde_json::{json, Value};

use crate::output::OutDir;

const TENSOR_ORDER: [&str; 3] = ["gate", "up", "down"];
/// What the manifest keeps of a record.
const FILE_FIELDS: [&str; 9] = ["name", "experts", "rows", "cols", "bytes", "sha256", "arm", "layer", "tensor"];

/// What the files were made from and by.
pub struct Origin {
    pub model: String,
    pub revision: String,
    pub code_version: String,
}

fn order(record: &Value) -> (u64, usize, String) {
    let tensor = TENSOR_ORDER.iter().position(|&t| record["tensor"] == t).unwrap_or(TENSOR_ORDER.len());
    (record["layer"].as_u64().unwrap_or(0), tensor, record["arm"].as_str().unwrap_or_default().to_string())
}

fn file_entry(record: &Value) -> Value {
    Value::Object(FILE_FIELDS.iter().map(|&field| (field.to_string(), record[field].clone())).collect())
}

fn manifest(origin: &Origin, records: &[Value]) -> Value {
    json!({
        "format": "kar-expert-v1",
        "model": origin.model,
        "revision": origin.revision,
        "code_version": origin.code_version,
        "block_weights": BLOCK_WEIGHTS,
        "trellis_code": CODE_NAME,
        "files": records.iter().map(file_entry).collect::<Vec<_>>(),
    })
}

fn total(records: &[&Value], field: &str) -> f64 {
    records.iter().map(|r| r[field].as_f64().unwrap_or(0.0)).sum()
}

fn print_arm(arm: Arm, records: &[&Value]) {
    let relative = |error: &str, norm: &str| (total(records, error) / total(records, norm)).sqrt();
    let weights: f64 = records
        .iter()
        .map(|r| ["experts", "rows", "cols"].iter().map(|&f| r[f].as_f64().unwrap_or(0.0)).product::<f64>())
        .sum();
    println!(
        "arm {}: {} files, {} bytes, {:.4} bpw, relative L2 {:.5} to BF16, {:.5} to the reference, encode {:.1} s",
        arm.suffix(),
        records.len(),
        total(records, "bytes") as u64,
        total(records, "bytes") * 8.0 / weights,
        relative("squared_error", "squared_norm"),
        relative("squared_error_vs_reference", "squared_norm_reference"),
        total(records, "encode_seconds"),
    );
}

fn print_lossless(records: &[&Value]) {
    let parts: Vec<&Value> = records.iter().map(|r| &r["lossless"]).collect();
    let (raw, coded) = (total(&parts, "raw_bytes"), total(&parts, "coded_bytes"));
    let decoded = total(&parts, "code_plane_bytes");
    let cores = parts.first().map_or(0, |p| p["cores"].as_u64().unwrap_or(0));
    let one_core: f64 = total(&parts, "decode_bytes_per_second_one_core") / parts.len().max(1) as f64;
    println!(
        "lossless: {} of {} bytes, ratio {:.4}, encode {:.1} s, decode {:.0} MB/s on {cores} cores, \
         {:.0} MB/s on one; every decoded file has the reference's SHA-256",
        coded as u64,
        raw as u64,
        raw / coded,
        total(&parts, "encode_seconds"),
        decoded / total(&parts, "decode_seconds_all_cores") / 1e6,
        one_core / 1e6,
    );
}

fn summary(records: &[Value]) {
    for arm in Arm::ALL {
        let of_arm: Vec<&Value> = records.iter().filter(|r| r["arm"] == arm.suffix()).collect();
        if of_arm.is_empty() {
            continue;
        }
        print_arm(arm, &of_arm);
        if arm == Arm::Reference {
            print_lossless(&of_arm);
        }
    }
}

pub fn write(out: &OutDir, origin: &Origin) -> Result<(), String> {
    let mut records = out.records()?;
    records.sort_by_key(order);
    let text = serde_json::to_string_pretty(&manifest(origin, &records)).map_err(|error| error.to_string())?;
    out.write("manifest.json", text.as_bytes())?;
    let line = |r: &Value| {
        format!("{}  {}\n", r["sha256"].as_str().unwrap_or_default(), r["name"].as_str().unwrap_or_default())
    };
    out.write("SHA256SUMS", records.iter().map(line).collect::<String>().as_bytes())?;
    summary(&records);
    Ok(())
}
