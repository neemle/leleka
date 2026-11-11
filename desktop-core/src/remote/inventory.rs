//! The probe reply of a remote host, read field by field into a hardware inventory.
use super::{RemoteInventory, SshProfile};
use crate::hardware::{Accelerator, Hardware, Memory, parse_nvidia};
use std::{
    collections::{HashMap, HashSet},
    time::{SystemTime, UNIX_EPOCH},
};

type Fields<'a> = HashMap<&'a str, &'a str>;

pub(super) fn parse(profile: &SshProfile, data: &str) -> Result<RemoteInventory, String> {
    let (fields, gpus) = read_fields(data)?;
    require_complete_linux_probe(&fields)?;
    let memory = memory(&fields)?;
    let architecture = architecture(&fields)?;
    let cpus = cpu_count(&fields)?;
    let (accelerators, warnings) = accelerators(&gpus);
    Ok(RemoteInventory {
        schema_version: 1,
        node_id: profile.id.clone(),
        transport: "ssh",
        home_disk_available_bytes: kib(&fields, "disk_available_kib"),
        hardware: Hardware {
            schema_version: 1,
            sampled_at_unix_ms: sampled_at_unix_ms(),
            os: "linux".into(),
            architecture: architecture.into(),
            cpu_name: fields.get("cpu").copied().unwrap_or("unknown").into(),
            logical_cpus: cpus,
            cpu_features: cpu_features(&fields),
            memory,
            accelerators,
            warnings,
        },
    })
}

fn require_complete_linux_probe(fields: &Fields) -> Result<(), String> {
    if fields.get("os") != Some(&"Linux") {
        return Err("remote worker preflight currently supports Linux only".into());
    }
    if fields.get("end") != Some(&"ok") {
        return Err("incomplete SSH probe".into());
    }
    Ok(())
}

/// Splits the tab-separated lines into unique fields and the repeated `gpu` rows.
fn read_fields(data: &str) -> Result<(Fields<'_>, Vec<&str>), String> {
    let mut fields = HashMap::new();
    let mut gpus = Vec::new();
    for line in data.lines() {
        let Some((key, value)) = line.split_once('\t') else {
            return Err("unexpected SSH probe output".into());
        };
        if key == "gpu" {
            gpus.push(value);
        } else if fields.insert(key, value).is_some() {
            return Err("duplicate SSH probe field".into());
        }
    }
    Ok((fields, gpus))
}

fn kib(fields: &Fields, key: &str) -> Option<u64> {
    fields
        .get(key)
        .and_then(|s| s.parse::<u64>().ok())
        .and_then(|n| n.checked_mul(1024))
}

fn memory(fields: &Fields) -> Result<Memory, String> {
    let memory = Memory {
        total_bytes: kib(fields, "total_kib"),
        available_bytes: kib(fields, "available_kib"),
    };
    if memory.total_bytes.is_none_or(|n| n == 0)
        || matches!((memory.total_bytes,memory.available_bytes),(Some(t),Some(a)) if a>t)
    {
        return Err("invalid remote RAM inventory".into());
    }
    Ok(memory)
}

fn architecture(fields: &Fields) -> Result<&'static str, String> {
    match fields.get("arch").copied() {
        Some("x86_64") => Ok("x86_64"),
        Some("aarch64" | "arm64") => Ok("aarch64"),
        _ => Err("unsupported remote CPU architecture".into()),
    }
}

fn cpu_count(fields: &Fields) -> Result<usize, String> {
    Ok(fields
        .get("cpus")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .ok_or("invalid remote CPU count")?)
}

fn cpu_features(fields: &Fields) -> Vec<String> {
    let flags = fields
        .get("features")
        .copied()
        .unwrap_or("")
        .split_whitespace()
        .collect::<HashSet<_>>();
    [
        ("avx2", "avx2"),
        ("avx512f", "avx512f"),
        ("fma", "fma"),
        ("asimd", "neon"),
        ("asimddp", "dotprod"),
    ]
    .into_iter()
    .filter(|(flag, _)| flags.contains(flag))
    .map(|(_, name)| name.to_owned())
    .collect()
}

/// NVIDIA devices plus the warnings that go with the inventory.
fn accelerators(gpus: &[&str]) -> (Vec<Accelerator>, Vec<String>) {
    let mut warnings =
        vec!["NPU and inference-provider support require a separate capability check.".into()];
    let accelerators = match parse_nvidia(&gpus.join("\n")) {
        Ok(g) => g,
        Err(e) => {
            warnings.push(e);
            vec![]
        }
    };
    if accelerators.is_empty() {
        warnings.push("No NVIDIA inventory; other accelerators are not probed yet.".into());
    }
    (accelerators, warnings)
}

fn sampled_at_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|t| t.as_millis() as u64)
        .unwrap_or(0)
}
