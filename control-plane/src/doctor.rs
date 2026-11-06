//! Read-only Linux driver-version checks for the explicit CUDA 13.0 GA profile.
use serde::{Deserialize, Serialize};
use std::{fs, process::Stdio, time::Duration};
use tokio::{io::AsyncReadExt, process::Command, time::timeout};

const MIN_DRIVER: DriverVersion = DriverVersion(580, 65, 6);
const PROBE_LIMIT: u64 = 8192;

#[derive(Clone, Copy, Deserialize, Serialize)]
pub enum GpuRequirement {
    #[serde(rename = "cuda-13.0-linux")]
    Cuda13Linux,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DriverVersion(u32, u32, u32);

pub async fn report() -> Result<(), crate::BoxError> {
    println!(
        "platform: {} {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let version = check(GpuRequirement::Cuda13Linux).await?;
    println!("NVIDIA driver: {version}");
    println!(
        "CUDA 13.0 GA profile driver floor: met (>=580.65.06); GPU/model readiness not checked"
    );
    Ok(())
}

pub async fn check(_requirement: GpuRequirement) -> Result<String, crate::BoxError> {
    if !cfg!(target_os = "linux") {
        return Err("cuda-13.0-linux requires Linux; select a compatible host/profile".into());
    }
    let version = match fs::read_to_string("/proc/driver/nvidia/version")
        .ok()
        .and_then(|s| parse_driver_version(&s))
    {
        Some(version) => version,
        None => probe().await?,
    };
    if version < MIN_DRIVER {
        return Err(format!(
            "NVIDIA driver {}.{}.{} is below the cuda-13.0-linux profile floor 580.65.06; upgrade the host driver",
            version.0, version.1, version.2
        )
        .into());
    }
    Ok(format!("{}.{}.{}", version.0, version.1, version.2))
}

async fn probe() -> Result<DriverVersion, crate::BoxError> {
    let mut child = Command::new("nvidia-smi")
        .args(["--query-gpu=driver_version", "--format=csv,noheader"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(
            |_| "NVIDIA driver unavailable; install the host driver and make nvidia-smi accessible",
        )?;
    let result = timeout(Duration::from_secs(5), read_probe(&mut child)).await;
    match result {
        Ok(Ok(version)) => Ok(version),
        error => {
            let _ = child.kill().await;
            let message = match error {
                Ok(Err(message)) => message,
                _ => "NVIDIA driver query timed out after 5 seconds; check host driver health",
            };
            Err(message.into())
        }
    }
}

/// Reads and checks the `nvidia-smi` output: bounded size, a successful exit, UTF-8 and a parsable version.
async fn read_probe(child: &mut tokio::process::Child) -> Result<DriverVersion, &'static str> {
    let mut bytes = Vec::new();
    child
        .stdout
        .take()
        .ok_or("driver probe stdout unavailable")?
        .take(PROBE_LIMIT + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(|_| "driver probe output read failed")?;
    if bytes.len() as u64 > PROBE_LIMIT {
        return Err("driver probe output exceeded 8 KiB; check nvidia-smi");
    }
    let status = child.wait().await.map_err(|_| "driver probe wait failed")?;
    if !status.success() {
        return Err("NVIDIA driver query failed; check driver installation and nvidia-smi");
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| "driver probe output was not UTF-8")?;
    parse_csv(text).ok_or("NVIDIA driver version was missing or malformed; check nvidia-smi")
}

fn parse_csv(text: &str) -> Option<DriverVersion> {
    let versions = text
        .lines()
        .map(|line| {
            let line = line.trim();
            if !line.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
                return None;
            }
            parse_driver_version(line)
        })
        .collect::<Option<Vec<_>>>()?;
    versions.into_iter().min()
}

fn parse_driver_version(text: &str) -> Option<DriverVersion> {
    text.split_whitespace().find_map(|word| {
        let word = word.trim_matches(|ch: char| !ch.is_ascii_digit() && ch != '.');
        let mut parts = word.split('.');
        let major = parts.next()?.parse::<u32>().ok()?;
        let minor = parts.next()?.parse::<u32>().ok()?;
        let patch = parts.next()?.parse::<u32>().ok()?;
        (parts.next().is_none() && major >= 100).then_some(DriverVersion(major, minor, patch))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_requires_only_versions_and_checks_the_oldest() {
        assert_eq!(parse_csv("580.65.06\n600.1.0\n"), Some(MIN_DRIVER));
        for invalid in [
            "",
            "580.65.06\n\n",
            "580.65.06\nheader",
            "580.65",
            "580.65.06.1",
            "x580.65.06",
            "580.65.06 secret",
        ] {
            assert_eq!(parse_csv(invalid), None, "{invalid:?}");
        }
    }

    #[test]
    fn driver_version_is_compared_numerically() {
        assert_eq!(
            parse_driver_version("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.65.06  Wed"),
            Some(DriverVersion(580, 65, 6))
        );
        assert_eq!(
            parse_driver_version("580.1.0\n"),
            Some(DriverVersion(580, 1, 0))
        );
        assert!(DriverVersion(579, 99, 99) < MIN_DRIVER);
        assert!(DriverVersion(580, 65, 5) < MIN_DRIVER);
        assert!(DriverVersion(580, 65, 6) >= MIN_DRIVER);
    }
}
