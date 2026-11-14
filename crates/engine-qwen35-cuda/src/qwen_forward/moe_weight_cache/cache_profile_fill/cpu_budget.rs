//! Closed model-lifetime pool admission; never a request or source certificate.
use super::{Error, HOST_CAP, ModelBinding, Result, binding_error};
#[cfg_attr(target_os = "windows", allow(unused_imports))]
use std::{fs::File, io::Read};

const MODEL_SOURCE_CAP: u64 = 52 * 1024 * 1024 * 1024;
const POOL_BYTES: u64 = 160 * 1024 * 1024;
const FUTURE_HEADROOM: u64 = 8 * 1024 * 1024 * 1024;

fn check_pool_report(
    report: &leleka_model_format::qwen4exp::ResidentExpertSourceReport,
    metadata: usize,
) -> Result<()> {
    if report.bank_count != 144
        || report.source_cap_bytes != MODEL_SOURCE_CAP
        || report.future_headroom_bytes != FUTURE_HEADROOM
        || metadata > HOST_CAP
        || report.source_bytes > report.charged_bytes
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
fn check_pool_charge(charged_bytes: u64, metadata: u64) -> Result<()> {
    let charged = charged_bytes.checked_add(metadata).and_then(|n| n.checked_add(POOL_BYTES)).ok_or(Error::Overflow)?;
    if charged > MODEL_SOURCE_CAP {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
fn check_pool_headroom(metadata: u64) -> Result<()> {
    // Existing bank/KAR/Dense owners are already reflected in MemAvailable.
    // Charge only not-yet-constructed pool/metadata and genuine future safety.
    // This is a fail-closed snapshot, not a reservation against other processes.
    let needed =
        POOL_BYTES.checked_add(metadata).and_then(|n| n.checked_add(FUTURE_HEADROOM)).ok_or(Error::Overflow)?;
    if memory_available()? < needed {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
pub(super) fn admit_pool(binding: &ModelBinding, metadata: usize) -> Result<()> {
    let report = binding.resident_expert_source_report().map_err(binding_error)?.ok_or(Error::IdentityMismatch)?;
    check_pool_report(&report, metadata)?;
    let metadata = u64::try_from(metadata).map_err(|_| Error::Overflow)?;
    check_pool_charge(report.charged_bytes, metadata)?;
    check_pool_headroom(metadata)
}
fn read_meminfo() -> Result<String> {
    #[cfg(not(target_os = "windows"))]
    {
        let mut text = String::new();
        File::open("/proc/meminfo")
            .map_err(|_| Error::InputAllocation)?
            .take(65537)
            .read_to_string(&mut text)
            .map_err(|_| Error::InputAllocation)?;
        Ok(text)
    }
    // Windows: the same text, rendered from GlobalMemoryStatusEx by leleka-memory.
    #[cfg(target_os = "windows")]
    {
        use leleka_memory::ProcSource;
        leleka_memory_os::HostProc::default().read("/proc/meminfo").map_err(|_| Error::InputAllocation)
    }
}
fn memory_available() -> Result<u64> {
    let text = read_meminfo()?;
    if text.len() > 65536 {
        return Err(Error::InputAllocation);
    }
    let (available, total) = meminfo_fields(&text)?;
    let available = available.ok_or(Error::InputAllocation)?;
    let total = total.ok_or(Error::InputAllocation)?;
    if total == 0 || available > total {
        return Err(Error::InputAllocation);
    }
    Ok(available)
}
fn meminfo_fields(text: &str) -> Result<(Option<u64>, Option<u64>)> {
    let mut available = None;
    let mut total = None;
    for line in text.lines() {
        let mut parts = line.split_ascii_whitespace();
        let Some(key) = parts.next() else { continue };
        let destination = match key {
            "MemAvailable:" => &mut available,
            "MemTotal:" => &mut total,
            _ => continue,
        };
        if destination.is_some() {
            return Err(Error::InputAllocation);
        }
        let value = parts.next().ok_or(Error::InputAllocation)?.parse::<u64>().map_err(|_| Error::InputAllocation)?;
        if parts.next() != Some("kB") || parts.next().is_some() {
            return Err(Error::InputAllocation);
        }
        *destination = Some(value.checked_mul(1024).ok_or(Error::Overflow)?);
    }
    Ok((available, total))
}
