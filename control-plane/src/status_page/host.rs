//! What the machine is: the identity block the page is sent once, read from what the operating system
//! says about itself. The engine's own telemetry adds the GPU half to it in `snapshot.rs`.
//!
//! Nothing here is guessed. A figure the operating system does not give this process is `None`, and the
//! page draws it as "not reported" - never as zero, because zero on this page means "measured, and it
//! was nothing". The engine's telemetry document is the source for the GPU and for the engine process's
//! own CPU and memory; this module is only for what the machine says about itself.
use std::fs;

use super::snapshot::{Label, System};

/// MiB in a byte.
pub(super) const MIB: u64 = 1_048_576;

/// A file the operating system publishes about itself. `None` when this build has no such file, which is
/// how a figure that exists on one operating system only becomes "not reported" on the other.
pub(super) fn read(path: &str) -> Option<String> {
    fs::read_to_string(path).ok()
}

/// What the machine is, read once when the service starts. The sampler runs this on a blocking thread and
/// hands the result to the hub, which keeps it for every socket that joins; there is no process-wide copy.
pub fn system() -> System {
    let (cpu_model, cores_logical, cores_physical) = cpu_info();
    let (ram_bytes, swap_bytes) = memory_totals();
    System {
        gpu_name: Label::absent(),
        vram_total_mib: None,
        driver: Label::named(driver_version().as_deref()),
        cuda: Label::absent(),
        compute: Label::absent(),
        power_enforced_w: None,
        power_default_w: None,
        power_max_w: None,
        pcie_gen: None,
        pcie_width: None,
        cpu_model,
        cores_logical,
        cores_physical,
        cores_allowed: allowed_cores(),
        ram_total_mib: ram_bytes.map(|bytes| bytes / MIB),
        swap_total_mib: swap_bytes.map(|bytes| bytes / MIB),
        os: Label::named(Some(std::env::consts::OS)),
        kernel: Label::named(kernel_version().as_deref()),
    }
}

/// The kernel or build string, where the operating system publishes one.
#[cfg(unix)]
fn kernel_version() -> Option<String> {
    read("/proc/sys/kernel/osrelease").map(|text| text.trim().to_owned())
}

/// The Windows version and build, from the installation record the system keeps for itself.
#[cfg(windows)]
fn kernel_version() -> Option<String> {
    use windows_sys::Win32::System::Registry::HKEY_LOCAL_MACHINE;
    const AT: &str = "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";
    let major = registry_dword(HKEY_LOCAL_MACHINE, AT, "CurrentMajorVersionNumber")?;
    let minor = registry_dword(HKEY_LOCAL_MACHINE, AT, "CurrentMinorVersionNumber").unwrap_or(0);
    let build = registry_string(HKEY_LOCAL_MACHINE, AT, "CurrentBuildNumber")
        .or_else(|| registry_string(HKEY_LOCAL_MACHINE, AT, "CurrentBuild"))
        .unwrap_or_else(|| "unknown".to_owned());
    Some(format!("{major}.{minor} build {build}"))
}

#[cfg(not(any(unix, windows)))]
fn kernel_version() -> Option<String> {
    None
}

/// The NVIDIA kernel module version, from the file the driver itself publishes.
#[cfg(unix)]
fn driver_version() -> Option<String> {
    let text = read("/proc/driver/nvidia/version")?;
    text.split_whitespace()
        .find(|word| {
            word.matches('.').count() == 2 && word.split('.').all(|part| part.chars().all(|c| c.is_ascii_digit()))
        })
        .map(str::to_owned)
}
/// Windows: the GPU driver is the engine's to report, and it reports the board name but not its driver
/// version, so this stays unreported rather than guessed.
#[cfg(not(unix))]
fn driver_version() -> Option<String> {
    None
}

/// The CPU model and its core counts: model name, logical cores, physical cores. A host that says nothing
/// about one of them gets `None` for it.
#[cfg(unix)]
fn cpu_info() -> (Label, Option<u64>, Option<u64>) {
    match read("/proc/cpuinfo") {
        Some(text) => (Label::named(model_name(&text)), logical_cores(&text), physical_cores(&text)),
        None => (Label::absent(), available_parallelism(), None),
    }
}

/// The same three figures on Windows: the model the hardware registry names, the logical cores the kernel
/// offers this process, and the physical cores `GetLogicalProcessorInformation` counts.
#[cfg(windows)]
fn cpu_info() -> (Label, Option<u64>, Option<u64>) {
    let model = registry_string(
        windows_sys::Win32::System::Registry::HKEY_LOCAL_MACHINE,
        "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
        "ProcessorNameString",
    );
    (Label::named(model.as_deref()), available_parallelism(), physical_core_count())
}

#[cfg(not(any(unix, windows)))]
fn cpu_info() -> (Label, Option<u64>, Option<u64>) {
    (Label::absent(), available_parallelism(), None)
}

/// One `REG_SZ` of the machine registry. Only ever read for a fixed key of the hardware tree, never for a
/// path the caller chose.
#[cfg(windows)]
fn registry_string(root: windows_sys::Win32::System::Registry::HKEY, key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{RRF_RT_REG_SZ, RegGetValueW};
    let wide = |text: &str| -> Vec<u16> { text.encode_utf16().chain(Some(0)).collect() };
    let (key_w, value_w) = (wide(key), wide(value));
    let mut buffer = [0u16; 256];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: both names are NUL-terminated UTF-16 that outlive the call, and the buffer and its length are ours.
    let read = unsafe {
        RegGetValueW(
            root,
            key_w.as_ptr(),
            value_w.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if read != 0 {
        return None;
    }
    let chars = ((bytes as usize) / 2).saturating_sub(1).min(buffer.len());
    (chars > 0).then(|| String::from_utf16_lossy(&buffer[..chars]))
}

/// One `REG_DWORD` of the machine registry.
#[cfg(windows)]
fn registry_dword(root: windows_sys::Win32::System::Registry::HKEY, key: &str, value: &str) -> Option<u64> {
    use windows_sys::Win32::System::Registry::{RRF_RT_REG_DWORD, RegGetValueW};
    let wide = |text: &str| -> Vec<u16> { text.encode_utf16().chain(Some(0)).collect() };
    let (key_w, value_w) = (wide(key), wide(value));
    let mut number = 0u32;
    let mut bytes = std::mem::size_of::<u32>() as u32;
    // SAFETY: both names are NUL-terminated UTF-16 that outlive the call, and the counter and its length are ours.
    let read = unsafe {
        RegGetValueW(
            root,
            key_w.as_ptr(),
            value_w.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&mut number as *mut u32).cast(),
            &mut bytes,
        )
    };
    (read == 0).then_some(number as u64)
}

/// The cores the chip really has: the `RelationProcessorCore` entries of the processor information.
#[cfg(windows)]
fn physical_core_count() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformation, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
    };
    let entry = std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    let mut needed = 0u32;
    // SAFETY: a length-only probe - a null buffer with a zero length is what this call documents for it.
    if unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut needed) } != 0 || needed == 0 {
        return None;
    }
    let mut rows: Vec<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> = Vec::with_capacity(needed as usize / entry);
    let mut size = needed;
    // SAFETY: `rows` has reserved room for `size / entry` entries and `size` says how many bytes are asked for.
    if unsafe { GetLogicalProcessorInformation(rows.as_mut_ptr(), &mut size) } == 0 {
        return None;
    }
    let written = ((size as usize) / entry).min(rows.capacity());
    // SAFETY: the call reported writing `written` entries into the reserved room.
    unsafe { rows.set_len(written) };
    (rows.iter().any(|row| row.Relationship == RelationProcessorCore))
        .then(|| rows.iter().filter(|row| row.Relationship == RelationProcessorCore).count() as u64)
}

#[cfg(unix)]
fn model_name(cpuinfo: &str) -> Option<&str> {
    cpuinfo
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(key, _)| key.trim() == "model name")
        .map(|(_, value)| value.trim())
}

#[cfg(unix)]
fn logical_cores(cpuinfo: &str) -> Option<u64> {
    let seen = cpuinfo.lines().filter(|line| line.trim_start().starts_with("processor")).count();
    (seen > 0).then_some(seen as u64)
}

/// Distinct (physical id, core id) pairs: the cores the chip really has, not the threads it shows.
#[cfg(unix)]
fn physical_cores(cpuinfo: &str) -> Option<u64> {
    let mut cores = std::collections::BTreeSet::new();
    let (mut package, mut core) = (None, None);
    for line in cpuinfo.lines() {
        let Some((key, value)) = line.split_once(':') else { continue };
        match key.trim() {
            "physical id" => package = value.trim().to_owned().into(),
            "core id" => core = value.trim().to_owned().into(),
            _ => {}
        }
        if let (Some(p), Some(c)) = (&package, &core) {
            cores.insert((p.clone(), c.clone()));
            package = None;
            core = None;
        }
    }
    (!cores.is_empty()).then_some(cores.len() as u64)
}

/// The cores this process may actually run on (`Cpus_allowed_list`), which is what a profile pinning the
/// engine changes.
#[cfg(unix)]
fn allowed_cores() -> Option<u64> {
    let status = read("/proc/self/status")?;
    let line = status.lines().find(|line| line.starts_with("Cpus_allowed_list:"))?;
    count_core_list(line.split_once(':')?.1.trim())
}

/// How many cores a Linux core list names: `0-7,16-23` is 16.
#[cfg(unix)]
fn count_core_list(list: &str) -> Option<u64> {
    if list.is_empty() {
        return None;
    }
    let mut total = 0u64;
    for part in list.split(',') {
        let (from, to) = match part.split_once('-') {
            Some(pair) => pair,
            None => (part, part),
        };
        let (Ok(from), Ok(to)) = (from.trim().parse::<u64>(), to.trim().parse::<u64>()) else {
            return None;
        };
        if to < from {
            return None;
        }
        total += to - from + 1;
    }
    Some(total)
}

/// The affinity mask of this process: the cores the kernel will schedule it on.
#[cfg(windows)]
fn allowed_cores() -> Option<u64> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut process_mask, mut system_mask) = (0usize, 0usize);
    // SAFETY: two counters we own, for the process the call is asked about (this one).
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) } == 0 {
        return None;
    }
    Some(u64::from(process_mask.count_ones()))
}

#[cfg(not(any(unix, windows)))]
fn allowed_cores() -> Option<u64> {
    None
}

/// RAM total and swap total in bytes, from what the operating system says about itself.
#[cfg(unix)]
fn memory_totals() -> (Option<u64>, Option<u64>) {
    (meminfo_value("MemTotal"), meminfo_value("SwapTotal"))
}

/// The same on Windows. The commit limit counts physical RAM as well, so the page file's own total is the
/// limit minus the RAM.
#[cfg(windows)]
fn memory_totals() -> (Option<u64>, Option<u64>) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `status` is a zeroed struct of exactly the type the call fills, and `dwLength` says how big it is.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return (None, None);
    }
    (Some(status.ullTotalPhys), status.ullTotalPageFile.checked_sub(status.ullTotalPhys))
}

#[cfg(not(any(unix, windows)))]
fn memory_totals() -> (Option<u64>, Option<u64>) {
    (None, None)
}

/// A line of `/proc/meminfo` in bytes.
#[cfg(unix)]
fn meminfo_value(key: &str) -> Option<u64> {
    let text = read("/proc/meminfo")?;
    let line = text.lines().find(|line| line.starts_with(key))?;
    let kib = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(kib * 1024)
}

fn available_parallelism() -> Option<u64> {
    std::thread::available_parallelism().ok().map(|n| n.get() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block is never empty on a host this build runs on: it always says what the operating system is, and
    /// what no source reports stays the word "not reported" rather than becoming a zero.
    #[test]
    fn the_machine_block_names_the_operating_system_on_every_host() {
        let info = system();
        assert_ne!(info.os, Label::absent(), "the block always names the operating system");
        assert_eq!(info.gpu_name, Label::absent(), "the board is the engine's to name, not the machine's");
    }

    #[cfg(unix)]
    #[test]
    fn a_core_list_counts_the_cores_it_names() {
        assert_eq!(count_core_list("0-7"), Some(8));
        assert_eq!(count_core_list("0-7,16-23"), Some(16));
        assert_eq!(count_core_list("3"), Some(1));
        assert_eq!(count_core_list(""), None);
        assert_eq!(count_core_list("7-0"), None);
        assert_eq!(count_core_list("x"), None);
    }

    #[cfg(unix)]
    #[test]
    fn the_cpuinfo_of_a_real_host_gives_its_model_and_its_cores() {
        let text = "processor\t: 0\nmodel name\t: Intel(R) Core(TM) i7-12700H\nphysical id\t: 0\ncore id\t: 0\n\
            processor\t: 1\nmodel name\t: Intel(R) Core(TM) i7-12700H\nphysical id\t: 0\ncore id\t: 0\n";
        assert_eq!(model_name(text), Some("Intel(R) Core(TM) i7-12700H"));
        assert_eq!(logical_cores(text), Some(2));
        assert_eq!(physical_cores(text), Some(1));
    }
}
