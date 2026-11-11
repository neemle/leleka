//! Pure parsers for the kernel text interfaces the memory governor reads: `/proc/meminfo`, `/proc/self/status`,
//! `/proc/self/limits`, `/proc/self/smaps`, `/proc/vmstat`, `/proc/pressure/memory` and the cgroup v2 files.
//!
//! Every parser takes text, never touches the file system, allocates only what it returns and treats malformed input
//! as "unknown" (`None`) rather than as zero: a governor that read a missing number as 0 would either shed everything
//! or admit everything. They are the part of the crate that runs under Miri.

const KIB: u64 = 1024;

fn kib(value: &str, unit: Option<&str>) -> Option<u64> {
    let n: u64 = value.parse().ok()?;
    match unit {
        Some("kB") => n.checked_mul(KIB),
        None => Some(n),
        Some(_) => None,
    }
}

/// `/proc/meminfo`, in bytes. A field the kernel did not print is `None`.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct MemInfo {
    pub mem_total: Option<u64>,
    pub mem_free: Option<u64>,
    pub mem_available: Option<u64>,
    pub buffers: Option<u64>,
    pub cached: Option<u64>,
    pub swap_cached: Option<u64>,
    pub swap_total: Option<u64>,
    pub swap_free: Option<u64>,
    pub shmem: Option<u64>,
    pub mlocked: Option<u64>,
    pub unevictable: Option<u64>,
    pub anon_pages: Option<u64>,
    pub active_file: Option<u64>,
    pub inactive_file: Option<u64>,
    pub hugetlb: Option<u64>,
    pub hugepages_total: Option<u64>,
    pub hugepage_size: Option<u64>,
}

/// The `/proc/meminfo` keys of [`MemInfo`] and where each one lives.
type MemInfoSlot = fn(&mut MemInfo) -> &mut Option<u64>;
const MEMINFO_FIELDS: [(&str, MemInfoSlot); 17] = [
    ("MemTotal", |i| &mut i.mem_total),
    ("MemFree", |i| &mut i.mem_free),
    ("MemAvailable", |i| &mut i.mem_available),
    ("Buffers", |i| &mut i.buffers),
    ("Cached", |i| &mut i.cached),
    ("SwapCached", |i| &mut i.swap_cached),
    ("SwapTotal", |i| &mut i.swap_total),
    ("SwapFree", |i| &mut i.swap_free),
    ("Shmem", |i| &mut i.shmem),
    ("Mlocked", |i| &mut i.mlocked),
    ("Unevictable", |i| &mut i.unevictable),
    ("AnonPages", |i| &mut i.anon_pages),
    ("Active(file)", |i| &mut i.active_file),
    ("Inactive(file)", |i| &mut i.inactive_file),
    ("Hugetlb", |i| &mut i.hugetlb),
    ("HugePages_Total", |i| &mut i.hugepages_total),
    ("Hugepagesize", |i| &mut i.hugepage_size),
];

/// The keys the governor decides on: a duplicated or malformed one makes the field unknown.
const POISONABLE: [&str; 6] = ["MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree", "Shmem"];

fn meminfo_slot<'a>(info: &'a mut MemInfo, key: &str) -> Option<&'a mut Option<u64>> {
    MEMINFO_FIELDS.iter().find(|(name, _)| *name == key).map(|(_, slot)| slot(info))
}

/// Parse `/proc/meminfo` text. A duplicated key makes that field unknown (never "the last one wins").
pub fn parse_meminfo(text: &str) -> MemInfo {
    let mut info = MemInfo::default();
    let mut seen: Vec<&str> = Vec::new();
    let mut poisoned: Vec<&str> = Vec::new();
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let mut fields = rest.split_ascii_whitespace();
        let (Some(value), unit) = (fields.next(), fields.next()) else { continue };
        if fields.next().is_some() || seen.contains(&key) {
            poisoned.push(key);
            continue;
        }
        seen.push(key);
        let Some(slot) = meminfo_slot(&mut info, key) else { continue };
        *slot = if key == "HugePages_Total" { value.parse().ok() } else { kib(value, unit) };
    }
    for key in poisoned.into_iter().filter(|key| POISONABLE.contains(key)) {
        if let Some(slot) = meminfo_slot(&mut info, key) {
            *slot = None;
        }
    }
    info
}

/// `/proc/self/status` memory and task fields, in bytes (counts for threads).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct ProcStatus {
    pub vm_rss: Option<u64>,
    pub vm_hwm: Option<u64>,
    pub vm_swap: Option<u64>,
    /// Locked with `mlock` (`VmLck`).
    pub vm_lck: Option<u64>,
    /// Long-term pinned by drivers (`VmPin`, `cuMemHostRegister`/`cuMemHostAlloc` pages).
    pub vm_pin: Option<u64>,
    pub rss_anon: Option<u64>,
    pub rss_file: Option<u64>,
    pub rss_shmem: Option<u64>,
    pub threads: Option<u64>,
    /// `CapEff` bitmask (bit 14 is CAP_IPC_LOCK: mlock without the RLIMIT_MEMLOCK ceiling).
    pub cap_eff: Option<u64>,
}

fn status_slot<'a>(status: &'a mut ProcStatus, key: &str) -> Option<&'a mut Option<u64>> {
    match key {
        "VmRSS" => Some(&mut status.vm_rss),
        "VmHWM" => Some(&mut status.vm_hwm),
        "VmSwap" => Some(&mut status.vm_swap),
        "VmLck" => Some(&mut status.vm_lck),
        "VmPin" => Some(&mut status.vm_pin),
        "RssAnon" => Some(&mut status.rss_anon),
        "RssFile" => Some(&mut status.rss_file),
        "RssShmem" => Some(&mut status.rss_shmem),
        _ => None,
    }
}

pub fn parse_status(text: &str) -> ProcStatus {
    let mut status = ProcStatus::default();
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let mut fields = rest.split_ascii_whitespace();
        let (Some(value), unit) = (fields.next(), fields.next()) else { continue };
        match key {
            "Threads" => status.threads = value.parse().ok(),
            "CapEff" => status.cap_eff = u64::from_str_radix(value, 16).ok(),
            _ => {
                if let Some(slot) = status_slot(&mut status, key) {
                    *slot = kib(value, unit);
                }
            }
        }
    }
    status
}

/// `Max locked memory` of `/proc/self/limits`: (soft, hard), `u64::MAX` = unlimited.
pub fn parse_memlock_limit(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().find(|l| l.starts_with("Max locked memory"))?;
    let rest = line["Max locked memory".len()..].split_ascii_whitespace().collect::<Vec<_>>();
    let value = |s: &str| if s == "unlimited" { Some(u64::MAX) } else { s.parse::<u64>().ok() };
    let (soft, hard) = (value(rest.first()?)?, value(rest.get(1)?)?);
    Some((soft, hard))
}

/// One `some`/`full` line of a PSI file.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct PsiLine {
    pub avg10: f64,
    pub avg60: f64,
    pub avg300: f64,
    pub total_us: u64,
}

/// `/proc/pressure/memory` (or a cgroup's `memory.pressure`).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Psi {
    pub some: PsiLine,
    pub full: PsiLine,
}

/// One `key=value` field of a PSI line: `Some(false)` for a key that is not read, `None` for a malformed number.
fn psi_field(line: &mut PsiLine, key: &str, value: &str) -> Option<bool> {
    match key {
        "avg10" => line.avg10 = value.parse().ok()?,
        "avg60" => line.avg60 = value.parse().ok()?,
        "avg300" => line.avg300 = value.parse().ok()?,
        "total" => line.total_us = value.parse().ok()?,
        _ => return Some(false),
    }
    Some(true)
}

/// The fields after `some` / `full`: all four of avg10, avg60, avg300 and total, with finite averages.
fn parse_psi_line<'a>(fields: impl Iterator<Item = &'a str>) -> Option<PsiLine> {
    let mut parsed = PsiLine::default();
    let mut complete = 0;
    for field in fields {
        let (key, value) = field.split_once('=')?;
        complete += usize::from(psi_field(&mut parsed, key, value)?);
    }
    let finite = parsed.avg10.is_finite() && parsed.avg60.is_finite() && parsed.avg300.is_finite();
    (complete == 4 && finite).then_some(parsed)
}

pub fn parse_psi(text: &str) -> Option<Psi> {
    let mut psi = Psi::default();
    let (mut some, mut full) = (false, false);
    for line in text.lines() {
        let mut fields = line.split_ascii_whitespace();
        let kind = fields.next()?;
        let parsed = parse_psi_line(fields)?;
        match kind {
            "some" => (psi.some, some) = (parsed, true),
            "full" => (psi.full, full) = (parsed, true),
            _ => return None,
        }
    }
    (some && full).then_some(psi)
}

/// `key value` files (`memory.stat`, `memory.events`, `/proc/vmstat`): the value of `wanted`, if printed exactly once.
pub fn flat_keyed(text: &str, wanted: &str) -> Option<u64> {
    let mut found = None;
    for line in text.lines() {
        let mut fields = line.split_ascii_whitespace();
        if fields.next() == Some(wanted) {
            if found.is_some() {
                return None;
            }
            let value = fields.next()?.parse::<u64>().ok()?;
            if fields.next().is_some() {
                return None;
            }
            found = Some(value);
        }
    }
    found
}

/// A cgroup v2 limit file: `max` = no limit (`None` inside `Some`), a number, or unreadable (`None`).
pub fn parse_cgroup_limit(text: &str) -> Option<Option<u64>> {
    let t = text.trim();
    if t == "max" {
        return Some(None);
    }
    t.parse::<u64>().ok().map(Some)
}

/// The unified (v2) hierarchy path of `/proc/self/cgroup`: the line `0::/path`.
pub fn parse_cgroup_path(text: &str) -> Option<String> {
    text.lines().find_map(|l| l.strip_prefix("0::")).map(|p| p.trim().to_owned())
}

/// The `memory` controller line of a cgroup v1 (or hybrid) `/proc/self/cgroup`: `5:memory:/path`.
pub fn parse_cgroup_v1_memory_path(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let (_id, controllers, path) = (parts.next()?, parts.next()?, parts.next()?);
        controllers.split(',').any(|c| c == "memory").then(|| path.trim().to_owned())
    })
}

/// `memory.events` counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct CgroupEvents {
    pub low: u64,
    pub high: u64,
    pub max: u64,
    pub oom: u64,
    pub oom_kill: u64,
}

pub fn parse_cgroup_events(text: &str) -> Option<CgroupEvents> {
    Some(CgroupEvents {
        low: flat_keyed(text, "low")?,
        high: flat_keyed(text, "high")?,
        max: flat_keyed(text, "max")?,
        oom: flat_keyed(text, "oom")?,
        oom_kill: flat_keyed(text, "oom_kill")?,
    })
}

/// One mapping of `/proc/self/smaps`, bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct SmapsEntry {
    pub start: u64,
    pub end: u64,
    pub perms: String,
    pub path: String,
    pub size: u64,
    pub rss: u64,
    pub swap: u64,
    pub locked: u64,
    pub shmem_pmd_mapped: u64,
}

/// A mapping header line: `start-end perms offset dev inode [path...]`.
fn is_smaps_header(line: &str) -> bool {
    let first = line.split_ascii_whitespace().next().unwrap_or("");
    first.contains('-') && first.chars().all(|c| c.is_ascii_hexdigit() || c == '-') && !first.ends_with(':')
}

/// The entry a header line opens; `None` for a malformed range.
fn parse_smaps_header(line: &str) -> Option<SmapsEntry> {
    let mut fields = line.split_ascii_whitespace();
    let range = fields.next().unwrap_or("");
    let perms = fields.next().unwrap_or("").to_owned();
    // offset dev inode [path...]
    let _offset = fields.next();
    let _dev = fields.next();
    let _inode = fields.next();
    let path = fields.collect::<Vec<_>>().join(" ");
    let (a, b) = range.split_once('-')?;
    let (Ok(start), Ok(end)) = (u64::from_str_radix(a, 16), u64::from_str_radix(b, 16)) else { return None };
    Some(SmapsEntry { start, end, perms, path, ..SmapsEntry::default() })
}

/// A `Key: value kB` counter line of the current entry; anything else is skipped.
fn apply_smaps_counter(entry: &mut SmapsEntry, line: &str) {
    let Some((key, rest)) = line.split_once(':') else { return };
    let mut fields = rest.split_ascii_whitespace();
    let (Some(value), unit) = (fields.next(), fields.next()) else { return };
    let Some(bytes) = kib(value, unit) else { return };
    match key {
        "Size" => entry.size = bytes,
        "Rss" => entry.rss = bytes,
        "Swap" => entry.swap = bytes,
        "Locked" => entry.locked = bytes,
        "ShmemPmdMapped" => entry.shmem_pmd_mapped = bytes,
        _ => {}
    }
}

/// Parse `/proc/self/smaps`. A malformed header or counter line stops the entry (never fabricates numbers).
pub fn parse_smaps(text: &str) -> Vec<SmapsEntry> {
    let mut entries: Vec<SmapsEntry> = Vec::new();
    for line in text.lines() {
        if is_smaps_header(line) {
            entries.extend(parse_smaps_header(line));
        } else if let Some(entry) = entries.last_mut() {
            apply_smaps_counter(entry, line);
        }
    }
    entries
}

#[cfg(test)]
mod tests;
