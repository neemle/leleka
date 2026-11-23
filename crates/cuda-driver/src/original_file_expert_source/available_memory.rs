//! Host memory available to the file expert source on Unix: MemAvailable from /proc/meminfo, lowered by the cgroup
//! memory limits of the process and its ancestors, so budget checks respect containers; any parse failure is an error.

#[cfg(unix)]
use super::{Error, Result};

#[cfg(unix)]
use std::path::{Path, PathBuf};

#[cfg(unix)]
pub(super) fn available_memory() -> Result<usize> {
    let bytes = meminfo_available()?;
    let bytes = cgroup_limited(bytes)?;
    usize::try_from(bytes).map_err(|_| Error::BudgetExceeded)
}
#[cfg(unix)]
fn text(p: &Path) -> Result<String> {
    use std::io::Read;
    let f = std::fs::File::open(p).map_err(|_| Error::BudgetExceeded)?;
    let mut s = String::new();
    f.take(65537).read_to_string(&mut s).map_err(|_| Error::BudgetExceeded)?;
    if s.len() > 65536 {
        return Err(Error::BudgetExceeded);
    }
    Ok(s)
}
#[cfg(unix)]
fn value(p: &Path) -> Result<u64> {
    let s = text(p)?;
    let mut f = s.split_ascii_whitespace();
    let n = f.next().and_then(|n| n.parse::<u64>().ok()).ok_or(Error::BudgetExceeded)?;
    if f.next().is_some() {
        return Err(Error::BudgetExceeded);
    }
    Ok(n)
}
/// `MemAvailable` of /proc/meminfo in bytes.
#[cfg(unix)]
fn meminfo_available() -> Result<u64> {
    let info = text(Path::new("/proc/meminfo"))?;
    let mut bytes = 0u64;
    for l in info.lines() {
        let mut f = l.split_ascii_whitespace();
        if f.next() == Some("MemAvailable:") {
            let n = f.next().and_then(|n| n.parse::<u64>().ok()).ok_or(Error::BudgetExceeded)?;
            if f.next() != Some("kB") {
                return Err(Error::BudgetExceeded);
            }
            bytes = n.checked_mul(1024).ok_or(Error::BudgetExceeded)?;
        }
    }
    if bytes == 0 {
        return Err(Error::BudgetExceeded);
    }
    Ok(bytes)
}
/// Tightens `bytes` by the limit of every cgroup-v2 ancestor of this process.
#[cfg(unix)]
fn cgroup_limited(mut bytes: u64) -> Result<u64> {
    let groups = text(Path::new("/proc/self/cgroup"))?;
    let root = Path::new("/sys/fs/cgroup");
    let mut resolved = false;
    for line in groups.lines() {
        let Some(relative) = line.strip_prefix("0::/") else {
            continue;
        };
        let path = cgroup_path(root, relative)?;
        resolved = true;
        bytes = ancestor_limited(path, root, bytes)?;
    }
    if !resolved {
        return Err(Error::BudgetExceeded);
    }
    Ok(bytes)
}
/// The directory of cgroup `relative` below `root`; refuses anything that escapes it.
#[cfg(unix)]
fn cgroup_path(root: &Path, relative: &str) -> Result<PathBuf> {
    let mut path = PathBuf::from(root);
    for c in Path::new(relative).components() {
        match c {
            std::path::Component::Normal(n) => path.push(n),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !path.pop() || !path.starts_with(root) {
                    return Err(Error::BudgetExceeded);
                }
            }
            _ => return Err(Error::BudgetExceeded),
        }
    }
    if !path.is_dir() || !path.starts_with(root) {
        return Err(Error::BudgetExceeded);
    }
    Ok(path)
}
/// Walks from `path` up to `root`, taking the tightest available memory on the way.
#[cfg(unix)]
fn ancestor_limited(mut path: PathBuf, root: &Path, mut bytes: u64) -> Result<u64> {
    loop {
        let cap = text(&path.join("memory.max"));
        let current = value(&path.join("memory.current"));
        match (cap, current) {
            (Ok(cap), Ok(current)) => {
                if let Some(available) = cgroup_available(&path, &cap, current)? {
                    bytes = bytes.min(available);
                }
            }
            _ => require_unlimited_root(&path, root)?,
        }
        if path == root {
            break;
        }
        if !path.pop() || !path.starts_with(root) {
            return Err(Error::BudgetExceeded);
        }
    }
    Ok(bytes)
}
/// A cgroup without readable limits is acceptable only as the root with no `memory.max` and with controllers.
#[cfg(unix)]
fn require_unlimited_root(path: &Path, root: &Path) -> Result<()> {
    if path != root || path.join("memory.max").exists() || !path.join("cgroup.controllers").exists() {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
/// Memory still available under one cgroup's limit, with reclaimable page cache counted free; `None` if unlimited.
#[cfg(unix)]
fn cgroup_available(path: &Path, cap: &str, current: u64) -> Result<Option<u64>> {
    let cap = cap.trim();
    if cap == "max" {
        return Ok(None);
    }
    let limit = cap.parse::<u64>().map_err(|_| Error::BudgetExceeded)?;
    let stat = text(&path.join("memory.stat"))?;
    let (inactive, dirty, writeback) = parse_memory_stat(&stat)?;
    let reclaim = inactive
        .ok_or(Error::BudgetExceeded)?
        .min(current)
        .saturating_sub(dirty.ok_or(Error::BudgetExceeded)?)
        .saturating_sub(writeback.ok_or(Error::BudgetExceeded)?);
    Ok(Some(limit.saturating_sub(current - reclaim)))
}
/// The inactive-file, dirty and writeback page counters of a memory.stat; a repeated key is refused.
#[cfg(unix)]
fn parse_memory_stat(stat: &str) -> Result<(Option<u64>, Option<u64>, Option<u64>)> {
    let mut inactive = None;
    let mut dirty = None;
    let mut writeback = None;
    for l in stat.lines() {
        let mut f = l.split_ascii_whitespace();
        let k = f.next().ok_or(Error::BudgetExceeded)?;
        let n = f.next().and_then(|n| n.parse::<u64>().ok()).ok_or(Error::BudgetExceeded)?;
        if f.next().is_some() {
            return Err(Error::BudgetExceeded);
        }
        let dest = match k {
            "inactive_file" => Some(&mut inactive),
            "file_dirty" => Some(&mut dirty),
            "file_writeback" => Some(&mut writeback),
            _ => None,
        };
        if let Some(d) = dest {
            if d.replace(n).is_some() {
                return Err(Error::BudgetExceeded);
            }
        }
    }
    Ok((inactive, dirty, writeback))
}
