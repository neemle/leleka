//! Moved out of the parent module by STRA-338: fn available_memory, impl OriginalFileExpertSource, impl OriginalFileStreamSource.

#[allow(unused_imports)]
use super::*;

#[cfg(unix)]
pub(super) fn available_memory() -> Result<usize> {
    use std::{
        io::Read,
        path::{Path, PathBuf},
    };
    fn text(p: &Path) -> Result<String> {
        let f = std::fs::File::open(p).map_err(|_| Error::BudgetExceeded)?;
        let mut s = String::new();
        f.take(65537)
            .read_to_string(&mut s)
            .map_err(|_| Error::BudgetExceeded)?;
        if s.len() > 65536 {
            return Err(Error::BudgetExceeded);
        }
        Ok(s)
    }
    fn value(p: &Path) -> Result<u64> {
        let s = text(p)?;
        let mut f = s.split_ascii_whitespace();
        let n = f
            .next()
            .and_then(|n| n.parse::<u64>().ok())
            .ok_or(Error::BudgetExceeded)?;
        if f.next().is_some() {
            return Err(Error::BudgetExceeded);
        }
        Ok(n)
    }
    let info = text(Path::new("/proc/meminfo"))?;
    let mut bytes = 0u64;
    for l in info.lines() {
        let mut f = l.split_ascii_whitespace();
        if f.next() == Some("MemAvailable:") {
            let n = f
                .next()
                .and_then(|n| n.parse::<u64>().ok())
                .ok_or(Error::BudgetExceeded)?;
            if f.next() != Some("kB") {
                return Err(Error::BudgetExceeded);
            }
            bytes = n.checked_mul(1024).ok_or(Error::BudgetExceeded)?;
        }
    }
    if bytes == 0 {
        return Err(Error::BudgetExceeded);
    }
    let groups = text(Path::new("/proc/self/cgroup"))?;
    let root = Path::new("/sys/fs/cgroup");
    let mut resolved = false;
    for line in groups.lines() {
        let Some(relative) = line.strip_prefix("0::/") else {
            continue;
        };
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
        resolved = true;
        loop {
            let cap = text(&path.join("memory.max"));
            let current = value(&path.join("memory.current"));
            match (cap, current) {
                (Ok(cap), Ok(current)) => {
                    let cap = cap.trim();
                    if cap != "max" {
                        let limit = cap.parse::<u64>().map_err(|_| Error::BudgetExceeded)?;
                        let stat = text(&path.join("memory.stat"))?;
                        let mut inactive = None;
                        let mut dirty = None;
                        let mut writeback = None;
                        for l in stat.lines() {
                            let mut f = l.split_ascii_whitespace();
                            let k = f.next().ok_or(Error::BudgetExceeded)?;
                            let n = f
                                .next()
                                .and_then(|n| n.parse::<u64>().ok())
                                .ok_or(Error::BudgetExceeded)?;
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
                        let reclaim = inactive
                            .ok_or(Error::BudgetExceeded)?
                            .min(current)
                            .saturating_sub(dirty.ok_or(Error::BudgetExceeded)?)
                            .saturating_sub(writeback.ok_or(Error::BudgetExceeded)?);
                        let available = limit.saturating_sub(current - reclaim);
                        bytes = bytes.min(available);
                    }
                }
                _ => {
                    if path != root
                        || path.join("memory.max").exists()
                        || !path.join("cgroup.controllers").exists()
                    {
                        return Err(Error::BudgetExceeded);
                    }
                }
            }
            if path == root {
                break;
            }
            if !path.pop() || !path.starts_with(root) {
                return Err(Error::BudgetExceeded);
            }
        }
    }
    if !resolved {
        return Err(Error::BudgetExceeded);
    }
    usize::try_from(bytes).map_err(|_| Error::BudgetExceeded)
}
impl<'ctx> OriginalFileExpertSource<'ctx> {
    pub(crate) fn stream_source(
        &self,
        l: usize,
        e: usize,
    ) -> Result<OriginalFileStreamSource<'_, 'ctx>> {
        self.live()?;
        key(l, e)?;
        if self.transient(l, e) {
            return Ok(OriginalFileStreamSource::Transient {
                source: self,
                layer: l,
                expert: e,
                parts: self.parts(l, e)?,
            });
        }
        let blob = self.blob(l, e)?;
        if blob.pinned() {
            Ok(OriginalFileStreamSource::Pinned(blob))
        } else {
            Ok(OriginalFileStreamSource::Durable(blob))
        }
    }
}
impl OriginalFileStreamSource<'_, '_> {
    pub(crate) fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::Pinned(b) | Self::Durable(b) => b.validate_context(context),
            Self::Transient { source, .. } => source.validate_context(context),
        }
    }
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Pinned(b) | Self::Durable(b) => b.bytes.len(),
            Self::Transient { source, layer, .. } => source.layer_bytes[*layer],
        }
    }
    pub(crate) fn copy_to(&self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.bytes() {
            return Err(Error::InvalidSize);
        }
        match self {
            Self::Pinned(b) | Self::Durable(b) => {
                out.copy_from_slice(b.bytes);
                Ok(())
            }
            Self::Transient {
                source,
                layer,
                expert,
                ..
            } => source.copy_blob(*layer, *expert, out),
        }
    }
    pub(crate) fn raw_parts(&self) -> Option<[&[u8]; 3]> {
        match self {
            Self::Transient { parts, .. } => Some(*parts),
            _ => None,
        }
    }
    pub(crate) fn durable_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Pinned(b) | Self::Durable(b) => Some(b.bytes),
            _ => None,
        }
    }
    pub(crate) fn directly_pinned(&self) -> bool {
        matches!(self, Self::Pinned(_))
    }
}
