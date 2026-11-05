//! Moved out of the parent module by STRA-338: impl OriginalStagerOptions, impl OriginalStagerJob, impl Source.

#[allow(unused_imports)]
use super::*;

impl OriginalStagerOptions {
    pub fn from_environment() -> Self {
        fn atoi(text: &str) -> i32 {
            let mut b = text.trim_start().bytes().peekable();
            let negative = b.peek() == Some(&b'-');
            if b.peek().is_some_and(|c| *c == b'-' || *c == b'+') {
                b.next();
            }
            let mut value = 0i32;
            while let Some(c @ b'0'..=b'9') = b.next() {
                value = value.saturating_mul(10).saturating_add(i32::from(c - b'0'));
            }
            if negative {
                value.saturating_neg()
            } else {
                value
            }
        }
        Self {
            ring_override: std::env::var("STRATA_STAGER_RING")
                .ok()
                .as_deref()
                .map(atoi),
            thread_override: std::env::var("STRATA_STAGER_THREADS")
                .ok()
                .as_deref()
                .map(atoi),
        }
    }
    pub(super) fn dimensions(self) -> (usize, usize) {
        let hw = thread::available_parallelism().map_or(1, usize::from);
        (
            self.ring_override.unwrap_or(16).clamp(2, 256) as usize,
            self.thread_override
                .map_or((hw / 4).clamp(2, 4), |t| t.clamp(1, 32) as usize),
        )
    }
}
impl OriginalStagerJob {
    pub fn new(spans: [ResidentExpertBankSpan; 3]) -> Self {
        Self {
            spans: Some(spans),
            file: None,
        }
    }
    pub fn layer(&self) -> Result<u8> {
        if let Some((layer, _)) = self.file {
            return Ok(layer);
        }
        match self.spans.as_ref().ok_or(Error::InvalidQwenShape)?[0].role() {
            TensorRole::Layer { layer, .. } => Ok(layer),
            _ => Err(Error::InvalidQwenShape),
        }
    }
    pub fn expert(&self) -> u32 {
        self.file.map_or_else(
            || self.spans.as_ref().map_or(512, |s| s[0].expert()),
            |(_, e)| e,
        )
    }
}
impl Source {
    pub(super) fn charge(&self) -> u64 {
        self.lease.as_ref().map_or_else(
            || {
                self.file.as_ref().map_or(0, |f| {
                    (f.lease.metadata_bytes() as u64)
                        .saturating_add(std::mem::size_of::<FileSource>() as u64)
                        .saturating_add((2 * std::mem::size_of::<usize>()) as u64)
                })
            },
            ResidentExpertBankLease::charged_source_bytes,
        )
    }
    pub(super) fn raw_at(&self, layer: u8, expert: u32, capacity: usize) -> Result<abi::CopyJob> {
        if layer >= 48 || expert >= 512 {
            return Err(Error::InvalidSize);
        }
        let roles = [
            LayerRole::FfnGateExperts,
            LayerRole::FfnUpExperts,
            LayerRole::FfnDownExperts,
        ];
        let mut parts: [&[u8]; 3] = [&[]; 3];
        for (i, r) in roles.into_iter().enumerate() {
            if let Some(file) = &self.file {
                let m = file
                    .lease
                    .member(layer, r)
                    .map_err(|_| Error::InvalidSize)?;
                let offset = (expert as u64)
                    .checked_mul(m.expert_bytes() as u64)
                    .ok_or(Error::InvalidSize)?;
                parts[i] = file.map.part(
                    m.absolute_start()
                        .checked_add(offset)
                        .ok_or(Error::InvalidSize)?,
                    m.expert_bytes(),
                )?;
            } else {
                let m = self
                    .members
                    .get(usize::from(layer) * 3 + i)
                    .ok_or(Error::InvalidSize)?;
                if m.role() != (TensorRole::Layer { layer, role: r }) {
                    return Err(Error::InvalidQwenShape);
                }
                let n = m.bytes().len() / 512;
                let first = (expert as usize).checked_mul(n).ok_or(Error::InvalidSize)?;
                parts[i] = m.bytes().get(first..first + n).ok_or(Error::InvalidSize)?;
            }
        }
        abi::CopyJob::from_slices(parts, capacity)
    }
    pub(super) fn validate(&self) -> Result<usize> {
        if let Some(f) = &self.file {
            f.lease.validate_current().map_err(|_| Error::InvalidSize)?;
            let mut maximum = 0;
            for l in 0..48u8 {
                let mut n = 0usize;
                for r in [
                    LayerRole::FfnGateExperts,
                    LayerRole::FfnUpExperts,
                    LayerRole::FfnDownExperts,
                ] {
                    n = n
                        .checked_add(
                            f.lease
                                .member(l, r)
                                .map_err(|_| Error::InvalidSize)?
                                .expert_bytes(),
                        )
                        .ok_or(Error::InvalidSize)?;
                }
                maximum = maximum.max(n);
            }
            return Ok(maximum);
        }
        if self.lease.as_ref().ok_or(Error::InvalidSize)?.bank_count() != 144
            || self.members.len() != 144
            || self.members.capacity() > 144
        {
            return Err(Error::InvalidQwenShape);
        }
        let mut maximum = 0usize;
        for layer in 0..48u8 {
            let mut bytes = 0usize;
            for (index, role) in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ]
            .into_iter()
            .enumerate()
            {
                let m = &self.members[usize::from(layer) * 3 + index];
                if m.role() != (TensorRole::Layer { layer, role })
                    || !m.belongs_to_lease(self.lease.as_ref().ok_or(Error::InvalidSize)?)
                    || m.bytes().is_empty()
                    || m.bytes().len() % 512 != 0
                {
                    return Err(Error::InvalidQwenShape);
                }
                bytes = bytes
                    .checked_add(m.bytes().len() / 512)
                    .ok_or(Error::InvalidSize)?;
            }
            maximum = maximum.max(bytes);
        }
        Ok(maximum)
    }
    pub(super) fn job(&self, j: &OriginalStagerJob, capacity: usize) -> Result<abi::CopyJob> {
        let layer = j.layer()?;
        let expert = j.expert();
        if let Some(file) = &self.file {
            if j.file != Some((layer, expert)) || layer >= 48 || expert >= 512 {
                return Err(Error::InvalidSize);
            }
            let roles = [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ];
            let mut parts: [&[u8]; 3] = [&[]; 3];
            for (i, r) in roles.into_iter().enumerate() {
                let m = file
                    .lease
                    .member(layer, r)
                    .map_err(|_| Error::InvalidSize)?;
                let absolute = m
                    .absolute_start()
                    .checked_add(
                        (expert as u64)
                            .checked_mul(m.expert_bytes() as u64)
                            .ok_or(Error::InvalidSize)?,
                    )
                    .ok_or(Error::InvalidSize)?;
                parts[i] = file.map.part(absolute, m.expert_bytes())?;
            }
            return abi::CopyJob::from_slices(parts, capacity);
        }
        if layer >= 48 || expert >= 512 {
            return Err(Error::InvalidQwenShape);
        }
        let spans = j.spans.as_ref().ok_or(Error::InvalidSize)?;
        for (i, span) in spans.iter().enumerate() {
            let member = &self.members[usize::from(layer) * 3 + i];
            let bytes = member.bytes().len() / 512;
            if !span.belongs_to(member)
                || span.role() != member.role()
                || span.expert() != expert
                || span.bytes().len() != bytes
                || span.offset()
                    != bytes
                        .checked_mul(expert as usize)
                        .ok_or(Error::InvalidSize)?
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        abi::CopyJob::from_slices(
            [spans[0].bytes(), spans[1].bytes(), spans[2].bytes()],
            capacity,
        )
    }
}
