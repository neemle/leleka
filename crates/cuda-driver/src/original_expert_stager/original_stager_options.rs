//! Stager configuration and its source: ring/thread sizing from LELEKA_STAGER_* settings, the job type naming one
//! layer and expert, and how a bank or file source validates itself and turns a job into a raw copy job.

use super::{
    Error, FileSource, LayerRole, MAX_EXPERTS, MAX_LAYERS, OriginalStagerJob, OriginalStagerOptions,
    ResidentExpertBankLease, ResidentExpertBankMember, ResidentExpertBankSpan, Result, Source, TensorRole, abi, thread,
};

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
            if negative { value.saturating_neg() } else { value }
        }
        Self {
            ring_override: crate::settings::var("LELEKA_STAGER_RING").ok().as_deref().map(atoi),
            thread_override: crate::settings::var("LELEKA_STAGER_THREADS").ok().as_deref().map(atoi),
        }
    }
    pub(super) fn dimensions(self) -> (usize, usize) {
        let hw = thread::available_parallelism().map_or(1, usize::from);
        (
            self.ring_override.unwrap_or(16).clamp(2, 256) as usize,
            self.thread_override.map_or((hw / 4).clamp(2, 4), |t| t.clamp(1, 32) as usize),
        )
    }
}
impl OriginalStagerJob {
    pub fn new(spans: [ResidentExpertBankSpan; 3]) -> Self {
        Self { spans: Some(spans), file: None }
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
        self.file.map_or_else(|| self.spans.as_ref().map_or(u32::MAX, |s| s[0].expert()), |(_, e)| e)
    }
}
impl FileSource {
    /// The file source has routed experts for this layer and expert.
    fn holds(&self, layer: u8, expert: u32) -> bool {
        self.lease.member(layer, LayerRole::FfnGateExperts).is_ok_and(|m| (expert as usize) < m.experts())
    }
}
impl Source {
    /// Trunk layers that have routed experts.
    pub(super) fn layers(&self) -> usize {
        self.file.as_ref().map_or(self.members.len() / 3, |file| file.lease.layers())
    }
    /// The source has routed experts for this layer and expert.
    fn holds(&self, layer: u8, expert: u32) -> bool {
        if usize::from(layer) >= self.layers() {
            return false;
        }
        match &self.file {
            Some(file) => file.holds(layer, expert),
            None => self.members.get(usize::from(layer) * 3).is_some_and(|m| (expert as usize) < m.experts()),
        }
    }
    /// Routed experts of one layer; zero for a layer the source does not hold.
    pub(super) fn experts_of(&self, layer: u8) -> usize {
        match &self.file {
            Some(file) => file.lease.member(layer, LayerRole::FfnGateExperts).map_or(0, |m| m.experts()),
            None => self.members.get(usize::from(layer) * 3).map_or(0, |m| m.experts()),
        }
    }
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
        if !self.holds(layer, expert) {
            return Err(Error::InvalidSize);
        }
        let roles = [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts];
        let mut parts: [&[u8]; 3] = [&[]; 3];
        for (i, r) in roles.into_iter().enumerate() {
            parts[i] = match &self.file {
                Some(file) => Self::file_part(file, layer, expert, r)?,
                None => self.bank_part(layer, expert, (i, r))?,
            };
        }
        abi::CopyJob::from_slices(parts, capacity)
    }
    fn file_part(file: &FileSource, layer: u8, expert: u32, r: LayerRole) -> Result<&[u8]> {
        let m = file.lease.member(layer, r).map_err(|_| Error::InvalidSize)?;
        let offset = (expert as u64).checked_mul(m.expert_bytes() as u64).ok_or(Error::InvalidSize)?;
        file.map.part(m.absolute_start().checked_add(offset).ok_or(Error::InvalidSize)?, m.expert_bytes())
    }
    fn bank_part(&self, layer: u8, expert: u32, (i, r): (usize, LayerRole)) -> Result<&[u8]> {
        let m = self.members.get(usize::from(layer) * 3 + i).ok_or(Error::InvalidSize)?;
        if m.role() != (TensorRole::Layer { layer, role: r }) {
            return Err(Error::InvalidQwenShape);
        }
        let n = m.bytes().len() / m.experts().max(1);
        let first = (expert as usize).checked_mul(n).ok_or(Error::InvalidSize)?;
        m.bytes().get(first..first + n).ok_or(Error::InvalidSize)
    }
    pub(super) fn validate(&self) -> Result<usize> {
        if let Some(f) = &self.file {
            return Self::validate_file(f);
        }
        self.validate_bank()
    }
    fn validate_file(f: &FileSource) -> Result<usize> {
        f.lease.validate_current().map_err(|_| Error::InvalidSize)?;
        let mut maximum = 0;
        for l in 0..f.lease.layers() as u8 {
            maximum = maximum.max(Self::file_layer_bytes(f, l)?);
        }
        Ok(maximum)
    }
    fn file_layer_bytes(f: &FileSource, l: u8) -> Result<usize> {
        let mut n = 0usize;
        for r in [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts] {
            n = n
                .checked_add(f.lease.member(l, r).map_err(|_| Error::InvalidSize)?.expert_bytes())
                .ok_or(Error::InvalidSize)?;
        }
        Ok(n)
    }
    fn validate_bank(&self) -> Result<usize> {
        let banks = self.lease.as_ref().ok_or(Error::InvalidSize)?.bank_count();
        if banks == 0
            || banks % 3 != 0
            || banks > 3 * MAX_LAYERS as usize
            || self.members.len() != banks
            || self.members.capacity() > banks
        {
            return Err(Error::InvalidQwenShape);
        }
        let mut maximum = 0usize;
        for layer in 0..self.layers() as u8 {
            maximum = maximum.max(self.bank_layer_bytes(layer)?);
        }
        Ok(maximum)
    }
    fn bank_layer_bytes(&self, layer: u8) -> Result<usize> {
        let mut bytes = 0usize;
        for (index, role) in
            [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts].into_iter().enumerate()
        {
            let m = &self.members[usize::from(layer) * 3 + index];
            self.check_member(m, layer, role)?;
            bytes = bytes.checked_add(m.bytes().len() / m.experts().max(1)).ok_or(Error::InvalidSize)?;
        }
        Ok(bytes)
    }
    fn check_member(&self, m: &ResidentExpertBankMember, layer: u8, role: LayerRole) -> Result<()> {
        if m.role() != (TensorRole::Layer { layer, role })
            || !m.belongs_to_lease(self.lease.as_ref().ok_or(Error::InvalidSize)?)
            || m.bytes().is_empty()
            || m.experts() == 0
            || m.experts() > MAX_EXPERTS as usize
            || !m.bytes().len().is_multiple_of(m.experts())
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub(super) fn job(&self, j: &OriginalStagerJob, capacity: usize) -> Result<abi::CopyJob> {
        let layer = j.layer()?;
        let expert = j.expert();
        if let Some(file) = &self.file {
            return Self::file_copy_job(file, j, layer, expert, capacity);
        }
        if !self.holds(layer, expert) {
            return Err(Error::InvalidQwenShape);
        }
        self.bank_copy_job(j, layer, expert, capacity)
    }
    fn file_copy_job(
        file: &FileSource,
        j: &OriginalStagerJob,
        layer: u8,
        expert: u32,
        capacity: usize,
    ) -> Result<abi::CopyJob> {
        if j.file != Some((layer, expert)) || !file.holds(layer, expert) {
            return Err(Error::InvalidSize);
        }
        let roles = [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts];
        let mut parts: [&[u8]; 3] = [&[]; 3];
        for (i, r) in roles.into_iter().enumerate() {
            let m = file.lease.member(layer, r).map_err(|_| Error::InvalidSize)?;
            let absolute = m
                .absolute_start()
                .checked_add((expert as u64).checked_mul(m.expert_bytes() as u64).ok_or(Error::InvalidSize)?)
                .ok_or(Error::InvalidSize)?;
            parts[i] = file.map.part(absolute, m.expert_bytes())?;
        }
        abi::CopyJob::from_slices(parts, capacity)
    }
    fn bank_copy_job(&self, j: &OriginalStagerJob, layer: u8, expert: u32, capacity: usize) -> Result<abi::CopyJob> {
        let spans = j.spans.as_ref().ok_or(Error::InvalidSize)?;
        for (i, span) in spans.iter().enumerate() {
            let member = &self.members[usize::from(layer) * 3 + i];
            let bytes = member.bytes().len() / member.experts().max(1);
            if !span.belongs_to(member)
                || span.role() != member.role()
                || span.expert() != expert
                || span.bytes().len() != bytes
                || span.offset() != bytes.checked_mul(expert as usize).ok_or(Error::InvalidSize)?
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        abi::CopyJob::from_slices([spans[0].bytes(), spans[1].bytes(), spans[2].bytes()], capacity)
    }
}
