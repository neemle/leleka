//! Moved out of the parent module by STRA-338: impl OriginalGraphKey, impl OriginalGraphRegistry, impl Drop_for_OriginalGraphRegistry.

#[allow(unused_imports)]
use super::*;

impl OriginalGraphKey {
    pub(super) fn validate(self) -> Result<()> {
        let valid = match self {
            Self::LayerPre(l) | Self::LayerPost(l) | Self::LayerPreA(l) | Self::LayerPreB(l) => {
                l < 48
            }
            Self::LayerPrefix { layer, stages } => layer < 48 && (1..=5).contains(&stages),
            Self::Token | Self::VerifyCommit => true,
            Self::VerifyWindow(t) => (1..=8).contains(&t),
            Self::MtpPrefill { rows, .. } | Self::MtpRound { rows, .. } => (1..=8).contains(&rows),
            Self::MtpStep { step, .. } => (1..=6).contains(&step),
            Self::Registry { tokens, .. } => tokens > 0,
        };
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidQwenShape)
        }
    }
    pub(super) fn policy(self) -> OriginalCapturePolicy {
        match self {
            Self::VerifyWindow(_) => OriginalCapturePolicy::VerifierWindow,
            Self::VerifyCommit => OriginalCapturePolicy::VerifierCommit,
            Self::MtpPrefill { .. } | Self::MtpRound { .. } | Self::MtpStep { .. } => {
                OriginalCapturePolicy::Mtp
            }
            Self::Registry { .. } => OriginalCapturePolicy::Registry,
            _ => OriginalCapturePolicy::Session,
        }
    }
}
impl<'ctx, R: OriginalGraphResources> OriginalGraphRegistry<'ctx, R> {
    pub fn new(context: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        healthy(context)?;
        Self::planned_metadata_bytes(capacity)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(capacity)
            .map_err(|_| Error::HostAllocation)?;
        if entries
            .capacity()
            .checked_mul(std::mem::size_of::<(
                OriginalGraphKey,
                OriginalGpuGraph<'ctx, R>,
            )>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .is_none_or(|n| n > 16 * 1024 * 1024)
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(Self {
            context,
            entries,
            capacity,
            captures: 0,
        })
    }
    pub fn planned_metadata_bytes(capacity: usize) -> Result<usize> {
        if !(1..=512).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = capacity
            .checked_mul(std::mem::size_of::<(
                OriginalGraphKey,
                OriginalGpuGraph<'ctx, R>,
            )>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::BudgetExceeded)?;
        if bytes > 16 * 1024 * 1024 {
            return Err(Error::BudgetExceeded);
        }
        Ok(bytes)
    }
    pub fn metadata_bytes(&self) -> usize {
        self.entries.capacity()
            * std::mem::size_of::<(OriginalGraphKey, OriginalGpuGraph<'ctx, R>)>()
            + std::mem::size_of::<Self>()
    }
    pub fn captures(&self) -> u64 {
        self.captures
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn find_mut(
        &mut self,
        key: OriginalGraphKey,
    ) -> Result<Option<&mut OriginalGpuGraph<'ctx, R>>> {
        key.validate()?;
        healthy(self.context)?;
        Ok(self
            .entries
            .iter_mut()
            .find(|(k, _)| *k == key)
            .map(|(_, g)| g))
    }
    pub fn record(
        &mut self,
        key: OriginalGraphKey,
        stream: &mut OriginalGpuStream<'ctx>,
        prepare: impl FnOnce() -> Result<R>,
        body: impl FnOnce(&mut OriginalCapture<'_, 'ctx>, &mut R) -> Result<()>,
    ) -> Result<&mut OriginalGpuGraph<'ctx, R>> {
        key.validate()?;
        stream.validate_context(self.context)?;
        if let Some(index) = self.entries.iter().position(|(k, _)| *k == key) {
            return Ok(&mut self.entries[index].1);
        }
        if self.entries.len() == self.capacity {
            return Err(Error::BudgetExceeded);
        }
        let captures = self
            .captures
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let graph = stream.capture_owned(key.policy(), prepare()?, body)?;
        let index = self.entries.len();
        self.entries.push((key, graph));
        self.captures = captures;
        Ok(&mut self.entries[index].1)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    /// Close every cached graph but keep the registry (and its capture counter) for new captures.
    pub fn clear(&mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        while let Some((_, g)) = self.entries.pop() {
            result = combine(result, g.close());
        }
        result
    }
}
impl<R: OriginalGraphResources> Drop for OriginalGraphRegistry<'_, R> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
