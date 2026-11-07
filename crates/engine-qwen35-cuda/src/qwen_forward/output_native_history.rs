//! Original generate.cpp4291/5529 penalty storage. One model-lifetime device
//! allocation and one T*h upload per penalized window; disabled penalties lend
//! no buffer. Token history is input data, never numerical/commit authority.
use super::*;
use crate::qwen_forward::session::{QwenSession, TargetStepOrigin};
use crate::qwen_forward::token_memo::PrefixMemo;
use leleka_cuda_driver::{DeviceBuffer, SamplerParams, SamplerPath};
const HISTORY: usize = 4096;
const ROWS: usize = 8;
const BYTES: usize = HISTORY * ROWS * 4;

pub(in crate::qwen_forward) struct OriginalNativePenaltyHistory<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    device: Option<DeviceBuffer<'ctx>>,
    staging: Box<[u8]>,
    failed: bool,
    /// The part of the controller's `consumed` already range-checked (it only grows within a request): each window
    /// checks the tokens appended since, not the whole history again (`token_memo`).
    tail_checked: PrefixMemo,
}
impl<'ctx> OriginalNativePenaltyHistory<'ctx> {
    pub(in crate::qwen_forward) fn new(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        if binding.layer_count() != 48 {
            return Err(Error::IdentityMismatch);
        }
        let mut staging = Vec::new();
        staging.try_reserve_exact(BYTES).map_err(|_| Error::InputAllocation)?;
        staging.resize(BYTES, 0xff);
        let device = context.allocate(BYTES).map_err(driver)?;
        Ok(Self {
            binding: binding.identity(),
            context,
            device: Some(device),
            staging: staging.into_boxed_slice(),
            failed: false,
            tail_checked: PrefixMemo::new(),
        })
    }
    pub(in crate::qwen_forward) fn host_bytes(&self) -> usize {
        self.staging.len() + std::mem::size_of::<Self>()
    }
    /// The closed caller authenticates its actual controller-consumed tail and
    /// verification inputs before upload and after sampling. This check is not
    /// replaced by matching lengths, positions, or bounded token IDs below.
    /// The exclusive owner loan lasts through the real sampler drain; no next
    /// window can overwrite the borrowed history while the consumer runs.
    pub(in crate::qwen_forward) fn with_sampling<R>(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        origin: &TargetStepOrigin,
        tail: &[i32],
        window: &[i32],
        params: SamplerParams,
        path: SamplerPath,
        enabled: bool,
        mut authenticate: impl FnMut() -> Result<()>,
        consume: impl FnOnce(NativeHeadSampling<'_, 'ctx>) -> Result<R>,
    ) -> Result<R> {
        origin.validate(session)?;
        authenticate()?;
        self.admit_window(binding, session, origin, tail, window, &params)?;
        let h = if params.penalty_last_n <= 0 { 0 } else { (params.penalty_last_n as usize).min(HISTORY) };
        self.upload_penalty_rows(tail, window, h)?;
        let history = if h == 0 { None } else { Some(self.device.as_ref().ok_or(Error::IdentityMismatch)?) };
        let position = origin.next_position();
        let operation = consume(NativeHeadSampling { position, params, history, history_len: h, path, enabled });
        // Actual canonical target stays pending throughout verification; a
        // reset/rewind or failed source check refuses the selection unchanged.
        let checked = Self::recheck(origin, session, &mut authenticate);
        self.settle(operation, checked)
    }
    fn recheck(
        origin: &TargetStepOrigin,
        session: &QwenSession<'ctx>,
        authenticate: &mut impl FnMut() -> Result<()>,
    ) -> Result<()> {
        origin.validate(session)?;
        authenticate()
    }
    fn settle<R>(&mut self, operation: Result<R>, checked: Result<()>) -> Result<R> {
        if operation.is_err() || checked.is_err() || self.context.is_poisoned() {
            self.failed = true;
        }
        match operation {
            Err(primary) => Err(primary),
            Ok(value) => {
                checked?;
                Ok(value)
            }
        }
    }
    fn admit_window(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        origin: &TargetStepOrigin,
        tail: &[i32],
        window: &[i32],
        params: &SamplerParams,
    ) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        self.check_identity(binding, session, origin, tail, window)?;
        params.validate().map_err(driver)?;
        let vocabulary = 248320;
        if window.iter().any(|&id| id < 0 || id >= vocabulary) || !self.tail_checked.in_range(tail, vocabulary) {
            return Err(Error::InvalidToken);
        }
        origin.next_position().checked_add(window.len() as u64).ok_or(Error::Overflow)?;
        Ok(())
    }
    fn check_identity(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        origin: &TargetStepOrigin,
        tail: &[i32],
        window: &[i32],
    ) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, session.mtp_context()?)
            || !(1..=ROWS).contains(&window.len())
            || tail.len() as u64 != origin.next_position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn upload_penalty_rows(&mut self, tail: &[i32], window: &[i32], h: usize) -> Result<()> {
        if h == 0 {
            return Ok(());
        }
        // Literal penalty_rows: row t sees tail plus window[0..=t], most
        // recent token last and the unavailable prefix padded with -1.
        for t in 0..window.len() {
            self.fill_penalty_row(tail, window, h, t)?;
        }
        let used = window.len() * h * 4;
        let upload = self
            .device
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .copy_from_range(0, &self.staging[..used])
            .map_err(driver);
        if upload.is_err() || self.context.is_poisoned() {
            self.failed = true;
        }
        upload
    }
    fn fill_penalty_row(&mut self, tail: &[i32], window: &[i32], h: usize, t: usize) -> Result<()> {
        let available = tail.len().checked_add(t + 1).ok_or(Error::Overflow)?;
        let take = h.min(available);
        for j in 0..h {
            let value = if j < h - take {
                -1
            } else {
                let i = available - take + j - (h - take);
                if i < tail.len() { tail[i] } else { window[i - tail.len()] }
            };
            let offset = (t * h + j) * 4;
            self.staging[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.device.take().map_or(Ok(()), |device| device.release().map_err(driver))
    }
}
impl Drop for OriginalNativePenaltyHistory<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
