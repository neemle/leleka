//! Entry point of the prompt GDN block: produce admits the GR read, workspace, weights and prior state (owners,
//! aliases, shapes, finite history), builds the command list and drains it, returning the completed block and history.

use super::{
    Binder, Bindings, C, Carve, Carved, DeviceBuffer, Error, HISTORY, HISTORY_WORDS, HV, Handles, N,
    NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead, OriginalGdnPromptDevice, OriginalGdnPromptState,
    OriginalGdnPromptWeights, OriginalPromptSpan, Phase, Result, Role, S, SCRATCH, STATE_WORDS, ZV, ffi,
};
use crate::OriginalPromptRows;

impl<'ctx> OriginalGdnPromptDevice<'ctx> {
    /// Consumes the actual affine GR read. `state` is untouched prior; only
    /// `next_state` is written. Runtime alone may adopt it after this clean drain.
    pub fn produce<'arena, 'loan>(
        &mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: OriginalGdnPromptWeights<'_, 'ctx>,
        prior: OriginalGdnPromptState<'_, 'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, Box<[f32]>)> {
        let OriginalGdnPromptState { state, next_state, history } = prior;
        let t = read.rows();
        self.admit(&read, workspace, history)?;
        let handles = self.admit_handles(read.lease(), (workspace, t), &weights, (state, next_state))?;
        self.prepare_tensor_core()?;
        let commands = self.build_commands(&handles, weights.formats, t)?;
        let values = self.drain(workspace, commands, history, (&handles, t))?;
        Ok((read.from_completed_block(), values))
    }
    fn admit(
        &self,
        read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        history: &[f32],
    ) -> Result<()> {
        let t = read.rows();
        if self.is_failed() || read.lease().is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !read.context_matches(self.context) {
            return Err(Error::ContextMismatch);
        }
        if !(1..=self.capacity).contains(&t) || history.len() != HISTORY_WORDS {
            return Err(Error::InvalidQwenShape);
        }
        if history.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("GDN prior history"));
        }
        workspace.validate_context(self.context)
    }
    /// Every owner/alias/shape admission precedes the first write.
    fn admit_handles(
        &self,
        lease: &OriginalPromptRows<'_, '_, '_>,
        rows: (&NativeBatchWorkspace<'ctx>, usize),
        weights: &OriginalGdnPromptWeights<'_, 'ctx>,
        io: (&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>),
    ) -> Result<Handles> {
        let (workspace, t) = rows;
        let batch = self.batch.as_ref().ok_or(Error::ContextPoisoned)?;
        let status = batch.status_handle()?;
        let mut binder = Binder { context: self.context, workspace, status, bindings: Bindings::new(), t };
        let [scratch, hin, hout, sin, sout] = self.admit_state(&mut binder, io)?;
        let (w, a) = Self::admit_weights(&mut binder, weights, sin)?;
        let c = self.admit_carved(&mut binder, lease)?;
        Ok(Handles { status, scratch, hin, hout, sin, sout, w, a, c })
    }
    fn admit_state(
        &self,
        binder: &mut Binder<'_, 'ctx>,
        io: (&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>),
    ) -> Result<[ffi::BufferHandle; 5]> {
        let scratch = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        let scratch = binder.buffer(Role::Scratch, scratch, SCRATCH)?;
        let hin = self.history[0].as_ref().ok_or(Error::ContextPoisoned)?;
        let hin = binder.buffer(Role::History, hin, HISTORY)?;
        let hout = self.history[1].as_ref().ok_or(Error::ContextPoisoned)?;
        let hout = binder.buffer(Role::NextHistory, hout, HISTORY)?;
        let sin = binder.buffer(Role::StateIn, io.0, STATE_WORDS * 4)?;
        let sout = binder.buffer(Role::StateOut, io.1, STATE_WORDS * 4)?;
        Ok([scratch, hin, hout, sin, sout])
    }
    #[allow(clippy::type_complexity)]
    fn admit_weights(
        binder: &mut Binder<'_, 'ctx>,
        weights: &OriginalGdnPromptWeights<'_, 'ctx>,
        sin: ffi::BufferHandle,
    ) -> Result<([ffi::BufferHandle; 5], [ffi::BufferHandle; 4])> {
        let mut w = [sin; 5];
        for (i, role, n, k) in [
            (0, Role::QkvW, C, N),
            (1, Role::ZW, ZV, N),
            (2, Role::OutW, N, ZV),
            (3, Role::AlphaW, HV, N),
            (4, Role::BetaW, HV, N),
        ] {
            let bytes = if i < 3 { weights.formats[i].matrix_bytes(n, k)? } else { n * k * 2 };
            w[i] = binder.buffer(role, weights.matrices[i], bytes)?;
        }
        let mut a = [sin; 4];
        for (i, role, n) in
            [(0, Role::ConvW, C * 4 * 4), (1, Role::Dt, HV * 4), (2, Role::SsmA, HV * 4), (3, Role::Gamma, S * 4)]
        {
            a[i] = binder.buffer(role, weights.aux[i], n)?;
        }
        Ok((w, a))
    }
    fn admit_carved(&self, binder: &mut Binder<'_, 'ctx>, lease: &OriginalPromptRows<'_, '_, '_>) -> Result<Carved> {
        let (mixed, high, lower) = self.admit_mixed(binder, lease)?;
        let p = Self::admit_phase(binder, lease)?;
        let bo = binder.carved(lease, Role::Bo, Carve::Common(OriginalPromptSpan::Block, N * 4))?;
        Ok(Carved { mixed, high, lower, p, bo })
    }
    #[allow(clippy::type_complexity)]
    fn admit_mixed(
        &self,
        binder: &mut Binder<'_, 'ctx>,
        lease: &OriginalPromptRows<'_, '_, '_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, Option<ffi::BufferHandle>)> {
        let mixed = binder.carved(lease, Role::MixedH, Carve::Common(OriginalPromptSpan::MixedHalf, 5120))?;
        let high = binder.carved(lease, Role::MixedBf, Carve::Common(OriginalPromptSpan::MixedHigh, 5120))?;
        let lower = if self.profile == crate::GrNativeProfile::HighAndLow {
            Some(binder.carved(lease, Role::MixedBfLo, Carve::Common(OriginalPromptSpan::MixedLow, 5120))?)
        } else {
            None
        };
        Ok((mixed, high, lower))
    }
    fn admit_phase(binder: &mut Binder<'_, 'ctx>, lease: &OriginalPromptRows<'_, '_, '_>) -> Result<Phase> {
        Ok(Phase {
            qkv: binder.carved(lease, Role::Qkv, Carve::Phase("qkv", C * 4))?,
            z: binder.carved(lease, Role::Z, Carve::Phase("z", ZV * 4))?,
            ab: binder.carved(lease, Role::Ab, Carve::Phase("ab", HV * 8))?,
            gate: binder.carved(lease, Role::Gate, Carve::Phase("gate", HV * 4))?,
            beta: binder.carved(lease, Role::Beta, Carve::Phase("beta", HV * 4))?,
            h: binder.carved(lease, Role::H, Carve::Phase("hbuf", C * 4))?,
            y: binder.carved(lease, Role::Y, Carve::Phase("y", ZV * 4))?,
            yh: binder.carved(lease, Role::Y16, Carve::Phase("y_h", ZV * 2))?,
        })
    }
}
