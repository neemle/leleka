//! Original-prompt gate/up chunk activation of the resident MmqWorkspace (affine D4 quantize, independent of the
//! native integer operators), the upload-and-quantize step it uses, and the workspace close.

use super::{CHUNK, Error, INPUT, Layout, MmqChunkActivation, MmqFormat, MmqWorkspace, Result, bytes, combine};

impl<'ctx> MmqWorkspace<'ctx> {
    /// Mint an affine Original-prompt activation using the actual D4 quantizer,
    /// independently of this workspace's optional native integer operators.
    pub fn prepare_original_gate_up_chunk<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.check()?;
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        if e.original_functions.is_none() || e.original_fixups.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        self.prepare_gate_up_chunk_with_operator(values, tokens, true)
    }
    pub(in super::super) fn prepare_gate_up_chunk_with_operator<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
        original: bool,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.check()?;
        let l = MmqFormat::Iq3XxsGateUp.layout(tokens)?;
        if values.len() != l.input / 4 || values.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidQ8Activation);
        }
        let mut b = bytes(l.input)?;
        for (v, d) in values.iter().zip(b.as_chunks_mut::<4>().0) {
            *d = v.to_le_bytes();
        }
        let r = self.upload_and_quantize(&b, l, original);
        if matches!(&r, Err(Error::Driver { .. }) | Err(Error::Multiple { .. }) | Err(Error::UnexpectedContext)) {
            self.context.poisoned.set(true);
        }
        self.fail(r)?;
        Ok(MmqChunkActivation { workspace: self, tokens, original })
    }
    fn upload_and_quantize(&mut self, b: &[u8], l: Layout, original: bool) -> Result<()> {
        let dst = self.buffers[INPUT].as_mut().ok_or(Error::ContextPoisoned)?;
        // Only the complete current source prefix is read by the closed quantizer.
        dst.copy_from_range(0, b)?;
        self.quantize_with_operator(INPUT, CHUNK, l, original)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut r = self.original_group.take().map_or(Ok(()), |n| n.close());
        r = combine(r, self.native_integer.take().map_or(Ok(()), |n| n.close()));
        r = combine(r, self.native_activation.take().map_or(Ok(()), |n| n.close()));
        for b in &mut self.buffers {
            if let Some(b) = b.take() {
                let step = b.release();
                if step.is_err() {
                    self.context.poisoned.set(true);
                }
                r = combine(r, step);
            }
        }
        if let Some(m) = self.helper.take() {
            let step = match self.context.enter() {
                Ok(g) => combine(self.context.driver.api.unload(m), g.finish()),
                Err(e) => Err(e),
            };
            if step.is_err() {
                self.context.poisoned.set(true);
            }
            r = combine(r, step);
        }
        if let Some(e) = self.experiment.take() {
            r = combine(r, e.close());
        }
        r
    }
}
