//! PRIVATE child of native_head. Genuine native mapped/VRAM embedding owner.
use super::{
    Arg, Command, Context, EmbedOwned, Error, OriginalCapture, OriginalNativeEmbed, Rc, Result, cmd, transport,
};
#[derive(Clone)]
pub struct OriginalMtpNativeEmbedding<'ctx> {
    owner: Rc<EmbedOwned<'ctx>>,
}
pub(crate) struct OriginalMtpNativeGather<'ctx> {
    owner: Rc<EmbedOwned<'ctx>>,
    command: Command,
}
impl<'ctx> OriginalNativeEmbed<'ctx> {
    pub fn retain_mtp_embedding(&self) -> Result<OriginalMtpNativeEmbedding<'ctx>> {
        self.inner.validate(self.inner.context)?;
        if self.inner.n != self.inner.context.serving().draft_shape().n {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(OriginalMtpNativeEmbedding { owner: Rc::clone(&self.inner) })
    }
}
impl<'ctx> OriginalMtpNativeEmbedding<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.owner.validate(c)
    }
    pub fn vocab(&self) -> usize {
        self.owner.vocab
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    pub(crate) fn gather_plan(
        &self,
        c: &Context<'_>,
        tokens: crate::ffi::BufferHandle,
        output: crate::ffi::BufferHandle,
        t: usize,
    ) -> Result<OriginalMtpNativeGather<'ctx>> {
        self.owner.validate(c)?;
        self.check_gather_ranges(tokens, output, t)?;
        let command = self.gather_command(tokens, output, t)?;
        self.owner.kernels.as_ref().ok_or(Error::ContextPoisoned)?.admit(&command)?;
        Ok(OriginalMtpNativeGather { owner: Rc::clone(&self.owner), command })
    }
    fn check_gather_ranges(
        &self,
        tokens: crate::ffi::BufferHandle,
        output: crate::ffi::BufferHandle,
        t: usize,
    ) -> Result<()> {
        if !(1..=8).contains(&t) || !tokens.qwen_address().is_multiple_of(4) || !output.qwen_address().is_multiple_of(4)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let row_bytes = self.owner.n * 4;
        if tokens.overlaps(t * 4, output, t * row_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        if let Some(d) = &self.owner.device {
            let h = d.handle.ok_or(Error::ContextPoisoned)?;
            if h.overlaps(d.bytes, tokens, t * 4) || h.overlaps(d.bytes, output, t * row_bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    fn gather_command(
        &self,
        tokens: crate::ffi::BufferHandle,
        output: crate::ffi::BufferHandle,
        t: usize,
    ) -> Result<Command> {
        cmd(
            "head_embed_rows",
            [(self.owner.n / 256) as u32, t as u32, 1],
            [32, 1, 1],
            vec![
                Arg::I32(self.owner.kind as i32),
                Arg::Address(self.owner.address()?),
                Arg::U64(self.owner.row as u64),
                Arg::Address(tokens.qwen_address()),
                Arg::I64(self.owner.n as i64),
                Arg::Address(output.qwen_address()),
            ],
        )
    }
}
impl OriginalMtpNativeGather<'_> {
    pub(crate) fn capture(&mut self, capture: &mut OriginalCapture<'_, '_>) -> Result<()> {
        capture.validate_context(self.owner.context)?;
        self.owner.validate(self.owner.context)?;
        let result = self
            .owner
            .kernels
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .launch(capture.stream_handle(self.owner.context)?, &mut self.command);
        if result.as_ref().err().is_some_and(transport) {
            self.owner.failed.set(true);
            self.owner.context.poison();
            self.owner.context.retain_driver();
        }
        result
    }
    pub(crate) fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.command.metadata_bytes()
    }
}
