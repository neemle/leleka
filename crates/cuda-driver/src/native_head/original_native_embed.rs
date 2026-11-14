//! OriginalNativeEmbed, the native token embedding table: single-token gather, per-T row gathers for graphs
//! (OriginalNativeEmbedRows), a non-owning table alias, and the in-flight NativeEmbedFlight with close and drop.

use super::{
    Arg, Command, Context, DeviceBuffer, Error, NativeEmbedFlight, OriginalCapture, OriginalGpuStream,
    OriginalNativeEmbed, OriginalNativeEmbedRows, Rc, RefCell, Result, address, admission, admit, cmd, combine,
    disjoint, resources, transport,
};

impl<'ctx> OriginalNativeEmbed<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate(c)
    }
    pub fn kind(&self) -> u32 {
        self.inner.kind
    }
    pub fn bytes(&self) -> usize {
        self.inner.row * self.inner.vocab
    }
    pub fn is_mapped(&self) -> bool {
        self.inner.mapped.is_some()
    }
    /// A non-owning whole-table [`DeviceBuffer`] over this embedding's table: the pinned host copy as the device sees
    /// it (kernels read the rows over PCIe, as the decode gather does) or, when pinning failed, the device copy. It
    /// frees nothing and is not charged to the context, so a second owner of the same token table (the prompt path's)
    /// costs no VRAM. The caller must stop using it before `close` and must not write through it.
    pub fn table_alias(&self) -> Result<DeviceBuffer<'ctx>> {
        self.inner.validate(self.inner.context)?;
        let bytes = self.bytes();
        let handle = crate::ffi::BufferHandle::registered_bank_alias(self.inner.address()?, bytes)?;
        Ok(DeviceBuffer {
            context: self.inner.context,
            handle: Some(handle),
            bytes,
            _thread: std::marker::PhantomData,
            borrowed: true,
        })
    }
    pub fn gather_one<'a>(
        &'a self,
        stream: &'a mut OriginalGpuStream<'ctx>,
        id: i64,
        output: &'a mut DeviceBuffer<'ctx>,
    ) -> Result<NativeEmbedFlight<'a, 'ctx>> {
        let mut command = self.gather_command(stream, id, output)?;
        let operation =
            stream.with_enqueue(|h| self.inner.kernels.as_ref().ok_or(Error::ContextPoisoned)?.launch(h, &mut command));
        if let Err(primary) = operation {
            let sync = stream.synchronize();
            if sync.is_err() || self.inner.context.is_poisoned() {
                std::mem::forget(command);
            }
            return combine(Err(primary), sync);
        }
        Ok(NativeEmbedFlight { embed: self, stream, _output: output, commands: Some(command), active: true })
    }
    fn gather_command(
        &self,
        stream: &OriginalGpuStream<'ctx>,
        id: i64,
        output: &DeviceBuffer<'ctx>,
    ) -> Result<Command> {
        self.check_gather(stream, id, output)?;
        let input = self.inner.address()?.checked_add(id as u64 * self.inner.row as u64).ok_or(Error::InvalidSize)?;
        let command = cmd(
            "head_embed_one",
            [(self.inner.n / 256) as u32, 1, 1],
            [32, 1, 1],
            vec![Arg::I32(self.inner.kind as i32), Arg::Address(input), Arg::Address(address(output)?)],
        )?;
        self.inner.kernels.as_ref().ok_or(Error::ContextPoisoned)?.admit(&command)?;
        Ok(command)
    }
    fn check_gather(&self, stream: &OriginalGpuStream<'ctx>, id: i64, output: &DeviceBuffer<'ctx>) -> Result<()> {
        self.inner.validate(output.context)?;
        stream.validate_context(self.inner.context)?;
        if id < 0 || id as usize >= self.inner.vocab {
            return Err(Error::InvalidQwenShape);
        }
        admit(self.inner.context, output, self.inner.n * 4)?;
        if let Some(d) = &self.inner.device {
            disjoint(d, output)?;
        }
        Ok(())
    }
    pub fn rows(&self, t: usize) -> Result<OriginalNativeEmbedRows<'ctx>> {
        if t == 0 || t > i32::MAX as usize {
            return Err(Error::InvalidQwenShape);
        }
        let charge = t
            .checked_mul(self.inner.n.checked_mul(4).and_then(|n| n.checked_add(4)).ok_or(Error::InvalidSize)?)
            .ok_or(Error::InvalidSize)?;
        admission(self.inner.context, charge)?;
        let tokens = self.inner.context.allocate(t * 4)?;
        let output = match self.inner.context.allocate(t * self.inner.n * 4) {
            Ok(b) => b,
            Err(primary) => return combine(Err(primary), tokens.release()),
        };
        Ok(OriginalNativeEmbedRows {
            embed: self.inner.clone(),
            tokens: Some(tokens),
            output: Some(output),
            commands: RefCell::new(Vec::new()),
            t,
        })
    }
    pub fn close(self) -> Result<()> {
        match Rc::try_unwrap(self.inner) {
            Ok(mut e) => e.close(),
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
}
impl NativeEmbedFlight<'_, '_> {
    pub fn wait(mut self) -> Result<()> {
        let r = self.stream.synchronize();
        if r.is_ok() {
            self.active = false;
            self.commands.take();
        } else {
            self.embed.inner.failed.set(true);
            if let Some(c) = self.commands.take() {
                std::mem::forget(c);
            }
        }
        r
    }
}
impl Drop for NativeEmbedFlight<'_, '_> {
    fn drop(&mut self) {
        if self.active && self.stream.synchronize().is_err() {
            self.embed.inner.failed.set(true);
            if let Some(c) = self.commands.take() {
                std::mem::forget(c);
            }
        }
    }
}
impl<'ctx> OriginalNativeEmbedRows<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.embed.validate(c)?;
        if self.tokens.is_none() || self.output.is_none() { Err(Error::ContextPoisoned) } else { Ok(()) }
    }
    pub fn tokens_mut(&mut self) -> Result<&mut DeviceBuffer<'ctx>> {
        self.validate_context(self.embed.context)?;
        self.tokens.as_mut().ok_or(Error::ContextPoisoned)
    }
    /// Real device destination for same-stream consumers; not a completion receipt.
    pub fn output_device(&self) -> Result<&DeviceBuffer<'ctx>> {
        self.validate_context(self.embed.context)?;
        self.output.as_ref().ok_or(Error::ContextPoisoned)
    }
    pub fn capture(&mut self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        capture.validate_context(self.embed.context)?;
        self.validate_context(self.embed.context)?;
        let mut c = self.rows_command()?;
        self.commands.borrow_mut().try_reserve_exact(1).map_err(|_| Error::HostAllocation)?;
        let module = self.embed.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        module.admit(&c)?;
        let result = module.launch(capture.stream_handle(self.embed.context)?, &mut c);
        self.commands.borrow_mut().push(c);
        if result.as_ref().err().is_some_and(transport) {
            self.embed.failed.set(true);
            self.embed.context.poison();
        }
        result
    }
    fn rows_command(&self) -> Result<Command> {
        let tokens = self.tokens.as_ref().ok_or(Error::ContextPoisoned)?;
        let output = self.output_device()?;
        self.check_rows_buffers(tokens, output)?;
        cmd(
            "head_embed_rows",
            [(self.embed.n / 256) as u32, self.t.try_into().map_err(|_| Error::InvalidSize)?, 1],
            [32, 1, 1],
            vec![
                Arg::I32(self.embed.kind as i32),
                Arg::Address(self.embed.address()?),
                Arg::U64(self.embed.row as u64),
                Arg::Address(address(tokens)?),
                Arg::I64(self.embed.n as i64),
                Arg::Address(address(output)?),
            ],
        )
    }
    fn check_rows_buffers(&self, tokens: &DeviceBuffer<'ctx>, output: &DeviceBuffer<'ctx>) -> Result<()> {
        admit(self.embed.context, tokens, self.t * 4)?;
        admit(self.embed.context, output, self.t * self.embed.n * 4)?;
        disjoint(tokens, output)?;
        if let Some(d) = &self.embed.device {
            disjoint(d, output)?;
            disjoint(d, tokens)?;
        }
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if self.tokens.is_none() && self.output.is_none() {
            return Ok(());
        }
        let c = self.embed.context;
        let sync = c.synchronize();
        if sync.is_err() || c.is_poisoned() {
            c.poison();
            c.retain_driver();
            for b in [self.tokens.take(), self.output.take()].into_iter().flatten() {
                std::mem::forget(b);
            }
            std::mem::forget(std::mem::take(self.commands.get_mut()));
            return combine(sync, Err(Error::ContextPoisoned));
        }
        self.commands.get_mut().clear();
        let tokens = self.tokens.take().map_or(Ok(()), DeviceBuffer::release);
        let output = self.output.take().map_or(Ok(()), DeviceBuffer::release);
        combine(tokens, output)
    }
}
impl Drop for OriginalNativeEmbedRows<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl resources::Sealed for OriginalNativeEmbedRows<'_> {}
