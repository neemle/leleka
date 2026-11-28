//! Genuine native token table owner loaded before the expert cache budget is
//! planned. It is tied to one admitted model and the actual CUDA context.
use super::{BindingIdentity, Error, ModelBinding, Result, driver_error};
use leleka_cuda_driver::{Context, DeviceBuffer, OriginalMtpEmbedding};
pub(in crate::qwen_forward) struct OriginalPromptEmbedding<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    table: Option<std::rc::Rc<DeviceBuffer<'ctx>>>,
    kind: i32,
    row_bytes: usize,
    vocabulary: usize,
    failed: bool,
}
impl<'ctx> OriginalPromptEmbedding<'ctx> {
    pub(in crate::qwen_forward) fn load(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        let (kind, row_bytes, vocabulary, bytes) = binding.native_embedding_layout().map_err(|_| Error::InputRead)?;
        let kind = i32::try_from(kind).map_err(|_| Error::InvalidDimension)?;
        let mut table = context.allocate(bytes).map_err(driver_error)?;
        // Admit the genuine gather shape before reading any source bytes.
        OriginalMtpEmbedding::native(&table, kind, row_bytes, vocabulary).map_err(driver_error)?;
        let source = Self::read_native_table(binding, bytes)?;
        // One whole native table upload; file read chunks do not create new
        // CUDA copies or synchronization boundaries.
        table.copy_from_owned(source).map_err(driver_error)?;
        Ok(Self {
            binding: binding.identity(),
            context,
            table: Some(std::rc::Rc::new(table)),
            kind,
            row_bytes,
            vocabulary,
            failed: false,
        })
    }
    fn read_native_table(binding: &ModelBinding, bytes: usize) -> Result<Vec<u8>> {
        let mut source = Vec::new();
        source.try_reserve_exact(bytes).map_err(|_| Error::InputAllocation)?;
        let read = binding.stream_native_embedding(|chunk| {
            source
                .len()
                .checked_add(chunk.len())
                .filter(|end| *end <= bytes)
                .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidData))?;
            source.extend_from_slice(chunk);
            Ok(())
        });
        read.map_err(|_| Error::InputRead)?;
        if source.len() != bytes {
            return Err(Error::InputRead);
        }
        Ok(source)
    }
    /// `LELEKA_PROMPT_EMBED_ALIAS=1` (EXPERIMENTAL, off by default): the prompt path reads the same token table through
    /// the mapped
    /// host copy the native embedding already holds, instead of a second 324 MiB copy in VRAM (and a second 322 MiB
    /// read at load).
    /// Prefill gathers 8192 rows of 1,360 B per chunk (11 MB over PCIe); the MTP drafter's per-round row is one more.
    pub(in crate::qwen_forward) fn alias_enabled(settings: &crate::settings::Settings) -> bool {
        settings.kv.prompt_embed_alias
    }
    /// The same table, aliased onto `native` (its mapped host copy or device fallback). Identity is checked against the
    /// binding's own
    /// layout so a different tensor can never be aliased. `native` must outlive every use: close this owner first.
    pub(in crate::qwen_forward) fn alias_native(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        native: &leleka_cuda_driver::OriginalNativeEmbed<'ctx>,
    ) -> Result<Self> {
        let (kind, row_bytes, vocabulary, bytes) = binding.native_embedding_layout().map_err(|_| Error::InputRead)?;
        let kind = i32::try_from(kind).map_err(|_| Error::InvalidDimension)?;
        if i64::from(native.kind()) != i64::from(kind) || native.bytes() != bytes {
            return Err(Error::IdentityMismatch);
        }
        let table = native.table_alias().map_err(driver_error)?;
        OriginalMtpEmbedding::native(&table, kind, row_bytes, vocabulary).map_err(driver_error)?;
        Ok(Self {
            binding: binding.identity(),
            context,
            table: Some(std::rc::Rc::new(table)),
            kind,
            row_bytes,
            vocabulary,
            failed: false,
        })
    }
    pub(in crate::qwen_forward) fn borrow(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
    ) -> Result<OriginalMtpEmbedding<'_, 'ctx>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(context, self.context) {
            return Err(Error::IdentityMismatch);
        }
        OriginalMtpEmbedding::native(
            self.table.as_ref().ok_or(Error::IdentityMismatch)?,
            self.kind,
            self.row_bytes,
            self.vocabulary,
        )
        .map_err(driver_error)
    }
    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        self.table.as_ref().map_or(0, |table| table.len())
    }
    /// Graph resources retain the exact allocation admitted above; neither an
    /// integer address nor a short-lived embedding descriptor owns the table.
    pub(in crate::qwen_forward) fn retain(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
    ) -> Result<(std::rc::Rc<DeviceBuffer<'ctx>>, i32, usize, usize)> {
        self.borrow(binding, context)?;
        Ok((
            std::rc::Rc::clone(self.table.as_ref().ok_or(Error::IdentityMismatch)?),
            self.kind,
            self.row_bytes,
            self.vocabulary,
        ))
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        match self.table.take() {
            Some(table) => match std::rc::Rc::try_unwrap(table) {
                Ok(table) => table.release().map_err(driver_error),
                Err(_) => Ok(()),
            },
            None => Ok(()),
        }
    }
}
impl Drop for OriginalPromptEmbedding<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// The switch's reading: only an explicit yes turns the alias on.
#[cfg(test)]
fn alias_requested(value: Option<&str>) -> bool {
    crate::settings::text_is_one_of(value, &crate::settings::PROMPT_EMBED_ALIAS_ON)
}
#[cfg(test)]
mod tests {
    use super::alias_requested;
    #[test]
    fn the_token_table_alias_is_opt_in() {
        assert!(!alias_requested(None));
        for off in ["", "0", "off", "no", "true", "2"] {
            assert!(!alias_requested(Some(off)), "{off}");
        }
        for on in ["1", "on", "yes"] {
            assert!(alias_requested(Some(on)), "{on}");
        }
    }
}
