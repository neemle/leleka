//! Sources of the prompt rows: PromptDeviceSource (from the current input or the Original key), PromptDeviceFinal
//! accessors, and the checks that the sources are the ones validated before staging, a read or completion.

use super::{
    BindingIdentity, Context, DenseWeightCache, Dimension, Error, FinalProduct, GrRole, InputReady, LayerId,
    ModelBinding, OriginalPromptPhase, OriginalPromptRowKey, OriginalPromptTxn, Position, PromptDeviceFinal,
    PromptDeviceSource, PromptWeights, QwenStepTxn, Rc, Result, SourceInput, Sources, TokenId, TokenLayer,
};

impl std::ops::Deref for SourceInput<'_> {
    type Target = InputReady;
    fn deref(&self) -> &InputReady {
        match self {
            Self::Borrowed(input) => input,
            Self::Owned(input) => input.as_ref(),
        }
    }
}
impl<'source, 'ctx> PromptDeviceSource<'source, 'ctx> {
    pub(in super::super::super) fn from_current(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        input: &'source InputReady,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<Self> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_binding(input.binding_identity())?;
        txn.validate_input(input.token(), input.position())?;
        if !std::ptr::eq(context, txn.cuda_context()?) || !std::ptr::eq(txn.input()?.as_ref(), input) {
            return Err(Error::IdentityMismatch);
        }
        Self::check_input_values(binding, input)?;
        Ok(Self { binding: binding.identity(), context, input: SourceInput::Borrowed(input), original: None })
    }
    fn check_input_values(binding: &ModelBinding, input: &InputReady) -> Result<()> {
        let dims = binding.dims();
        if input.streams().values().len() != dims.hc_width() || input.ple_embedding().len() != dims.n {
            return Err(Error::InvalidDimension);
        }
        if input.streams().values().iter().chain(input.ple_embedding()).any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn from_original(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        index: usize,
    ) -> Result<PromptDeviceSource<'static, 'ctx>> {
        let input = txn.input(index)?;
        let key = txn.source_key(index, &input, context)?;
        // A deferred input (the batched KAR prompt path) keeps its values on the device; the driver checks them there.
        if !input.is_deferred() {
            let dims = binding.dims();
            if input.streams().values().len() != dims.hc_width() || input.ple_embedding().len() != dims.n {
                return Err(Error::InvalidDimension);
            }
            if input.streams().values().iter().chain(input.ple_embedding()).any(|x| !x.is_finite()) {
                return Err(Error::NonFinite);
            }
        }
        key.validate_initial(&binding.identity(), &input)?;
        Ok(PromptDeviceSource {
            binding: binding.identity(),
            context,
            input: SourceInput::Owned(input),
            original: Some(key),
        })
    }
}
impl PromptDeviceFinal {
    pub(in crate::qwen_forward) fn validate(
        &self,
        phase: &OriginalPromptPhase,
        binding: &BindingIdentity,
    ) -> Result<()> {
        if !self.binding.matches(binding) || !self.phase.same(phase) {
            return Err(Error::IdentityMismatch);
        }
        if let FinalProduct::Host(streams) = &self.product {
            if streams.len() != binding.dims().hc_width() {
                return Err(Error::IdentityMismatch);
            }
            if streams.iter().any(|value| !value.is_finite()) {
                return Err(Error::NonFinite);
            }
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn token(&self) -> TokenId {
        self.token
    }
    pub(in crate::qwen_forward) fn position(&self) -> Position {
        self.position
    }
    pub(in crate::qwen_forward) fn streams(&self) -> Result<&[f32]> {
        match &self.product {
            FinalProduct::Host(streams) => Ok(streams),
            FinalProduct::DeviceConditioning { .. } => Err(Error::IdentityMismatch),
        }
    }
    pub(in crate::qwen_forward) fn validate_conditioning(&self, next: TokenId) -> Result<()> {
        match &self.product {
            FinalProduct::DeviceConditioning { known_next } if *known_next == next => Ok(()),
            _ => Err(Error::IdentityMismatch),
        }
    }
}
impl Sources<'_, '_> {
    /// After the initial staging: the sources are still the ones validated, and the phase records the rows.
    pub(super) fn finish_initialize(&self, binding: &ModelBinding, cache: &DenseWeightCache<'_>) -> Result<()> {
        self.validate(binding, cache)?;
        if let Some(phase) = self.original_phase()? {
            phase.initialize(self.rows.len())?;
        }
        Ok(())
    }
    /// Before a GR read: the rows are validated and fully consumed (at `role`), and the phase
    /// agrees that the read is next.
    pub(in super::super) fn begin_read(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        role: GrRole,
    ) -> Result<()> {
        self.validate(binding, cache)?;
        if self.validated != self.rows.len() || self.role != role {
            return Err(Error::IdentityMismatch);
        }
        if let Some(phase) = self.original_phase()? {
            phase.prepare_read(role)?;
        }
        Ok(())
    }
    /// Deferred inputs (staged by the driver in one pass) are all or none of the rows, and need the stage.
    pub(super) fn check_staging(&self, staged: bool) -> Result<()> {
        let deferred = self.rows.iter().filter(|s| s.input.is_deferred()).count();
        if deferred != 0 && (deferred != self.rows.len() || !staged) || deferred == 0 && staged {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn original_phase(&self) -> Result<Option<Rc<OriginalPromptPhase>>> {
        let first =
            self.rows.first().ok_or(Error::IdentityMismatch)?.original.as_ref().map(OriginalPromptRowKey::phase);
        for row in &self.rows {
            match (&first, &row.original) {
                (Some(first), Some(row)) if first.same(&row.phase()) => {}
                (None, None) => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        Ok(first)
    }
    /// Every row's chronological key against the current phase. The whole-set checks (binding, Context, dense
    /// cache, consecutive positions) do not depend on the row, so they run once for the set, not once per row:
    /// the per-row form was quadratic in the chunk and re-checked the dense sources for every row.
    pub(in super::super) fn original_all(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        read: bool,
    ) -> Result<()> {
        if self.validated != 0 {
            return Err(Error::IdentityMismatch);
        }
        if self.rows.is_empty() {
            return Ok(());
        }
        self.validate(binding, cache)?;
        for index in 0..self.rows.len() {
            self.original_row(index, read)?;
            self.validated += 1;
        }
        Ok(())
    }
    pub(in super::super) fn original_row(&self, index: usize, read: bool) -> Result<TokenLayer> {
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let key = row.original.as_ref().ok_or(Error::IdentityMismatch)?;
        if key.ordinal() != index {
            return Err(Error::IdentityMismatch);
        }
        key.validate(&self.binding, &row.input, self.role, read)
    }
    pub(in super::super) fn validate(&self, binding: &ModelBinding, cache: &DenseWeightCache<'_>) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, cache.retained_context(binding, self.context)?)
        {
            return Err(Error::IdentityMismatch);
        }
        cache.validate(binding)?;
        for (row, s) in self.rows.iter().enumerate() {
            if !s.binding.matches(&self.binding)
                || !std::ptr::eq(s.context, self.context)
                || s.input.position().get()
                    != self.rows[0].input.position().get().checked_add(row as u64).ok_or(Error::Overflow)?
            {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(in super::super) fn current(
        &self,
        weights: PromptWeights<'_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        index: usize,
        role: GrRole,
    ) -> Result<TokenLayer> {
        let PromptWeights { binding, dense: cache } = weights;
        self.validate(binding, cache)?;
        if self.role != role || !std::ptr::eq(self.context, txn.cuda_context()?) {
            return Err(Error::IdentityMismatch);
        }
        txn.validate_binding(&self.binding)?;
        let s = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        txn.validate_input(s.input.token(), s.input.position())?;
        let layer = Self::role_layer(binding, role)?;
        let identity = TokenLayer::new(s.input.token(), s.input.position(), layer);
        identity.validate(txn.token(), txn.position(), layer)?;
        Ok(identity)
    }
    fn role_layer(binding: &ModelBinding, role: GrRole) -> Result<LayerId> {
        let layer = match role {
            GrRole::Attention(l) | GrRole::Ffn(l) => l,
            GrRole::Final => return Err(Error::IdentityMismatch),
        };
        LayerId::new(u64::from(layer), Dimension::new(u64::from(binding.layer_count()))?)
    }
}
