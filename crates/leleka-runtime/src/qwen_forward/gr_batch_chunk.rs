//! Closed prepared producer for the actual chunk FFN injection.
use super::*;
/// An immutable current-row input minted only by one of the three original
/// producer paths, within the caller's authentic chunk phase fence.
pub(in crate::qwen_forward) struct GrMicroInput {
    binding: BindingIdentity,
    role: GrRole,
    identity: TokenLayer,
    streams: Box<[f32]>,
}
impl GrMicroInput {
    pub(in crate::qwen_forward) fn validate_origin(
        &self,
        binding: &BindingIdentity,
        role: GrRole,
    ) -> Result<()> {
        if !self.binding.matches(binding) || self.role != role {
            return Err(Error::IdentityMismatch);
        }
        validate_streams(&self.streams)
    }
    pub(in crate::qwen_forward) fn identity(&self) -> TokenLayer {
        self.identity
    }
}

pub(in crate::qwen_forward) struct GrMicroAttention<'ctx> {
    bank: GrMicroAttentionBank<'ctx>,
    rows: Vec<DetachedGrRead>,
}
impl<'ctx> GrMicroAttention<'ctx> {
    pub(in crate::qwen_forward) fn into_parts(
        self,
    ) -> (GrMicroAttentionBank<'ctx>, Vec<DetachedGrRead>) {
        (self.bank, self.rows)
    }
}
pub(in crate::qwen_forward) struct GrMicroAttentionBank<'ctx> {
    pub(super) binding: BindingIdentity,
    pub(super) role: GrRole,
    pub(super) rows: Vec<TokenLayer>,
    pub(super) owner: Rc<()>,
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) failed: Rc<Cell<bool>>,
    pub(super) device: Option<GrMicroDevice<'ctx>>,
}
// Closed choice is made at Root's explicit actual micro collector, never
// guessed from T, cache contents or env. Legacy and Native owners keep their
// own whole-buffer arithmetic and completion rules.
pub(super) enum GrMicroDevice<'ctx> {
    Legacy(leleka_cuda_driver::GrMicrobatchRead<'ctx>),
    Native(leleka_cuda_driver::GrNativeBatch<'ctx>),
}
impl<'ctx> GrMicroDevice<'ctx> {
    pub(super) fn read(
        &mut self,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> std::result::Result<leleka_cuda_driver::GrMicroValues, DriverError> {
        match self {
            Self::Legacy(owner) => owner.read(weights, epsilon),
            Self::Native(_) => Err(DriverError::InvalidDriverValue(
                "native shared workspace required",
            )),
        }
    }
    pub(super) fn inject(
        &mut self,
        blocks: &[f32],
    ) -> std::result::Result<Box<[f32]>, DriverError> {
        match self {
            Self::Legacy(owner) => owner.inject(blocks),
            Self::Native(_) => Err(DriverError::InvalidDriverValue(
                "native shared workspace required",
            )),
        }
    }
    pub(super) fn read_native(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        context: &Context<'_>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<leleka_cuda_driver::GrMicroValues> {
        let mut workspace = cache
            .native_batch_workspace(binding, context)?
            .ok_or(Error::IdentityMismatch)?;
        match self {
            Self::Native(owner) => owner
                .read(weights, epsilon, &mut workspace)
                .map_err(micro_driver_error),
            Self::Legacy(_) => Err(Error::IdentityMismatch),
        }
    }
    pub(super) fn inject_native(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        context: &Context<'_>,
        blocks: &[f32],
    ) -> Result<Box<[f32]>> {
        let mut workspace = cache
            .native_batch_workspace(binding, context)?
            .ok_or(Error::IdentityMismatch)?;
        match self {
            Self::Native(owner) => owner
                .inject(blocks, &mut workspace)
                .map_err(micro_driver_error),
            Self::Legacy(_) => Err(Error::IdentityMismatch),
        }
    }
    pub(super) fn is_failed(&self) -> bool {
        match self {
            Self::Legacy(owner) => owner.is_failed(),
            Self::Native(owner) => owner.is_failed(),
        }
    }
    pub(super) fn close(self) -> std::result::Result<(), DriverError> {
        match self {
            Self::Legacy(owner) => owner.close(),
            Self::Native(owner) => owner.close(),
        }
    }
}

/// Consumes no row state: actual block and current real transaction were
/// validated before minting this coupling to the one corresponding bank row.
pub(in crate::qwen_forward) struct GrMicroAttentionBlock {
    pub(super) owner: Rc<()>,
    pub(super) identity: TokenLayer,
    pub(super) block: Box<[f32]>,
}
pub(super) fn save_micro_values(values: &[f32], count: usize) -> Result<Box<[f32]>> {
    validate_values(values, count)?;
    let mut saved = Vec::new();
    saved
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    saved.extend_from_slice(values);
    Ok(saved.into_boxed_slice())
}
pub(super) fn micro_driver_error(error: DriverError) -> Error {
    crate::bringup_trace!("DBG micro_driver_error(gr_batch_chunk): {error:?}");
    match error {
        DriverError::NonFiniteMmqOutput(_) => Error::NonFinite,
        DriverError::InvalidDriverValue("GR micro input finite" | "GR micro block finite") => {
            Error::NonFinite
        }
        other => driver_error(other),
    }
}
impl GrMicroAttentionBank<'_> {
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_device()
    }
    fn close_device(&mut self) -> Result<()> {
        if let Some(device) = self.device.take() {
            let result = device.close().map_err(micro_driver_error);
            if result.is_err() {
                self.failed.set(true);
            }
            result
        } else {
            Ok(())
        }
    }
}
impl Drop for GrMicroAttentionBank<'_> {
    fn drop(&mut self) {
        let _ = self.close_device();
    }
}
impl GrStage {
    fn mint_micro_input(
        binding: &ModelBinding,
        layer: LayerId,
        streams: &[f32],
        identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroInput> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        identity.validate(txn.token(), txn.position(), layer)?;
        Ok(GrMicroInput {
            binding: binding.identity(),
            role: GrRole::Attention(layer.get()),
            identity,
            streams: save_micro_values(streams, 10240)?,
        })
    }
    pub(in crate::qwen_forward) fn prepare_micro_initial(
        binding: &ModelBinding,
        layer: LayerId,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroInput> {
        txn.validate_binding(&binding.identity())?;
        if layer.get() != 0 {
            return Err(Error::IdentityMismatch);
        }
        let input = txn.input()?;
        txn.validate_input(input.token(), input.position())?;
        txn.validate_binding(input.binding_identity())?;
        // Copy before ending the immutable real InputReady borrow.
        let streams = save_micro_values(input.streams().values(), 10240)?;
        let identity = TokenLayer::new(input.token(), input.position(), layer);
        validate_layer(layer, binding.layer_count())?;
        identity.validate(txn.token(), txn.position(), layer)?;
        Ok(GrMicroInput {
            binding: binding.identity(),
            role: GrRole::Attention(layer.get()),
            identity,
            streams,
        })
    }
    pub(in crate::qwen_forward) fn prepare_micro_after_ple(
        binding: &ModelBinding,
        layer: LayerId,
        ple: &PleReady,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroInput> {
        txn.validate_binding(&binding.identity())?;
        if layer.get() != 1 {
            return Err(Error::IdentityMismatch);
        }
        ple.validate_origin(&binding.identity())?;
        ple.identity()
            .validate(txn.token(), txn.position(), layer)?;
        Self::mint_micro_input(binding, layer, ple.streams(), ple.identity(), txn)
    }
    pub(in crate::qwen_forward) fn prepare_micro_after_ffn(
        binding: &ModelBinding,
        layer: LayerId,
        previous: &InjectedResidual,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroInput> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        if layer.get() == 1 {
            return Err(Error::IdentityMismatch);
        }
        let prior = layer.get().checked_sub(1).ok_or(Error::IdentityMismatch)?;
        let previous_layer = LayerId::new(
            u64::from(prior),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        previous.validate_origin(&binding.identity(), GrRole::Ffn(prior))?;
        previous
            .identity
            .validate(txn.token(), txn.position(), previous_layer)?;
        Self::mint_micro_input(
            binding,
            layer,
            previous.streams(),
            TokenLayer::new(txn.token(), txn.position(), layer),
            txn,
        )
    }
    pub(in crate::qwen_forward) fn read_micro_attention<'ctx>(
        binding: &ModelBinding,
        context: &Context<'_>,
        inputs: Vec<GrMicroInput>,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<GrMicroAttention<'ctx>> {
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        if !(1..=64).contains(&inputs.len()) {
            return Err(Error::InvalidDimension);
        }
        let role = inputs[0].role;
        let layer = inputs[0].identity.layer();
        let first = inputs[0].identity.position().get();
        if role != GrRole::Attention(layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let mut streams = Vec::new();
        streams
            .try_reserve_exact(inputs.len() * 10240)
            .map_err(|_| Error::InputAllocation)?;
        let mut identities = Vec::new();
        identities
            .try_reserve_exact(inputs.len())
            .map_err(|_| Error::InputAllocation)?;
        for (index, input) in inputs.iter().enumerate() {
            input.validate_origin(&binding.identity(), role)?;
            if input.identity.layer() != layer
                || input.identity.position().get()
                    != first.checked_add(index as u64).ok_or(Error::Overflow)?
            {
                return Err(Error::IdentityMismatch);
            }
            streams.extend_from_slice(&input.streams);
            identities.push(input.identity);
        }
        let resident = cache.gr(binding, role)?;
        if !resident.weights.matches(&binding.identity(), role) {
            return Err(Error::IdentityMismatch);
        }
        let weights = cache
            .gr_buffers(resident)?
            .map(|w| w.ok_or(Error::IdentityMismatch));
        let [gamma, down, up, inject] = weights;
        let mut device = GrMicroDevice::Legacy(
            context
                .gr_microbatch_read(inputs.len(), &streams)
                .map_err(micro_driver_error)?,
        );
        let result = (|| {
            let values = device
                .read([gamma?, down?, up?, inject?], resident.weights.epsilon())
                .map_err(micro_driver_error)?;
            validate_values(&values.mixed, inputs.len() * 2560)?;
            validate_values(&values.inject, inputs.len() * 4)?;
            let mut rows = Vec::new();
            rows.try_reserve_exact(inputs.len())
                .map_err(|_| Error::InputAllocation)?;
            for (index, input) in inputs.into_iter().enumerate() {
                rows.push(DetachedGrRead::from_micro_ready(
                    ResidualReady {
                        binding: input.binding,
                        identity: input.identity,
                        role: input.role,
                        streams: input.streams,
                        mixed: save_micro_values(
                            &values.mixed[index * 2560..(index + 1) * 2560],
                            2560,
                        )?,
                        inject: values.inject[index * 4..(index + 1) * 4]
                            .try_into()
                            .map_err(|_| Error::InvalidDimension)?,
                    },
                    Rc::clone(&failed),
                ));
            }
            cache.retained_context(binding, context)?;
            Ok(rows)
        })();
        let rows = match result {
            Ok(rows) => rows,
            Err(primary) => {
                if device.is_failed() {
                    failed.set(true);
                }
                let cleanup = device.close().map_err(micro_driver_error);
                if cleanup.is_err() {
                    failed.set(true);
                }
                return Err(primary);
            }
        };
        Ok(GrMicroAttention {
            rows,
            bank: GrMicroAttentionBank {
                binding: binding.identity(),
                role,
                rows: identities,
                owner: Rc::new(()),
                context,
                failed,
                device: Some(device),
            },
        })
    }
    pub(in crate::qwen_forward) fn read_micro_attention_native<'ctx>(
        binding: &ModelBinding,
        context: &Context<'_>,
        inputs: Vec<GrMicroInput>,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<GrMicroAttention<'ctx>> {
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        if inputs.is_empty() || inputs.len()>cache.native_prompt_capacity(binding,context)? {
            return Err(Error::InvalidDimension);
        }
        let role = inputs[0].role;
        let layer = inputs[0].identity.layer();
        let first = inputs[0].identity.position().get();
        if role != GrRole::Attention(layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let mut streams = Vec::new();
        streams
            .try_reserve_exact(inputs.len() * 10240)
            .map_err(|_| Error::InputAllocation)?;
        let mut identities = Vec::new();
        identities
            .try_reserve_exact(inputs.len())
            .map_err(|_| Error::InputAllocation)?;
        for (index, input) in inputs.iter().enumerate() {
            input.validate_origin(&binding.identity(), role)?;
            if input.identity.layer() != layer
                || input.identity.position().get()
                    != first.checked_add(index as u64).ok_or(Error::Overflow)?
            {
                return Err(Error::IdentityMismatch);
            }
            streams.extend_from_slice(&input.streams);
            identities.push(input.identity);
        }
        let resident = cache.gr(binding, role)?;
        if !resident.weights.matches(&binding.identity(), role) {
            return Err(Error::IdentityMismatch);
        }
        let weights = cache
            .gr_buffers(resident)?
            .map(|w| w.ok_or(Error::IdentityMismatch));
        let [gamma, down, up, inject] = weights;
        // Actual owned baseline config39b9 selects Original HighOnly.
        // Hi+low must use a separately identity-bound factory, not env inference.
        let mut device = GrMicroDevice::Native(
            if cache.native_prompt_capacity(binding,context)?==64 {context.gr_native_batch(inputs.len(),&streams,leleka_cuda_driver::GrNativeProfile::HighOnly)}else{context.gr_native_prompt_batch(inputs.len(),&streams,leleka_cuda_driver::GrNativeProfile::HighOnly)}
                .map_err(micro_driver_error)?,
        );
        let result = (|| {
            let values = device.read_native(
                binding,
                cache,
                context,
                [gamma?, down?, up?, inject?],
                resident.weights.epsilon(),
            )?;
            validate_values(&values.mixed, inputs.len() * 2560)?;
            validate_values(&values.inject, inputs.len() * 4)?;
            let mut rows = Vec::new();
            rows.try_reserve_exact(inputs.len())
                .map_err(|_| Error::InputAllocation)?;
            for (index, input) in inputs.into_iter().enumerate() {
                rows.push(DetachedGrRead::from_micro_ready(
                    ResidualReady {
                        binding: input.binding,
                        identity: input.identity,
                        role: input.role,
                        streams: input.streams,
                        mixed: save_micro_values(
                            &values.mixed[index * 2560..(index + 1) * 2560],
                            2560,
                        )?,
                        inject: values.inject[index * 4..(index + 1) * 4]
                            .try_into()
                            .map_err(|_| Error::InvalidDimension)?,
                    },
                    Rc::clone(&failed),
                ));
            }
            cache.retained_context(binding, context)?;
            Ok(rows)
        })();
        let rows = match result {
            Ok(rows) => rows,
            Err(primary) => {
                if device.is_failed() {
                    failed.set(true);
                }
                let cleanup = device.close().map_err(micro_driver_error);
                if cleanup.is_err() {
                    failed.set(true);
                }
                return Err(primary);
            }
        };
        Ok(GrMicroAttention {
            rows,
            bank: GrMicroAttentionBank {
                binding: binding.identity(),
                role,
                rows: identities,
                owner: Rc::new(()),
                context,
                failed,
                device: Some(device),
            },
        })
    }
    pub(in crate::qwen_forward) fn prepare_micro_attention_block(
        binding: &ModelBinding,
        bank: &GrMicroAttentionBank<'_>,
        index: usize,
        read: &DetachedGrRead,
        block: &[f32],
        identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroAttentionBlock> {
        read.retained_handoff_available()?;
        txn.validate_binding(&binding.identity())?;
        if !bank.binding.matches(&binding.identity())
            || bank.failed.get()
            || !std::ptr::eq(bank.context, txn.cuda_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        let expected = *bank.rows.get(index).ok_or(Error::IdentityMismatch)?;
        read.ready().validate_origin(&bank.binding, bank.role)?;
        read.validate_retained_transport(&bank.failed)?;
        expected.validate(txn.token(), txn.position(), expected.layer())?;
        if identity != expected || read.ready().identity() != expected {
            return Err(Error::IdentityMismatch);
        }
        let block = save_micro_values(block, 2560)?;
        // Original single-use detached row remains the source of publication.
        read.claim_retained_handoff(&bank.failed)?;
        Ok(GrMicroAttentionBlock {
            owner: Rc::clone(&bank.owner),
            identity,
            block,
        })
    }
}

pub(in crate::qwen_forward) struct GrBatchRow {
    ready: ResidualReady,
    block: Box<[f32]>,
}
impl GrStage {
    pub(in crate::qwen_forward) fn prepare_detached_batch_injection(
        binding: &ModelBinding,
        owner: DetachedGrRead,
        block: &[f32],
        identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrBatchRow> {
        let ready = owner.into_ffn_ready(binding, txn)?;
        if ready.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        validate_values(block, 2560)?;
        let mut saved = Vec::new();
        saved
            .try_reserve_exact(2560)
            .map_err(|_| Error::InputAllocation)?;
        saved.extend_from_slice(block);
        Ok(GrBatchRow {
            ready,
            block: saved.into_boxed_slice(),
        })
    }
    pub(in crate::qwen_forward) fn prepare_batch_injection(
        binding: &ModelBinding,
        owner: GrRead<'_, '_>,
        block: &[f32],
        block_identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrBatchRow> {
        if owner.injected {
            return Err(Error::IdentityMismatch);
        }
        let read = &owner.ready;
        txn.validate_binding(&binding.identity())?;
        read.validate_origin(
            &binding.identity(),
            GrRole::Ffn(read.identity.layer().get()),
        )?;
        read.identity
            .validate(txn.token(), txn.position(), read.identity.layer())?;
        if read.identity != block_identity {
            return Err(Error::IdentityMismatch);
        }
        validate_streams(&read.streams)?;
        validate_values(&read.inject, 4)?;
        validate_values(block, 2560)?;
        let context = txn.cuda_context()?;
        if let Some(scratch) = owner.scratch.as_ref() {
            if !scratch.binding.matches(&read.binding) {
                return Err(Error::IdentityMismatch);
            }
            scratch.buffer(context)?;
        }
        let mut saved = Vec::new();
        saved
            .try_reserve_exact(2560)
            .map_err(|_| Error::InputAllocation)?;
        saved.extend_from_slice(block);
        // End the exclusive residual scratch lease. The immutable host ready
        // producer retains the exact original bytes for the batch injection.
        Ok(GrBatchRow {
            ready: owner.ready,
            block: saved.into_boxed_slice(),
        })
    }
    pub(in crate::qwen_forward) fn inject_batch(
        binding: &ModelBinding,
        context: &Context<'_>,
        rows: Vec<GrBatchRow>,
        cache: &DenseWeightCache<'_>,
    ) -> Result<Vec<InjectedResidual>> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Gr,
        );
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        if !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        let role = rows[0].ready.role;
        let layer = rows[0].ready.identity.layer();
        let first = rows[0].ready.identity.position().get();
        let mut streams = Vec::new();
        let mut blocks = Vec::new();
        let mut injects = Vec::new();
        streams
            .try_reserve_exact(rows.len() * 10240)
            .map_err(|_| Error::InputAllocation)?;
        blocks
            .try_reserve_exact(rows.len() * 2560)
            .map_err(|_| Error::InputAllocation)?;
        injects
            .try_reserve_exact(rows.len() * 4)
            .map_err(|_| Error::InputAllocation)?;
        for (i, row) in rows.iter().enumerate() {
            row.ready.validate_origin(&binding.identity(), role)?;
            if row.ready.identity.layer() != layer
                || row.ready.identity.position().get() != first + i as u64
            {
                return Err(Error::IdentityMismatch);
            }
            validate_streams(&row.ready.streams)?;
            validate_values(&row.block, 2560)?;
            validate_values(&row.ready.inject, 4)?;
            streams.extend_from_slice(&row.ready.streams);
            blocks.extend_from_slice(&row.block);
            injects.extend_from_slice(&row.ready.inject);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            let shape = match rows.len() {
                1 => Some(leleka_cuda_driver::GrBatchInjectShape::T1),
                2 => Some(leleka_cuda_driver::GrBatchInjectShape::T2),
                3 => Some(leleka_cuda_driver::GrBatchInjectShape::T3),
                _ => None,
            };
            let queued = if let Some(shape) = shape
                && let Some(mut workspace) = cache.gr_batch_workspace(binding, context)?
            {
                let result = workspace
                    .inject(context, shape, &streams, &blocks, &injects)
                    .map_err(|error| match error {
                        leleka_cuda_driver::Error::InvalidDriverValue(
                            "GR batch injection finite input",
                        ) => Error::NonFinite,
                        other => driver_error(other),
                    });
                if workspace.is_failed() || context.is_poisoned() {
                    failed.set(true);
                }
                Some(result)
            } else {
                None
            };
            // The exclusive scratch lease ends before host finite validation
            // or publication of any original row capability.
            if let Some(values) = queued {
                let values = values?;
                if values.len() != rows.len() * 10240 {
                    return Err(Error::InvalidDimension);
                }
                validate_values(&values, rows.len() * 10240)?;
                let mut completed = Vec::new();
                completed
                    .try_reserve_exact(rows.len())
                    .map_err(|_| Error::InputAllocation)?;
                for (row, column) in rows.into_iter().zip(values.as_chunks::<10240>().0) {
                    let mut copied = Vec::new();
                    copied
                        .try_reserve_exact(10240)
                        .map_err(|_| Error::InputAllocation)?;
                    copied.extend_from_slice(column);
                    completed.push(InjectedResidual::from_candidates(
                        row.ready.identity,
                        row.ready.binding,
                        row.ready.role,
                        copied.into_boxed_slice(),
                    )?);
                }
                cache.retained_context(binding, context)?;
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                cache.test_record_gr_batch_completed(binding, context)?;
                return Ok(completed);
            }
        }
        admit_budget(context, rows.len() * (2 * 40960 + 10240 + 16))?;
        let (mut residual, mut output, mut injection, mut candidate) = (None, None, None, None);
        let result = (|| {
            residual = Some(upload_f32(context, &streams)?);
            output = Some(upload_f32(context, &blocks)?);
            injection = Some(upload_f32(context, &injects)?);
            candidate = Some(context.allocate(rows.len() * 40960).map_err(driver_error)?);
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            cache
                .chunk_modules(binding, context)?
                .gr(context)?
                .inject(
                    rows.len(),
                    residual.as_ref().ok_or(Error::CudaExecution)?,
                    output.as_ref().ok_or(Error::CudaExecution)?,
                    injection.as_ref().ok_or(Error::CudaExecution)?,
                    candidate.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error)?;
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
            context
                .gr_batch_inject_residual_f32(
                    rows.len(),
                    residual.as_ref().ok_or(Error::CudaExecution)?,
                    output.as_ref().ok_or(Error::CudaExecution)?,
                    injection.as_ref().ok_or(Error::CudaExecution)?,
                    candidate.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error)?;
            let values = download_f32(
                candidate.as_ref().ok_or(Error::CudaExecution)?,
                rows.len() * 10240,
            )?;
            let mut completed = Vec::new();
            completed
                .try_reserve_exact(rows.len())
                .map_err(|_| Error::InputAllocation)?;
            for (row, column) in rows.into_iter().zip(values.as_chunks::<10240>().0) {
                let mut copied = Vec::new();
                copied
                    .try_reserve_exact(10240)
                    .map_err(|_| Error::InputAllocation)?;
                copied.extend_from_slice(column);
                completed.push(InjectedResidual::from_candidates(
                    row.ready.identity,
                    row.ready.binding,
                    row.ready.role,
                    copied.into_boxed_slice(),
                )?);
            }
            Ok(completed)
        })();
        // Attempt every owned release even after a CUDA or finite refusal.
        let mut cleanup = Ok(());
        for buffer in [candidate, injection, output, residual]
            .into_iter()
            .flatten()
        {
            let released = buffer.release().map_err(driver_error);
            if cleanup.is_ok() {
                cleanup = released;
            }
        }
        if cleanup.is_err() || matches!(result, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        result.and_then(|value| cleanup.map(|()| value))
    }
}
