//! Moved out of the parent module by STRA-338: impl GrStage.

#[allow(unused_imports)]
use super::*;

impl GrStage {
    pub(super) fn mint_micro_input(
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
