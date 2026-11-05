//! Moved out of the parent module by STRA-338: impl Chain (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> Chain<'ctx> {
    // ONE drain for conv, QK, beta sigmoid, gates, recurrence, out-norm and a
    // full finite scan of every stage output. The scalar chain's twelve
    // intermediate host readbacks and its separate launch fences are gone; the
    // arithmetic assets, operand order and finite boundaries are the same, and
    // the earliest non-finite stage still refuses the row. Nothing is published
    // unless the complete drain was clean.
    pub(in super::super::super) fn run_row_queue(
        &mut self,
        queue: &mut GdnRowQueue<'ctx>,
        inputs: QueueInputs<'_, 'ctx>,
    ) -> Result<QueuedRow> {
        self.check()?;
        if self.verification_pool.is_some() || self.qk_workspace.is_none() {
            return Err(Error::IdentityMismatch);
        }
        // Product allocations first: all of them are chain slots, so any later
        // refusal is freed or returned by the ordinary drain.
        let raw = self.reserve_device(Role::Raw)?;
        let next = self.reserve_device(Role::NextHistory)?;
        let h = self.reserve_device(Role::H)?;
        let qk = self.reserve_qk_device()?;
        let sigmoid = self.reserve_device(Role::Beta)?;
        let gate = self.reserve_device(Role::Gate)?;
        let readout = self.reserve_device(Role::Readout)?;
        let normalized = self.reserve_device(Role::Normalized)?;
        let drained = (|| -> Result<_> {
            let this = &*self;
            let history = this.buffer(inputs.history, Role::History)?;
            let qkv = match &inputs.qkv {
                QkvInput::Host(product) => Some(this.buffer(product, Role::Qkv)?),
                QkvInput::Columns { .. } => None,
            };
            let alpha = this.operand_buffer(inputs.alpha, Role::Alpha)?;
            let beta_raw = this.operand_buffer(inputs.beta_raw, Role::BetaRaw)?;
            let z = this.operand_buffer(inputs.z, Role::Z)?;
            let raw_buffer = this.operand_buffer(&raw, Role::Raw)?;
            let next_buffer = this.operand_buffer(&next, Role::NextHistory)?;
            let h_buffer = this.operand_buffer(&h, Role::H)?;
            let qk_buffer = this.operand_buffer(&qk, Role::Qk)?;
            let sigmoid_buffer = this.operand_buffer(&sigmoid, Role::Beta)?;
            let gate_buffer = this.operand_buffer(&gate, Role::Gate)?;
            let readout_buffer = this.operand_buffer(&readout, Role::Readout)?;
            let normalized_buffer = this.operand_buffer(&normalized, Role::Normalized)?;
            let mut prefix = queue.begin().map_err(driver_error)?;
            if let QkvInput::Columns { buffer, row } = &inputs.qkv {
                prefix.scan_qkv_columns(buffer, *row).map_err(driver_error)?;
            }
            prefix.scan_alpha(alpha).map_err(driver_error)?;
            prefix.scan_beta_raw(beta_raw).map_err(driver_error)?;
            match (&inputs.qkv, qkv) {
                (QkvInput::Host(_), Some(qkv)) => prefix
                    .conv_silu(history, qkv, inputs.conv_weights, next_buffer, raw_buffer, h_buffer)
                    .map_err(driver_error)?,
                (QkvInput::Columns { buffer, row }, None) => prefix
                    .conv_silu_columns(
                        history,
                        buffer,
                        *row,
                        inputs.conv_weights,
                        next_buffer,
                        raw_buffer,
                        h_buffer,
                    )
                    .map_err(driver_error)?,
                _ => return Err(Error::IdentityMismatch),
            }
            prefix.qk_l2(h_buffer, qk_buffer, inputs.epsilon).map_err(driver_error)?;
            prefix.beta_sigmoid(beta_raw, sigmoid_buffer).map_err(driver_error)?;
            prefix
                .gate_softplus(alpha, inputs.dt, inputs.a, gate_buffer)
                .map_err(driver_error)?;
            prefix
                .recurrence(
                    inputs.state,
                    qk_buffer,
                    h_buffer,
                    gate_buffer,
                    sigmoid_buffer,
                    inputs.next_state,
                    readout_buffer,
                )
                .map_err(driver_error)?;
            prefix.scan_z(z).map_err(driver_error)?;
            prefix
                .out_norm(readout_buffer, z, inputs.gamma, normalized_buffer, inputs.epsilon)
                .map_err(driver_error)?;
            prefix.fetch_next_history(next_buffer).map_err(driver_error)?;
            prefix.finish().map_err(driver_error)
        })();
        let completion = match drained {
            Ok(completion) => completion,
            Err(primary) => {
                self.note(primary);
                return Err(primary);
            }
        };
        // A completed numerical refusal is the same NonFinite as the scalar
        // chain's full readback validation; no history is returned.
        let values = completion
            .into_next_history()
            .map_err(|_| Error::NonFinite)?;
        validate_values(&values, Role::NextHistory.count())?;
        Ok(QueuedRow {
            next_history: Product {
                slot: next.slot,
                role: Role::NextHistory,
                epoch: next.epoch.clone(),
                values,
            },
            normalized: self.complete(normalized),
        })
    }
    pub(in super::super::super) fn borrow_recurrence<'chain>(
        &'chain mut self,
        row: &super::super::super::super::session::chunk::GdnChunkRow,
        products: [&'chain Product; 4],
    ) -> Result<RecurrenceBorrow<'chain, 'ctx>> {
        self.check()?;
        if row.identity() != self.identity {
            return Err(Error::IdentityMismatch);
        }
        let roles = [Role::Qk, Role::H, Role::Gate, Role::Beta];
        // Validate every source/witness before freeing anything. Product fields
        // are private and only completed producers can mint these identities.
        for (product, role) in products.into_iter().zip(roles) {
            self.buffer(product, role)?;
        }
        let slots = products.map(|product| product.slot);
        for (index, slot) in slots.iter().enumerate() {
            if slots[..index].contains(slot) {
                return Err(Error::IdentityMismatch);
            }
        }
        // History has already been consumed as its unchanged canonical host
        // product. Retain only the four current recurrence input allocations.
        self.release_in_scope(&slots)?;
        Ok(RecurrenceBorrow {
            row: row.readout_key(),
            scope: Rc::clone(&self.epoch),
            chain: self,
            products,
        })
    }
    pub(in super::super::super) fn borrow_scalar_recurrence<'chain>(
        &'chain mut self,
        prior: &super::super::super::GdnPrior,
        txn: &super::super::super::QwenStepTxn<'_, '_>,
        products: [&'chain Product; 4],
    ) -> Result<ScalarRecurrenceBorrow<'chain, 'ctx>> {
        txn.validate_binding(&self.binding)?;
        txn.validate_input(self.identity.token(), self.identity.position())?;
        txn.validate_gdn_prior(prior, self.identity.layer())?;
        self.validate(txn.cuda_context()?, &self.binding, self.identity)?;
        for (product, role) in products
            .into_iter()
            .zip([Role::Qk, Role::H, Role::Gate, Role::Beta])
        {
            self.buffer(product, role)?;
        }
        let slots = products.map(|product| product.slot);
        for (index, slot) in slots.iter().enumerate() {
            if slots[..index].contains(slot) {
                return Err(Error::IdentityMismatch);
            }
        }
        // All witnesses and current producer identities precede any cleanup.
        self.release_in_scope(&slots)?;
        Ok(ScalarRecurrenceBorrow {
            prior: prior.clone(),
            scope: Rc::clone(&self.epoch),
            chain: self,
            products,
        })
    }
    pub(in super::super::super) fn release_chunk_sources(&mut self) -> Result<()> {
        self.release_in_scope(&[])
    }
    pub(in super::super) fn release_in_scope(&mut self, retained: &[usize]) -> Result<()> {
        let mut error = None;
        for slot in (0..self.buffers.len()).rev() {
            if !retained.contains(&slot)
                && let Some(buffer) = self.buffers[slot].take()
            {
                let failure = if self.qk_return.as_ref().is_some_and(|v| v.slot == slot) {
                    let returning = self.qk_return.take().expect("actual retained QK slot");
                    returning.owner.put(buffer).err()
                } else if let Some((_, role)) = self.fixed_slots.iter().find(|(actual, _)| *actual == slot) {
                    self.return_fixed(*role, buffer)
                } else {
                    self.free(buffer)
                };
                if let Some(failure) = failure { error.get_or_insert(failure); }
            }
        }
        // Keep every vacated slot until ordinary drain rotates the epoch.
        // Later readout/Z products append; no stale product can alias a reused
        // slot while the completed readout still carries this exact scope.
        error.map_or(Ok(()), Err)
    }
    pub(in super::super) fn track(&mut self, role: Role, buffer: DeviceBuffer<'ctx>, values: Box<[f32]>) -> Product {
        let slot = self.buffers.len();
        if self.verification_pool.is_some() && matches!(role, Role::Qk | Role::H | Role::Gate | Role::Beta | Role::Readout) {
            self.fixed_slots.push((slot, role));
        }
        self.buffers.push(Some(buffer));
        Product {
            slot,
            role,
            epoch: self.epoch.clone(),
            values,
        }
    }
    pub(in super::super::super) fn upload(&mut self, role: Role, values: &[f32]) -> Result<Product> {
        self.check()?;
        if !matches!(
            role,
            Role::Input | Role::History | Role::Conv | Role::Dt | Role::A | Role::Gamma
        ) {
            return Err(Error::IdentityMismatch);
        }
        self.upload_values(role, values)
    }
    // Only this importer can admit computed QKV: the real sealed producer
    // must pass all original branch/source/provider/one-use checks first.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super::super) fn import_projected_qkv(
        &mut self,
        projection: &mut super::super::super::super::q6_attention_columns::ProjectionRow<'_, '_>,
        binding: &super::super::super::ModelBinding,
        cache: &super::super::super::DenseWeightCache<'_>,
        txn: &super::super::super::QwenStepTxn<'_, '_>,
        layer: super::super::super::LayerId,
        input: &super::super::super::ResidualReady,
    ) -> Result<Product> {
        self.validate(txn.cuda_context()?, &binding.identity(), input.identity())?;
        let values = projection.take(
            binding,
            cache,
            txn,
            layer,
            input,
            super::super::super::super::q6_attention_columns::Role::GdnQkv,
        )?;
        self.upload_values(Role::Qkv, &values)
    }
}
