//! The queued row of the GDN chain: conv, q/k norm, beta sigmoid, gates, recurrence and out-norm in ONE driver drain.
//! The scalar chain's intermediate host readbacks and fences are gone; every stage output is still scanned for finite
//! values and nothing is published unless the whole drain was clean. Also lends recurrence inputs to the caller.
use crate::qwen_forward::gdn::shape_of;

use super::{
    Chain, DeviceBuffer, DeviceOperand, Error, GdnLayerInput, GdnRowQueue, Product, QkvInput, QueueInputs, QueuedRow,
    Rc, RecurrenceBorrow, Result, Role, ScalarRecurrenceBorrow, driver_error, validate_values,
};
use leleka_cuda_driver::{GdnConvBuffers, GdnOutNormBuffers, GdnRecurrenceBuffers, GdnRowCompletion, GdnRowPrefix};

fn check_distinct_slots(slots: &[usize; 4]) -> Result<()> {
    for (index, slot) in slots.iter().enumerate() {
        if slots[..index].contains(slot) {
            return Err(Error::IdentityMismatch);
        }
    }
    Ok(())
}

// The eight chain slots one queued row writes.
struct RowSlots {
    raw: DeviceOperand,
    next: DeviceOperand,
    h: DeviceOperand,
    qk: DeviceOperand,
    sigmoid: DeviceOperand,
    gate: DeviceOperand,
    readout: DeviceOperand,
    normalized: DeviceOperand,
}
// The device buffers behind the row's inputs and outputs, resolved in the original order.
struct RowInputBuffers<'a, 'ctx> {
    history: &'a DeviceBuffer<'ctx>,
    qkv: Option<&'a DeviceBuffer<'ctx>>,
    alpha: &'a DeviceBuffer<'ctx>,
    beta_raw: &'a DeviceBuffer<'ctx>,
    z: &'a DeviceBuffer<'ctx>,
}
struct RowOutputBuffers<'a, 'ctx> {
    raw: &'a DeviceBuffer<'ctx>,
    next: &'a DeviceBuffer<'ctx>,
    h: &'a DeviceBuffer<'ctx>,
    qk: &'a DeviceBuffer<'ctx>,
    sigmoid: &'a DeviceBuffer<'ctx>,
    gate: &'a DeviceBuffer<'ctx>,
    readout: &'a DeviceBuffer<'ctx>,
    normalized: &'a DeviceBuffer<'ctx>,
}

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
        let slots = self.reserve_row_slots()?;
        let drained = self.drain_row_queue(queue, &inputs, &slots);
        let completion = self.note_err(drained)?;
        // A completed numerical refusal is the same NonFinite as the scalar
        // chain's full readback validation; no history is returned.
        let values = completion.into_next_history().map_err(|_| Error::NonFinite)?;
        validate_values(&values, Role::NextHistory.count(shape_of(self.context)))?;
        Ok(QueuedRow {
            next_history: Product {
                slot: slots.next.slot,
                role: Role::NextHistory,
                epoch: slots.next.epoch.clone(),
                values,
            },
            normalized: self.complete(slots.normalized),
        })
    }
    fn reserve_row_slots(&mut self) -> Result<RowSlots> {
        let raw = self.reserve_device(Role::Raw)?;
        let next = self.reserve_device(Role::NextHistory)?;
        let h = self.reserve_device(Role::H)?;
        let qk = self.reserve_qk_device()?;
        let sigmoid = self.reserve_device(Role::Beta)?;
        let gate = self.reserve_device(Role::Gate)?;
        let readout = self.reserve_device(Role::Readout)?;
        let normalized = self.reserve_device(Role::Normalized)?;
        Ok(RowSlots { raw, next, h, qk, sigmoid, gate, readout, normalized })
    }
    fn drain_row_queue(
        &self,
        queue: &mut GdnRowQueue<'ctx>,
        inputs: &QueueInputs<'_, 'ctx>,
        slots: &RowSlots,
    ) -> Result<GdnRowCompletion> {
        let ins = self.row_input_buffers(inputs)?;
        let outs = self.row_output_buffers(slots)?;
        let mut prefix = queue.begin().map_err(driver_error)?;
        Self::drain_row_inputs(&mut prefix, inputs, &ins, &outs)?;
        Self::drain_row_stages(prefix, inputs, &ins, &outs)
    }
    fn row_input_buffers<'a>(&'a self, inputs: &QueueInputs<'a, 'ctx>) -> Result<RowInputBuffers<'a, 'ctx>> {
        let history = self.buffer(inputs.history, Role::History)?;
        let qkv = match &inputs.qkv {
            QkvInput::Host(product) => Some(self.buffer(product, Role::Qkv)?),
            QkvInput::Columns { .. } => None,
        };
        let alpha = self.operand_buffer(inputs.alpha, Role::Alpha)?;
        let beta_raw = self.operand_buffer(inputs.beta_raw, Role::BetaRaw)?;
        let z = self.operand_buffer(inputs.z, Role::Z)?;
        Ok(RowInputBuffers { history, qkv, alpha, beta_raw, z })
    }
    fn row_output_buffers<'a>(&'a self, slots: &RowSlots) -> Result<RowOutputBuffers<'a, 'ctx>> {
        let raw = self.operand_buffer(&slots.raw, Role::Raw)?;
        let next = self.operand_buffer(&slots.next, Role::NextHistory)?;
        let h = self.operand_buffer(&slots.h, Role::H)?;
        let qk = self.operand_buffer(&slots.qk, Role::Qk)?;
        let sigmoid = self.operand_buffer(&slots.sigmoid, Role::Beta)?;
        let gate = self.operand_buffer(&slots.gate, Role::Gate)?;
        let readout = self.operand_buffer(&slots.readout, Role::Readout)?;
        let normalized = self.operand_buffer(&slots.normalized, Role::Normalized)?;
        Ok(RowOutputBuffers { raw, next, h, qk, sigmoid, gate, readout, normalized })
    }
    /// The six convolution owners of one row over the given QKV owner.
    fn conv_buffers<'l>(
        ins: &RowInputBuffers<'l, 'ctx>,
        inputs: &QueueInputs<'l, 'ctx>,
        outs: &RowOutputBuffers<'l, 'ctx>,
        qkv: &'l DeviceBuffer<'l>,
    ) -> GdnConvBuffers<'l> {
        GdnConvBuffers {
            history: ins.history,
            qkv,
            weights: inputs.conv_weights,
            next_history: outs.next,
            raw: outs.raw,
            h: outs.h,
        }
    }
    fn drain_row_inputs<'l>(
        prefix: &mut GdnRowPrefix<'l, 'ctx>,
        inputs: &QueueInputs<'l, 'ctx>,
        ins: &RowInputBuffers<'l, 'ctx>,
        outs: &RowOutputBuffers<'l, 'ctx>,
    ) -> Result<()> {
        if let QkvInput::Columns { buffer, row } = &inputs.qkv {
            prefix.scan_qkv_columns(buffer, *row).map_err(driver_error)?;
        }
        prefix.scan_alpha(ins.alpha).map_err(driver_error)?;
        prefix.scan_beta_raw(ins.beta_raw).map_err(driver_error)?;
        match (&inputs.qkv, ins.qkv) {
            (QkvInput::Host(_), Some(qkv)) => {
                prefix.conv_silu(Self::conv_buffers(ins, inputs, outs, qkv)).map_err(driver_error)?
            }
            (QkvInput::Columns { buffer, row }, None) => {
                prefix.conv_silu_columns(Self::conv_buffers(ins, inputs, outs, buffer), *row).map_err(driver_error)?
            }
            _ => return Err(Error::IdentityMismatch),
        }
        Ok(())
    }
    fn drain_row_stages<'l>(
        mut prefix: GdnRowPrefix<'l, 'ctx>,
        inputs: &QueueInputs<'l, 'ctx>,
        ins: &RowInputBuffers<'l, 'ctx>,
        outs: &RowOutputBuffers<'l, 'ctx>,
    ) -> Result<GdnRowCompletion> {
        prefix.qk_l2(outs.h, outs.qk, inputs.epsilon).map_err(driver_error)?;
        prefix.beta_sigmoid(ins.beta_raw, outs.sigmoid).map_err(driver_error)?;
        prefix.gate_softplus(ins.alpha, inputs.dt, inputs.a, outs.gate).map_err(driver_error)?;
        prefix
            .recurrence(GdnRecurrenceBuffers {
                state: inputs.state,
                qk: outs.qk,
                h: outs.h,
                gate: outs.gate,
                beta: outs.sigmoid,
                next_state: inputs.next_state,
                readout: outs.readout,
            })
            .map_err(driver_error)?;
        prefix.scan_z(ins.z).map_err(driver_error)?;
        let norm =
            GdnOutNormBuffers { readout: outs.readout, z: ins.z, gamma: inputs.gamma, normalized: outs.normalized };
        prefix.out_norm(norm, inputs.epsilon).map_err(driver_error)?;
        prefix.fetch_next_history(outs.next).map_err(driver_error)?;
        prefix.finish().map_err(driver_error)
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
        Ok(RecurrenceBorrow { row: row.readout_key(), scope: Rc::clone(&self.epoch), chain: self, products })
    }
    fn validate_scalar_txn(
        &self,
        prior: &super::super::super::GdnPrior,
        txn: &super::super::super::QwenStepTxn<'_, '_>,
    ) -> Result<()> {
        txn.validate_binding(&self.binding)?;
        txn.validate_input(self.identity.token(), self.identity.position())?;
        txn.validate_gdn_prior(prior, self.identity.layer())?;
        self.validate(txn.cuda_context()?, &self.binding, self.identity)
    }
    pub(in super::super::super) fn borrow_scalar_recurrence<'chain>(
        &'chain mut self,
        prior: &super::super::super::GdnPrior,
        txn: &super::super::super::QwenStepTxn<'_, '_>,
        products: [&'chain Product; 4],
    ) -> Result<ScalarRecurrenceBorrow<'chain, 'ctx>> {
        self.validate_scalar_txn(prior, txn)?;
        for (product, role) in products.into_iter().zip([Role::Qk, Role::H, Role::Gate, Role::Beta]) {
            self.buffer(product, role)?;
        }
        let slots = products.map(|product| product.slot);
        check_distinct_slots(&slots)?;
        // All witnesses and current producer identities precede any cleanup.
        self.release_in_scope(&slots)?;
        Ok(ScalarRecurrenceBorrow { prior: prior.clone(), scope: Rc::clone(&self.epoch), chain: self, products })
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
                if let Some(failure) = failure {
                    error.get_or_insert(failure);
                }
            }
        }
        // Keep every vacated slot until ordinary drain rotates the epoch.
        // Later readout/Z products append; no stale product can alias a reused
        // slot while the completed readout still carries this exact scope.
        error.map_or(Ok(()), Err)
    }
    pub(in super::super) fn track(&mut self, role: Role, buffer: DeviceBuffer<'ctx>, values: Box<[f32]>) -> Product {
        let slot = self.buffers.len();
        if self.verification_pool.is_some()
            && matches!(role, Role::Qk | Role::H | Role::Gate | Role::Beta | Role::Readout)
        {
            self.fixed_slots.push((slot, role));
        }
        self.buffers.push(Some(buffer));
        Product { slot, role, epoch: self.epoch.clone(), values }
    }
    pub(in super::super::super) fn upload(&mut self, role: Role, values: &[f32]) -> Result<Product> {
        self.check()?;
        if !matches!(role, Role::Input | Role::History | Role::Conv | Role::Dt | Role::A | Role::Gamma) {
            return Err(Error::IdentityMismatch);
        }
        self.upload_values(role, values)
    }
    // Only this importer can admit computed QKV: the real sealed producer
    // must pass all original branch/source/provider/one-use checks first.
    pub(in super::super::super) fn import_projected_qkv(
        &mut self,
        projection: &mut super::super::super::super::q6_attention_columns::ProjectionRow<'_, '_>,
        layer_input: GdnLayerInput<'_>,
        cache: &super::super::super::DenseWeightCache<'_>,
        txn: &super::super::super::QwenStepTxn<'_, '_>,
    ) -> Result<Product> {
        let GdnLayerInput { binding, layer, input } = layer_input;
        self.validate(txn.cuda_context()?, &binding.identity(), input.identity())?;
        let admission = super::super::super::super::q6_attention_columns::RowAdmission { binding, cache, txn };
        let key = super::super::super::super::q6_attention_columns::ColumnKey {
            layer,
            role: super::super::super::super::q6_attention_columns::Role::GdnQkv,
        };
        let values = projection.take(&admission, input, key)?;
        self.upload_values(Role::Qkv, &values)
    }
}
