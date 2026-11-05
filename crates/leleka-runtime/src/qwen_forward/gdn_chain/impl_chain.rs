//! Moved out of the parent module by STRA-338: impl Chain.

#[allow(unused_imports)]
use super::*;

impl<'ctx> Chain<'ctx> {
    pub(in super::super) fn new(
        context: &'ctx Context<'ctx>,
        binding: BindingIdentity,
        identity: TokenLayer,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        if identity.layer().get() >= 48 || identity.layer().get() % 4 == 3 {
            return Err(Error::InvalidLayer);
        }
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(32)
            .map_err(|_| Error::InputAllocation)?;
        Ok(Self {
            context,
            binding,
            identity,
            epoch: Rc::new(()),
            failed,
            buffers,
            qk_workspace: None,
            qk_return: None,
            verification_pool: None,
            fixed_slots: Vec::new(),
        })
    }
    pub(in super::super) fn validate(
        &self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        identity: TokenLayer,
    ) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.context, context)
            || !self.binding.matches(binding)
            || self.identity != identity
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn set_verification_pool(&mut self, pool: super::super::verification::PoolRow<'ctx>) -> Result<()> {
        self.check()?;
        if !self.buffers.is_empty() || self.qk_workspace.is_some() || self.verification_pool.is_some() { return Err(Error::IdentityMismatch); }
        self.fixed_slots.try_reserve_exact(5).map_err(|_| Error::InputAllocation)?;
        self.verification_pool = Some(RefCell::new(pool));
        Ok(())
    }
    pub(super) fn return_fixed(&self, role: Role, buffer: DeviceBuffer<'ctx>) -> Option<Error> {
        let result = self.verification_pool.as_ref().ok_or(Error::IdentityMismatch).and_then(|pool| {
            pool.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.put(role, buffer)
        });
        if result.is_err() { self.failed.set(true); }
        result.err()
    }
    pub(in super::super) fn set_qk_workspace(&mut self, owner: Rc<QkScratch<'ctx>>) -> Result<()> {
        self.check()?;
        if self.qk_workspace.is_some() || !self.buffers.is_empty()
            || self.identity.layer().get() >= 48 || self.identity.layer().get() % 4 == 3
        { return Err(Error::IdentityMismatch); }
        owner.validate(self.context, &self.binding, &self.failed)?;
        self.qk_workspace = Some(owner);
        Ok(())
    }
    pub(in super::super) fn scope_key(&self) -> Rc<()> {
        self.epoch.clone()
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.failed.get() {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        }
    }
    pub(in super::super) fn buffer(&self, product: &Product, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        if product.role != role || !Rc::ptr_eq(&self.epoch, &product.epoch) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&product.values, role.count())?;
        if let Some(returning) = &self.qk_return
            && returning.slot == product.slot
        {
            if role != Role::Qk || returning.row != self.identity
                || !Rc::ptr_eq(&returning.epoch, &self.epoch)
            { return Err(Error::IdentityMismatch); }
            returning.owner.validate(self.context, &self.binding, &self.failed)?;
        }
        let buffer = self
            .buffers
            .get(product.slot)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if buffer.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    // Shared slot validation of pending operands and completed products.
    pub(super) fn device_slot(&self, slot: usize, product_role: Role, epoch: &Rc<()>, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        if product_role != role || !Rc::ptr_eq(&self.epoch, epoch) {
            return Err(Error::IdentityMismatch);
        }
        if let Some(returning) = &self.qk_return
            && returning.slot == slot
        {
            if role != Role::Qk || returning.row != self.identity
                || !Rc::ptr_eq(&returning.epoch, &self.epoch)
            { return Err(Error::IdentityMismatch); }
            returning.owner.validate(self.context, &self.binding, &self.failed)?;
        }
        let buffer = self
            .buffers
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if buffer.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    pub(in super::super) fn device_buffer(&self, product: &DeviceProduct, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.device_slot(product.slot, product.role, &product.epoch, role)
    }
    // Pending operands are admissible only as inputs/outputs of the queued prefix.
    pub(super) fn operand_buffer(&self, operand: &DeviceOperand, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.device_slot(operand.slot, operand.role, &operand.epoch, role)
    }
    // Mint the completed product from a pending operand. Callable only after a
    // clean complete drain that scanned that operand's buffer.
    pub(super) fn complete(&self, operand: DeviceOperand) -> DeviceProduct {
        DeviceProduct { slot: operand.slot, role: operand.role, epoch: operand.epoch }
    }
    pub(super) fn track_device(&mut self, role: Role, buffer: DeviceBuffer<'ctx>) -> DeviceOperand {
        let slot = self.buffers.len();
        self.buffers.push(Some(buffer));
        DeviceOperand { slot, role, epoch: self.epoch.clone() }
    }
    // Queued rows never use the fixed verification pool; those rows keep the
    // scalar path unchanged.
    pub(super) fn reserve_device(&mut self, role: Role) -> Result<DeviceOperand> {
        self.check()?;
        if self.verification_pool.is_some() { return Err(Error::IdentityMismatch); }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let buffer = allocate(self.context, role.count())?;
        Ok(self.track_device(role, buffer))
    }
    // The retained whole QK slot with its preset positive-zero tail; only the
    // original GdnQk kernel writes its first 4096 words. It returns to the
    // workspace through the same slot bookkeeping as `normalize_qk`.
    pub(super) fn reserve_qk_device(&mut self) -> Result<DeviceOperand> {
        self.check()?;
        let owner = self.qk_workspace.clone().ok_or(Error::IdentityMismatch)?;
        if self.qk_return.is_some() || self.verification_pool.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let buffer = owner.take(self.context, &self.binding, &self.failed)?;
        let product = self.track_device(Role::Qk, buffer);
        self.qk_return = Some(QkReturn {
            owner, slot: product.slot, row: self.identity, epoch: Rc::clone(&self.epoch),
        });
        Ok(product)
    }
    // Same projection call as `project`, but the output stays on device; its
    // finite scan is queued, never skipped. Only the three queue-scanned roles.
    pub(in super::super) fn project_device(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        source: &DeviceBuffer<'_>,
        role: Role,
    ) -> Result<DeviceOperand> {
        if !matches!(role, Role::Alpha | Role::BetaRaw | Role::Z) {
            return Err(Error::IdentityMismatch);
        }
        let product = self.reserve_device(role)?;
        let operation = {
            let output = self
                .buffers
                .get_mut(product.slot)
                .and_then(Option::as_mut)
                .ok_or(Error::IdentityMismatch)?;
            dispatch_projection(self.context, matrix, source, output, kind, 2560, role.count())
                .map_err(driver_error)
        };
        if let Err(primary) = operation {
            self.note(primary);
            return Err(primary);
        }
        Ok(product)
    }
    pub(in super::super) fn project_out_device(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        normalized: &DeviceProduct,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Out], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                chain.device_buffer(normalized, Role::Normalized)?,
                &mut out[0],
                kind,
                VALUES,
                2560,
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], 2560)?])
        })?;
        Ok(product)
    }
    // ONE drain for conv, QK, beta sigmoid, gates, recurrence, out-norm and a
    // full finite scan of every stage output. The scalar chain's twelve
    // intermediate host readbacks and its separate launch fences are gone; the
    // arithmetic assets, operand order and finite boundaries are the same, and
    // the earliest non-finite stage still refuses the row. Nothing is published
    // unless the complete drain was clean.
    pub(in super::super) fn run_row_queue(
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
    pub(in super::super) fn borrow_recurrence<'chain>(
        &'chain mut self,
        row: &super::super::super::session::chunk::GdnChunkRow,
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
    pub(in super::super) fn borrow_scalar_recurrence<'chain>(
        &'chain mut self,
        prior: &super::super::GdnPrior,
        txn: &super::super::QwenStepTxn<'_, '_>,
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
    pub(in super::super) fn release_chunk_sources(&mut self) -> Result<()> {
        self.release_in_scope(&[])
    }
    pub(super) fn release_in_scope(&mut self, retained: &[usize]) -> Result<()> {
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
    pub(super) fn track(&mut self, role: Role, buffer: DeviceBuffer<'ctx>, values: Box<[f32]>) -> Product {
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
    pub(in super::super) fn upload(&mut self, role: Role, values: &[f32]) -> Result<Product> {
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
    pub(in super::super) fn import_projected_qkv(
        &mut self,
        projection: &mut super::super::super::q6_attention_columns::ProjectionRow<'_, '_>,
        binding: &super::super::ModelBinding,
        cache: &super::super::DenseWeightCache<'_>,
        txn: &super::super::QwenStepTxn<'_, '_>,
        layer: super::super::LayerId,
        input: &super::super::ResidualReady,
    ) -> Result<Product> {
        self.validate(txn.cuda_context()?, &binding.identity(), input.identity())?;
        let values = projection.take(
            binding,
            cache,
            txn,
            layer,
            input,
            super::super::super::q6_attention_columns::Role::GdnQkv,
        )?;
        self.upload_values(Role::Qkv, &values)
    }
    pub(super) fn upload_values(&mut self, role: Role, values: &[f32]) -> Result<Product> {
        self.check()?;
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        validate_values(values, role.count())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len() * 4)
            .map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut host = Vec::new();
        host.try_reserve_exact(values.len())
            .map_err(|_| Error::InputAllocation)?;
        host.extend_from_slice(values);
        let mut buffer = allocate(self.context, role.count())?;
        if let Err(error) = buffer.copy_from(&bytes) {
            let primary = driver_error(error);
            self.note(primary);
            self.free(buffer);
            return Err(primary);
        }
        Ok(self.track(role, buffer, host.into_boxed_slice()))
    }
    pub(super) fn note(&self, error: Error) {
        if error == Error::CudaExecution {
            self.failed.set(true);
        }
    }
    pub(super) fn free(&self, buffer: DeviceBuffer<'ctx>) -> Option<Error> {
        match buffer.release() {
            Ok(()) => None,
            Err(error) => {
                self.failed.set(true);
                Some(driver_error(error))
            }
        }
    }
    // Producers perform the kernel and all mandatory finite D2H themselves.
    // Callers never provide a separately computed numeric proof for a buffer.
    pub(super) fn produce<const N: usize>(
        &mut self,
        roles: [Role; N],
        operation: impl FnOnce(&Self, &mut [DeviceBuffer<'ctx>]) -> Result<[Box<[f32]>; N]>,
    ) -> Result<[Product; N]> {
        self.check()?;
        self.buffers
            .try_reserve(N)
            .map_err(|_| Error::InputAllocation)?;
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(N)
            .map_err(|_| Error::InputAllocation)?;
        let mut products = Vec::new();
        products
            .try_reserve_exact(N)
            .map_err(|_| Error::InputAllocation)?;
        let result = (|| {
            for role in roles {
                let fixed = self.verification_pool.as_ref().map(|pool| {
                    pool.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take(role)
                }).transpose()?.flatten();
                buffers.push(match fixed { Some(buffer) => buffer, None => allocate(self.context, role.count())? });
            }
            operation(self, &mut buffers)
        })();
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                self.note(primary);
                for (buffer, role) in buffers.into_iter().zip(roles) {
                    if self.verification_pool.is_some() && matches!(role, Role::Qk | Role::H | Role::Gate | Role::Beta) {
                        self.return_fixed(role, buffer);
                    } else { self.free(buffer); }
                }
                return Err(primary);
            }
        };
        for ((buffer, values), role) in buffers.into_iter().zip(values).zip(roles) {
            products.push(self.track(role, buffer, values));
        }
        products.try_into().map_err(|_| Error::IdentityMismatch)
    }
    pub(in super::super) fn project(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        source: &DeviceBuffer<'_>,
        role: Role,
    ) -> Result<Product> {
        let columns = match role {
            Role::Qkv | Role::Alpha | Role::BetaRaw | Role::Z => 2560,
            _ => return Err(Error::IdentityMismatch),
        };
        let [product] = self.produce([role], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                source,
                &mut out[0],
                kind,
                columns,
                role.count(),
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], role.count())?])
        })?;
        Ok(product)
    }
    pub(in super::super) fn project_out(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        normalized: &Product,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Out], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                chain.buffer(normalized, Role::Normalized)?,
                &mut out[0],
                kind,
                VALUES,
                2560,
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], 2560)?])
        })?;
        Ok(product)
    }
    pub(in super::super) fn convolve(
        &mut self,
        history: &Product,
        qkv: &Product,
        weights: &DeviceBuffer<'_>,
    ) -> Result<(Product, Product)> {
        let [next, _raw, h] =
            self.produce([Role::NextHistory, Role::Raw, Role::H], |chain, out| {
                let (next, rest) = out.split_at_mut(1);
                let (raw, h) = rest.split_at_mut(1);
                chain
                    .context
                    .gdn_conv_silu_f32(
                        chain.buffer(history, Role::History)?,
                        chain.buffer(qkv, Role::Qkv)?,
                        weights,
                        &mut next[0],
                        &mut raw[0],
                        &mut h[0],
                    )
                    .map_err(driver_error)?;
                let raw_values = download(&raw[0], CHANNELS)?;
                let next_values = download(&next[0], HISTORY_ELEMENTS)?;
                let h_values = download(&h[0], CHANNELS)?;
                Ok([next_values, raw_values, h_values])
            })?;
        Ok((next, h))
    }
    pub(in super::super) fn normalize_qk(&mut self, h: &Product, epsilon: f32) -> Result<Product> {
        if let Some(owner) = self.qk_workspace.clone() {
            self.check()?;
            if self.qk_return.is_some() { return Err(Error::IdentityMismatch); }
            self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
            let mut buffer = owner.take(self.context, &self.binding, &self.failed)?;
            let operation = self.buffer(h, Role::H).and_then(|h| {
                normalize_retained_qk(self.context, h, &mut buffer, epsilon)
            });
            let values = match operation {
                Ok(values) => values,
                Err(primary) => {
                    self.note(primary);
                    let _ = owner.put(buffer);
                    return Err(primary);
                }
            };
            let product = self.track(Role::Qk, buffer, values);
            self.qk_return = Some(QkReturn {
                owner, slot: product.slot, row: self.identity, epoch: Rc::clone(&self.epoch),
            });
            return Ok(product);
        }
        let [product] = self.produce([Role::Qk], |chain, out| {
            // Fixed ABI writes only4096 words; preserve original initialized tail.
            out[0]
                .copy_from(&[0u8; CHANNELS * 4])
                .map_err(driver_error)?;
            chain
                .context
                .gdn_qk_l2_f32(chain.buffer(h, Role::H)?, &mut out[0], epsilon)
                .map_err(driver_error)?;
            Ok([download(&out[0], CHANNELS)?])
        })?;
        Ok(product)
    }
    pub(in super::super) fn gates(
        &mut self,
        alpha: &Product,
        beta: &Product,
        dt: &DeviceBuffer<'_>,
        a: &DeviceBuffer<'_>,
    ) -> Result<(Product, Product)> {
        let [sigmoid, gate] = self.produce([Role::Beta, Role::Gate], |chain, out| {
            chain
                .context
                .gdn_beta_sigmoid_f32(chain.buffer(beta, Role::BetaRaw)?, &mut out[0])
                .map_err(driver_error)?;
            // Read and validate sigmoid before invoking gate, matching legacy.
            let sigmoid = download(&out[0], 48)?;
            chain
                .context
                .gdn_gate_softplus_f32(chain.buffer(alpha, Role::Alpha)?, dt, a, &mut out[1])
                .map_err(driver_error)?;
            Ok([sigmoid, download(&out[1], 48)?])
        })?;
        Ok((gate, sigmoid))
    }
    pub(in super::super) fn import_readout(
        &mut self,
        readout: super::super::mirror::MirrorReadout<'ctx>,
        prior: &super::super::GdnPrior,
    ) -> Result<Product> {
        self.check()?;
        if !prior.mirror_admits(&self.binding, self.identity.layer().get()) {
            return Err(Error::IdentityMismatch);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        let (buffer, values) = readout.into_parts(
            self.context,
            &self.failed,
            prior,
            self.identity,
            &self.epoch,
        )?;
        Ok(self.track(Role::Readout, buffer, values))
    }
    pub(in super::super) fn import_chunk_readout(
        &mut self,
        readout: super::super::chunk_device::ChunkReadout<'ctx>,
        row: &super::super::super::session::chunk::GdnChunkRow,
    ) -> Result<Product> {
        self.check()?;
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        if row.identity() != self.identity {
            return Err(Error::IdentityMismatch);
        }
        let (buffer, values) = readout.into_parts(self.context, &self.failed, row, &self.epoch)?;
        Ok(self.track(Role::Readout, buffer, values))
    }
    pub(in super::super) fn out_norm(
        &mut self,
        readout: &Product,
        z: &Product,
        gamma: &DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Normalized], |chain, out| {
            chain
                .context
                .gdn_out_norm_f32(
                    chain.buffer(readout, Role::Readout)?,
                    chain.buffer(z, Role::Z)?,
                    gamma,
                    &mut out[0],
                    epsilon,
                )
                .map_err(driver_error)?;
            Ok([download(&out[0], VALUES)?])
        })?;
        Ok(product)
    }
    pub(in super::super) fn drain(&mut self) -> Result<()> {
        // Epoch change makes all old capabilities invalid even when slots are reused.
        self.epoch = Rc::new(());
        let mut error = None;
        while let Some(buffer) = self.buffers.pop() {
            let slot = self.buffers.len();
            if let Some(buffer) = buffer {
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
        error.map_or(Ok(()), Err)
    }
    pub(in super::super) fn finish(mut self) -> Result<()> {
        self.drain()
    }
}
