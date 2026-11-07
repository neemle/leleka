//! Moved out of the parent module by STRA-338: impl Role, impl RetainedColumns, impl Drop_for_RetainedColumns, impl
//! RetainedRow, impl ProjectionRow, fn project ....

#[allow(unused_imports)]
use super::*;

impl Role {
    pub(super) fn rows(self) -> usize {
        match self {
            Self::GdnQkv => 10240,
            Self::QsaQ => 12288,
            Self::QsaK | Self::QsaV => 512,
        }
    }
    pub(super) fn qsa(self) -> Option<QsaMatrixRole> {
        match self {
            Self::GdnQkv => None,
            Self::QsaQ => Some(QsaMatrixRole::Q),
            Self::QsaK => Some(QsaMatrixRole::K),
            Self::QsaV => Some(QsaMatrixRole::V),
        }
    }
}
impl<'ctx> RetainedColumns<'ctx> {
    pub(super) fn buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let buffer = self.buffer.as_ref().ok_or(Error::IdentityMismatch)?;
        if buffer.len() != self.tokens * Role::GdnQkv.rows() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
}
impl Drop for RetainedColumns<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take()
            && buffer.release().is_err()
        {
            self.failed.set(true);
        }
    }
}
impl<'ctx> RetainedRow<'ctx> {
    pub(in super::super) fn parts(&self) -> Result<(&DeviceBuffer<'ctx>, usize)> {
        if self.row >= self.columns.tokens {
            return Err(Error::IdentityMismatch);
        }
        Ok((self.columns.buffer()?, self.row))
    }
}
impl<'ctx> ProjectionRow<'_, 'ctx> {
    pub(in super::super) fn role(&self) -> Role {
        self.role
    }
    pub(in super::super) fn is_retained(&self) -> bool {
        self.retained.is_some()
    }
    pub(in super::super) fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        role: Role,
    ) -> Result<()> {
        self.check_identity(binding, cache, txn, input, (layer, role))?;
        self.check_provider(binding, cache, layer, role)?;
        self.check_row(role)
    }
    fn check_identity(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        input: &ResidualReady,
        key: (LayerId, Role),
    ) -> Result<()> {
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        let context = txn.cuda_context()?;
        cache.retained_context(binding, context)?;
        if !self.same_row(binding, context, input, key) {
            return Err(Error::IdentityMismatch);
        }
        input.validate_origin(&binding.identity(), GrRole::Attention(key.0.get()))?;
        Ok(())
    }
    fn same_row(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        input: &ResidualReady,
        (layer, role): (LayerId, Role),
    ) -> bool {
        self.binding.matches(&binding.identity())
            && std::ptr::eq(self.context, context)
            && self.layer == layer
            && self.role == role
            && std::ptr::eq(self.source, input)
            && self.source.identity() == input.identity()
    }
    fn check_provider(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        layer: LayerId,
        role: Role,
    ) -> Result<()> {
        match &self.provider {
            Provider::Gdn(weights) => {
                let entry = cache.gdn(binding, layer.get())?;
                if !Rc::ptr_eq(weights, &entry.weights) || role != Role::GdnQkv {
                    return Err(Error::IdentityMismatch);
                }
            }
            Provider::Qsa(weights) => {
                let entry = cache.qsa(binding, layer.get())?;
                if !Rc::ptr_eq(weights, &entry.weights) || role.qsa().is_none() {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        Ok(())
    }
    fn check_row(&self, role: Role) -> Result<()> {
        match (&self.values, &self.retained) {
            (Some(values), None) => validate_values(values, role.rows())?,
            (None, Some((columns, row))) => {
                // The retained row's finiteness is proven on device by the GDN
                // row queue's first scan; only its identity is checked here.
                if role != Role::GdnQkv || *row >= columns.tokens {
                    return Err(Error::IdentityMismatch);
                }
                columns.buffer()?;
            }
            _ => return Err(Error::IdentityMismatch),
        }
        Ok(())
    }
    pub(in super::super) fn take(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        role: Role,
    ) -> Result<Box<[f32]>> {
        self.validate(binding, cache, txn, layer, input, role)?;
        self.values.take().ok_or(Error::IdentityMismatch)
    }
    /// One-use device lend of a retained QKV row. A host row refuses here and a
    /// retained row refuses `take`; there is no conversion between the two.
    pub(in super::super) fn take_retained(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        role: Role,
    ) -> Result<RetainedRow<'ctx>> {
        self.validate(binding, cache, txn, layer, input, role)?;
        let (columns, row) = self.retained.take().ok_or(Error::IdentityMismatch)?;
        Ok(RetainedRow { columns, row })
    }
}

/// A constructor cannot accept arbitrary host/device proof pairs or detached
/// activation data. Every row borrows its immutable actual ResidualReady.
/// GPU temporary allocations are all closed before publishing host rows.
pub(in super::super) fn project<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&'source ResidualReady],
    role: Role,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    project_impl(binding, cache, chunk, layer, inputs, role, false)
}
/// Same batched Q6 projection, same admissions and same arithmetic, but the
/// completed device output is RETAINED instead of downloaded: GDN QKV only.
/// Rows can only be consumed by the opt-in queued GDN row (`take_retained`).
pub(in super::super) fn project_retained<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&'source ResidualReady],
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    project_impl(binding, cache, chunk, layer, inputs, Role::GdnQkv, true)
}
