//! The row types of the Q6 attention-column adapter: `ProjectionRow` (host row, taken once), `RetainedRow` and
//! `RetainedColumns` (device output shared by the rows of a batch). Each is checked against the binding, session
//! and input; a host row cannot be converted into a retained one or back.

use super::{
    ColumnKey, ColumnTarget, Context, DenseWeightCache, DeviceBuffer, Error, GrRole, LayerId, ModelBinding,
    ProjectionRow, Provider, QsaMatrixRole, QwenChunkTxn, Rc, ResidualReady, Result, RetainedColumns, RetainedRow,
    Role, RowAdmission, project_impl, validate_values,
};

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
        admission: &RowAdmission<'_, '_, '_, '_>,
        input: &ResidualReady,
        key: ColumnKey,
    ) -> Result<()> {
        self.check_identity(admission, input, key)?;
        self.check_provider(admission.binding, admission.cache, key.layer, key.role)?;
        self.check_row(key.role)
    }
    fn check_identity(
        &self,
        admission: &RowAdmission<'_, '_, '_, '_>,
        input: &ResidualReady,
        key: ColumnKey,
    ) -> Result<()> {
        let RowAdmission { binding, cache, txn } = *admission;
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        let context = txn.cuda_context()?;
        cache.retained_context(binding, context)?;
        if !self.same_row(binding, context, input, key) {
            return Err(Error::IdentityMismatch);
        }
        input.validate_origin(&binding.identity(), GrRole::Attention(key.layer.get()))?;
        Ok(())
    }
    fn same_row(&self, binding: &ModelBinding, context: &Context<'_>, input: &ResidualReady, key: ColumnKey) -> bool {
        self.binding.matches(&binding.identity())
            && std::ptr::eq(self.context, context)
            && self.layer == key.layer
            && self.role == key.role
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
        admission: &RowAdmission<'_, '_, '_, '_>,
        input: &ResidualReady,
        key: ColumnKey,
    ) -> Result<Box<[f32]>> {
        self.validate(admission, input, key)?;
        self.values.take().ok_or(Error::IdentityMismatch)
    }
    /// One-use device lend of a retained QKV row. A host row refuses here and a
    /// retained row refuses `take`; there is no conversion between the two.
    pub(in super::super) fn take_retained(
        &mut self,
        admission: &RowAdmission<'_, '_, '_, '_>,
        input: &ResidualReady,
        key: ColumnKey,
    ) -> Result<RetainedRow<'ctx>> {
        self.validate(admission, input, key)?;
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
    inputs: &[&'source ResidualReady],
    key: ColumnKey,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    project_impl(binding, cache, chunk, inputs, ColumnTarget { key, is_retained: false })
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
    let key = ColumnKey { layer, role: Role::GdnQkv };
    project_impl(binding, cache, chunk, inputs, ColumnTarget { key, is_retained: true })
}
