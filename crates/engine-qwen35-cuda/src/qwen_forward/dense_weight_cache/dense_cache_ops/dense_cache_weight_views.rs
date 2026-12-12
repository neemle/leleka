//! Read-only views of the loaded dense weights: PLE key, value and norm slots, GDN and QSA matrix and norm slots, and
//! the ordered operands of the Original verifier window (GDN weights, QSA gammas, native MMVQ projections). They are
//! the cache's own allocations, so no host conversion happens at this boundary.

use super::{
    BoundLayerKind, Context, DenseWeightCache, DeviceBuffer, DeviceRef, Error, GdnMatrixKind, GdnMatrixRole,
    GdnResident, ModelBinding, OriginalVerifyGdnProjections, OriginalVerifyGdnWeights, OriginalVerifyGeometry,
    OriginalVerifyNativeMatrix, OriginalVerifyProjBinding, OriginalVerifyQsaProjections, PleResident, QsaMatrixKind,
    QsaMatrixRole, QsaResident, Rc, Result, binding_error, driver_error,
};

impl<'ctx> DenseWeightCache<'ctx> {
    pub(in super::super::super) fn ple(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<&PleResident> {
        self.check(binding)?;
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        binding.validate_ple_sources().map_err(binding_error)?;
        let entry = self.ple.as_ref().ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.owner, &entry.owner) || !entry.weights.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        self.hit()?;
        Ok(entry)
    }
    pub(in super::super::super) fn ple_key(&self, entry: &PleResident) -> Result<&DeviceBuffer<'ctx>> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        let matrix = self.buffer(entry.key)?;
        let dims = self.context.dims();
        if matrix.len() != dims.n * dims.hc_width() * 2 {
            return Err(Error::InvalidDimension);
        }
        Ok(matrix)
    }
    pub(in super::super::super) fn ple_value(&self, entry: &PleResident) -> Result<&DeviceBuffer<'ctx>> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        let matrix = self.buffer(entry.value)?;
        let dims = self.context.dims();
        if matrix.len() != dims.n * dims.n * 2 {
            return Err(Error::InvalidDimension);
        }
        Ok(matrix)
    }
    // The genuine legacy diagnostic helper cannot borrow a subrange from the
    // complete resident matrix. Refuse rather than manufacture a buffer view.
    pub(in super::super::super) fn ple_value_tile(
        &self,
        entry: &PleResident,
        first: usize,
    ) -> Result<&DeviceBuffer<'ctx>> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) || !first.is_multiple_of(64) {
            return Err(Error::IdentityMismatch);
        }
        if first >= self.context.dims().n {
            return Err(Error::InvalidDimension);
        }
        Err(Error::Unsupported(super::super::super::contract::Stage::Input))
    }
    pub(in super::super::super) fn ple_aux(&self, entry: &PleResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
        let slots = self.ple_aux_slots(entry)?;
        Ok([self.buffer(slots[0])?, self.buffer(slots[1])?, self.buffer(slots[2])?, self.buffer(slots[3])?])
    }
    /// The cache slots of the PLE norms and the causal convolution (`ple_aux` order).
    pub(in super::super::super) fn ple_aux_slots(&self, entry: &PleResident) -> Result<[usize; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok(entry.aux)
    }
    pub(in super::super::super) fn gdn_matrix(
        &self,
        entry: &GdnResident,
        role: GdnMatrixRole,
    ) -> Result<(&DeviceBuffer<'ctx>, GdnMatrixKind)> {
        let (index, kind) = self.gdn_matrix_slot(entry, role)?;
        Ok((self.buffer(index)?, kind))
    }
    /// The cache slot and storage kind of one GDN matrix.
    pub(in super::super::super) fn gdn_matrix_slot(
        &self,
        entry: &GdnResident,
        role: GdnMatrixRole,
    ) -> Result<(usize, GdnMatrixKind)> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        let i = match role {
            GdnMatrixRole::Qkv => 0,
            GdnMatrixRole::Z => 1,
            GdnMatrixRole::Alpha => 2,
            GdnMatrixRole::Beta => 3,
            GdnMatrixRole::Out => 4,
        };
        Ok(entry.matrices[i])
    }
    pub(in super::super::super) fn gdn_aux(&self, entry: &GdnResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
        let slots = self.gdn_aux_slots(entry)?;
        Ok([self.buffer(slots[0])?, self.buffer(slots[1])?, self.buffer(slots[2])?, self.buffer(slots[3])?])
    }
    /// The cache slots of a GDN layer's conv, dt, a and norm tensors (`gdn_aux` order).
    pub(in super::super::super) fn gdn_aux_slots(&self, entry: &GdnResident) -> Result<[usize; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok(entry.aux)
    }
    /// Ordered, retained operands for the native verifier's thirty-six GDN
    /// layers.  These are the cache's actual allocations: no host-side weight
    /// conversion or subrange projection is permitted at this boundary.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn original_verify_gdn_weights(
        &self,
        binding: &ModelBinding,
    ) -> Result<Vec<OriginalVerifyGdnWeights<'ctx>>> {
        self.check(binding)?;
        let mut retained = Vec::new();
        retained.try_reserve_exact(binding.layer_count() as usize).map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Gdn {
                continue;
            }
            retained.push(self.original_verify_gdn_layer(binding, layer.index())?);
        }
        Ok(retained)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn original_verify_gdn_layer(&self, binding: &ModelBinding, index: u32) -> Result<OriginalVerifyGdnWeights<'ctx>> {
        let resident = self.gdn(binding, index)?;
        let (alpha, alpha_kind) = self.gdn_matrix_slot(resident, GdnMatrixRole::Alpha)?;
        let (beta, beta_kind) = self.gdn_matrix_slot(resident, GdnMatrixRole::Beta)?;
        if alpha_kind != GdnMatrixKind::Bf16 || beta_kind != GdnMatrixKind::Bf16 {
            return Err(Error::Unsupported(super::super::super::contract::Stage::Gdn));
        }
        let [conv, dt, a, norm] = self.handles(self.gdn_aux_slots(resident)?)?;
        Ok(OriginalVerifyGdnWeights { conv, alpha: self.handle(alpha)?, beta: self.handle(beta)?, dt, a, norm })
    }
    /// The QSA layers' indexer K norm gamma (128 F32 each), in layer order: the verifier's
    /// indexer append re-normalizes each raw index key with exactly these cache allocations.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn original_verify_qsa_gamma(
        &self,
        binding: &ModelBinding,
    ) -> Result<Vec<DeviceRef<'ctx>>> {
        self.check(binding)?;
        let mut gamma = Vec::new();
        gamma.try_reserve_exact(binding.dims().qsa_layers()).map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Qsa {
                continue;
            }
            let resident = self.qsa(binding, layer.index())?;
            // norms: [q, k, index q, index k]
            gamma.push(self.handle(self.qsa_norm_slots(resident)?[3])?);
        }
        if gamma.len() != binding.dims().qsa_layers() {
            return Err(Error::InvalidDimension);
        }
        Ok(gamma)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn verify_gdn_projections(&self, binding: &ModelBinding, layer: u32) -> Result<OriginalVerifyGdnProjections<'ctx>> {
        let resident = self.gdn(binding, layer)?;
        let matrix = |role| -> Result<OriginalVerifyNativeMatrix<'ctx>> {
            let (slot, kind) = self.gdn_matrix_slot(resident, role)?;
            Ok(OriginalVerifyNativeMatrix { kind: gdn_native_type(kind)?, buffer: self.handle(slot)? })
        };
        Ok(OriginalVerifyGdnProjections {
            qkv: matrix(GdnMatrixRole::Qkv)?,
            gate: matrix(GdnMatrixRole::Z)?,
            out: matrix(GdnMatrixRole::Out)?,
        })
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn verify_qsa_projections(&self, binding: &ModelBinding, layer: u32) -> Result<OriginalVerifyQsaProjections<'ctx>> {
        let resident = self.qsa(binding, layer)?;
        let matrix = |role| -> Result<OriginalVerifyNativeMatrix<'ctx>> {
            let (slot, kind) = self.qsa_matrix_slot(resident, role)?;
            Ok(OriginalVerifyNativeMatrix { kind: qsa_native_type(kind, role)?, buffer: self.handle(slot)? })
        };
        Ok(OriginalVerifyQsaProjections {
            k: matrix(QsaMatrixRole::K)?,
            v: matrix(QsaMatrixRole::V)?,
            q: matrix(QsaMatrixRole::Q)?,
            out: matrix(QsaMatrixRole::Out)?,
        })
    }
    /// The native-format (GGUF block) MMVQ projection matrices of the GDN and QSA
    /// layers for the literal Verifier window: shared handles to the cache's own allocations.
    /// A matrix the cache holds as BF16 has no native MMVQ owner and is refused.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn original_verify_projections(
        &self,
        binding: &ModelBinding,
        geometry: &OriginalVerifyGeometry,
    ) -> Result<OriginalVerifyProjBinding<'ctx>> {
        self.check(binding)?;
        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        gdn.try_reserve_exact(binding.dims().gdn_layers()).map_err(|_| Error::InputAllocation)?;
        qsa.try_reserve_exact(binding.dims().qsa_layers()).map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            match layer.kind() {
                BoundLayerKind::Gdn => gdn.push(self.verify_gdn_projections(binding, layer.index())?),
                BoundLayerKind::Qsa => qsa.push(self.verify_qsa_projections(binding, layer.index())?),
            }
        }
        OriginalVerifyProjBinding::new(self.context, geometry, gdn, qsa).map_err(driver_error)
    }
    pub(in super::super::super) fn qsa_matrix(
        &self,
        entry: &QsaResident,
        role: QsaMatrixRole,
    ) -> Result<(&DeviceBuffer<'ctx>, QsaMatrixKind)> {
        let (index, kind) = self.qsa_matrix_slot(entry, role)?;
        Ok((self.buffer(index)?, kind))
    }
    /// The cache slot and storage kind of one QSA matrix.
    pub(in super::super::super) fn qsa_matrix_slot(
        &self,
        entry: &QsaResident,
        role: QsaMatrixRole,
    ) -> Result<(usize, QsaMatrixKind)> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        let i = match role {
            QsaMatrixRole::Q => 0,
            QsaMatrixRole::K => 1,
            QsaMatrixRole::V => 2,
            QsaMatrixRole::IndexQ => 3,
            QsaMatrixRole::IndexK => 4,
            QsaMatrixRole::Out => 5,
        };
        Ok(entry.matrices[i])
    }
    pub(in super::super::super) fn qsa_norms(&self, entry: &QsaResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
        let slots = self.qsa_norm_slots(entry)?;
        Ok([self.buffer(slots[0])?, self.buffer(slots[1])?, self.buffer(slots[2])?, self.buffer(slots[3])?])
    }
    /// The cache slots of a QSA layer's q, k, indexer-q and indexer-k norms (`qsa_norms` order).
    pub(in super::super::super) fn qsa_norm_slots(&self, entry: &QsaResident) -> Result<[usize; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok(entry.norms)
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn gdn_native_type(kind: GdnMatrixKind) -> Result<u32> {
    match kind {
        GdnMatrixKind::Q8_0 => Ok(8),
        GdnMatrixKind::Q4K => Ok(12),
        GdnMatrixKind::Q5K => Ok(13),
        GdnMatrixKind::Q6K => Ok(14),
        GdnMatrixKind::Iq4Nl => Ok(20),
        GdnMatrixKind::Iq4Xs => Ok(23),
        GdnMatrixKind::Bf16 => Err(Error::Unsupported(super::super::super::contract::Stage::Gdn)),
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn qsa_native_type(kind: QsaMatrixKind, role: QsaMatrixRole) -> Result<u32> {
    // the window reads a BF16 K or V matrix with the BF16 GEMV; no other BF16 projection has an owner
    if kind == QsaMatrixKind::Bf16 && matches!(role, QsaMatrixRole::K | QsaMatrixRole::V) {
        return Ok(30);
    }
    match kind {
        QsaMatrixKind::Q8_0 => Ok(8),
        QsaMatrixKind::Q4K => Ok(12),
        QsaMatrixKind::Q5K => Ok(13),
        QsaMatrixKind::Q6K => Ok(14),
        QsaMatrixKind::Iq4Xs => Ok(23),
        QsaMatrixKind::Bf16 => Err(Error::Unsupported(super::super::super::contract::Stage::QsaAttention)),
    }
}
