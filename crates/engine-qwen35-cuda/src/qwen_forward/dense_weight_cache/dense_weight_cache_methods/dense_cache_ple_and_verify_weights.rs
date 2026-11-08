//! Moved out of the parent module by STRA-338: impl DenseWeightCache (6).

#[allow(unused_imports)]
use super::*;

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
        if matrix.len() != 52_428_800 {
            return Err(Error::InvalidDimension);
        }
        Ok(matrix)
    }
    pub(in super::super::super) fn ple_value(&self, entry: &PleResident) -> Result<&DeviceBuffer<'ctx>> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        let matrix = self.buffer(entry.value)?;
        if matrix.len() != 13_107_200 {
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
        if first >= 2560 {
            return Err(Error::InvalidDimension);
        }
        Err(Error::Unsupported(super::super::super::contract::Stage::Input))
    }
    pub(in super::super::super) fn ple_aux(&self, entry: &PleResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok([
            self.buffer(entry.aux[0])?,
            self.buffer(entry.aux[1])?,
            self.buffer(entry.aux[2])?,
            self.buffer(entry.aux[3])?,
        ])
    }
    pub(in super::super::super) fn gdn_matrix(
        &self,
        entry: &GdnResident,
        role: GdnMatrixRole,
    ) -> Result<(&DeviceBuffer<'ctx>, GdnMatrixKind)> {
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
        let (index, kind) = entry.matrices[i];
        Ok((self.buffer(index)?, kind))
    }
    pub(in super::super::super) fn gdn_aux(&self, entry: &GdnResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok([
            self.buffer(entry.aux[0])?,
            self.buffer(entry.aux[1])?,
            self.buffer(entry.aux[2])?,
            self.buffer(entry.aux[3])?,
        ])
    }
    /// Ordered, retained operands for the native verifier's thirty-six GDN
    /// layers.  These are the cache's actual allocations: no host-side weight
    /// conversion or subrange projection is permitted at this boundary.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn original_verify_gdn_weights<'a>(
        &'a self,
        binding: &ModelBinding,
    ) -> Result<[OriginalVerifyGdnWeights<'a, 'ctx>; 36]> {
        self.check(binding)?;
        let mut retained = Vec::new();
        retained.try_reserve_exact(36).map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Gdn {
                continue;
            }
            retained.push(self.original_verify_gdn_layer(binding, layer.index())?);
        }
        retained.try_into().map_err(|_| Error::InvalidDimension)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn original_verify_gdn_layer<'a>(
        &'a self,
        binding: &ModelBinding,
        index: u32,
    ) -> Result<OriginalVerifyGdnWeights<'a, 'ctx>> {
        let resident = self.gdn(binding, index)?;
        let (alpha, alpha_kind) = self.gdn_matrix(resident, GdnMatrixRole::Alpha)?;
        let (beta, beta_kind) = self.gdn_matrix(resident, GdnMatrixRole::Beta)?;
        if alpha_kind != GdnMatrixKind::Bf16 || beta_kind != GdnMatrixKind::Bf16 {
            return Err(Error::Unsupported(super::super::super::contract::Stage::Gdn));
        }
        let aux = self.gdn_aux(resident)?;
        Ok(OriginalVerifyGdnWeights { conv: aux[0], alpha, beta, dt: aux[1], a: aux[2], norm: aux[3] })
    }
    /// The twelve QSA layers' indexer K norm gamma (128 F32 each), in layer order: the verifier's
    /// indexer append re-normalizes each raw index key with exactly these cache allocations.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn original_verify_qsa_gamma<'a>(
        &'a self,
        binding: &ModelBinding,
    ) -> Result<[&'a DeviceBuffer<'ctx>; 12]> {
        self.check(binding)?;
        let mut gamma = Vec::new();
        gamma.try_reserve_exact(12).map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Qsa {
                continue;
            }
            let resident = self.qsa(binding, layer.index())?;
            // norms: [q, k, index q, index k]
            gamma.push(self.qsa_norms(resident)?[3]);
        }
        gamma.try_into().map_err(|_| Error::InvalidDimension)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn verify_gdn_projections<'a>(
        &'a self,
        binding: &ModelBinding,
        layer: u32,
    ) -> Result<OriginalVerifyGdnProjections<'a, 'ctx>> {
        let resident = self.gdn(binding, layer)?;
        let matrix = |role| -> Result<OriginalVerifyNativeMatrix<'a, 'ctx>> {
            let (buffer, kind) = self.gdn_matrix(resident, role)?;
            Ok(OriginalVerifyNativeMatrix { kind: gdn_native_type(kind)?, buffer })
        };
        Ok(OriginalVerifyGdnProjections {
            qkv: matrix(GdnMatrixRole::Qkv)?,
            gate: matrix(GdnMatrixRole::Z)?,
            out: matrix(GdnMatrixRole::Out)?,
        })
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn verify_qsa_projections<'a>(
        &'a self,
        binding: &ModelBinding,
        layer: u32,
    ) -> Result<OriginalVerifyQsaProjections<'a, 'ctx>> {
        let resident = self.qsa(binding, layer)?;
        let matrix = |role| -> Result<OriginalVerifyNativeMatrix<'a, 'ctx>> {
            let (buffer, kind) = self.qsa_matrix(resident, role)?;
            Ok(OriginalVerifyNativeMatrix { kind: qsa_native_type(kind)?, buffer })
        };
        Ok(OriginalVerifyQsaProjections {
            k: matrix(QsaMatrixRole::K)?,
            v: matrix(QsaMatrixRole::V)?,
            q: matrix(QsaMatrixRole::Q)?,
            out: matrix(QsaMatrixRole::Out)?,
        })
    }
    /// The native-format (GGUF block) MMVQ projection matrices of the 36 GDN and 12 QSA
    /// layers for the literal Verifier window: the cache's own allocations, borrowed.
    /// A matrix the cache holds as BF16 has no native MMVQ owner and is refused.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn original_verify_projections<'a>(
        &'a self,
        binding: &ModelBinding,
        geometry: &OriginalVerifyGeometry,
    ) -> Result<OriginalVerifyProjBinding<'a, 'ctx>> {
        self.check(binding)?;
        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        gdn.try_reserve_exact(36).map_err(|_| Error::InputAllocation)?;
        qsa.try_reserve_exact(12).map_err(|_| Error::InputAllocation)?;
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
        let (index, kind) = entry.matrices[i];
        Ok((self.buffer(index)?, kind))
    }
    pub(in super::super::super) fn qsa_norms(&self, entry: &QsaResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok([
            self.buffer(entry.norms[0])?,
            self.buffer(entry.norms[1])?,
            self.buffer(entry.norms[2])?,
            self.buffer(entry.norms[3])?,
        ])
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
fn qsa_native_type(kind: QsaMatrixKind) -> Result<u32> {
    match kind {
        QsaMatrixKind::Q4K => Ok(12),
        QsaMatrixKind::Q5K => Ok(13),
        QsaMatrixKind::Q6K => Ok(14),
        QsaMatrixKind::Iq4Xs => Ok(23),
        QsaMatrixKind::Bf16 => Err(Error::Unsupported(super::super::super::contract::Stage::QsaAttention)),
    }
}
