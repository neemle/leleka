//! Actor-owned immutable selected-model weights. Numeric session state is separate.
use super::contract::{Error, Result};
use super::gdn::{ALL_MIRROR_BYTES, GdnStateMirror};
use super::gdn::{GdnInputLease, GdnInputScratch};
use super::gr::GrScratch;
use super::qsa_index::{QsaInputLease, QsaInputScratch};
use super::qsa_index::{binding_error, driver_error};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, BoundLayerKind, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole, GrWeights,
    ModelBinding, PleMatrixRole, PleWeights, QsaMatrixKind, QsaMatrixRole, QsaWeights,
};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{
    cell::{Cell, RefCell, RefMut},
    rc::Rc,
};
const RESERVE: usize = 128 * 1024 * 1024;
#[derive(Clone, Copy, Default)]
pub(crate) struct DenseCacheCounters {
    pub hits: u64,
    pub matrices: u64,
    pub read_bytes: u64,
    pub upload_bytes: u64,
}
pub(super) struct GdnResident {
    owner: Rc<()>,
    pub weights: Rc<GdnWeights>,
    matrices: [(usize, GdnMatrixKind); 5],
    aux: [usize; 4],
}
pub(super) struct QsaResident {
    owner: Rc<()>,
    pub weights: Rc<QsaWeights>,
    matrices: [(usize, QsaMatrixKind); 6],
    norms: [usize; 4],
}
pub(super) struct GrResident {
    owner: Rc<()>,
    pub weights: Rc<GrWeights>,
    buffers: [Option<usize>; 4],
}
pub(super) struct PleResident {
    owner: Rc<()>,
    pub weights: Rc<PleWeights>,
    key: usize,
    value: usize,
    aux: [usize; 4],
}
pub(crate) struct DenseWeightCache<'ctx> {
    binding: BindingIdentity,
    owner: Rc<()>,
    context: &'ctx Context<'ctx>,
    buffers: Vec<DeviceBuffer<'ctx>>,
    gdn: Vec<Option<GdnResident>>,
    gdn_mirrors: Vec<Option<RefCell<GdnStateMirror<'ctx>>>>,
    mirror_failed: Rc<Cell<bool>>,
    gdn_input: Option<RefCell<GdnInputScratch<'ctx>>>,
    gr_scratch: Option<RefCell<GrScratch<'ctx>>>,
    qsa_input: Option<RefCell<QsaInputScratch<'ctx>>>,
    qsa: Vec<Option<QsaResident>>,
    gr: Vec<GrResident>,
    router: Vec<usize>,
    ple: Option<PleResident>,
    counters: Cell<DenseCacheCounters>,
}
impl<'ctx> DenseWeightCache<'ctx> {
    pub(crate) fn new(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        let n = usize::try_from(binding.layer_count()).map_err(|_| Error::Overflow)?;
        if n != 48 {
            return Err(Error::InvalidDimension);
        }
        let mut result = Self {
            binding: binding.identity(),
            owner: Rc::new(()),
            context,
            buffers: Vec::new(),
            gdn: Vec::new(),
            gdn_mirrors: Vec::new(),
            mirror_failed: Rc::new(Cell::new(false)),
            gdn_input: None,
            gr_scratch: None,
            qsa_input: None,
            qsa: Vec::new(),
            gr: Vec::new(),
            router: Vec::new(),
            ple: None,
            counters: Cell::new(DenseCacheCounters::default()),
        };
        let loaded = (|| -> Result<()> {
            result.qsa_input = Some(RefCell::new(QsaInputScratch::new(
                result.binding.clone(),
                context,
                result.mirror_failed.clone(),
            )?));
            // Fixed activation scratch is charged before any lazy MoE growth.
            result.gdn_input = Some(RefCell::new(GdnInputScratch::new(
                result.binding.clone(),
                context,
                result.mirror_failed.clone(),
            )?));
            result.gr_scratch = Some(RefCell::new(GrScratch::new(
                binding,
                context,
                result.mirror_failed.clone(),
            )?));
            result
                .gdn
                .try_reserve_exact(n)
                .map_err(|_| Error::InputAllocation)?;
            result
                .gdn_mirrors
                .try_reserve_exact(n)
                .map_err(|_| Error::InputAllocation)?;
            result
                .qsa
                .try_reserve_exact(n)
                .map_err(|_| Error::InputAllocation)?;
            result
                .gr
                .try_reserve_exact(n * 2 + 1)
                .map_err(|_| Error::InputAllocation)?;
            result
                .router
                .try_reserve_exact(n)
                .map_err(|_| Error::InputAllocation)?;
            for layer in binding.ordered_layers() {
                let id = layer.index();
                let gdn = if layer.kind() == BoundLayerKind::Gdn {
                    let weights = Rc::new(binding.gdn_weights(id).map_err(binding_error)?);
                    let mut matrices = [(0, GdnMatrixKind::Bf16); 5];
                    for (i, role) in [
                        GdnMatrixRole::Qkv,
                        GdnMatrixRole::Z,
                        GdnMatrixRole::Alpha,
                        GdnMatrixRole::Beta,
                        GdnMatrixRole::Out,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let block = binding
                            .gdn_matrix_block(&weights, role, 0, weights.shape(role).1)
                            .map_err(binding_error)?;
                        matrices[i] = (
                            result.add(
                                block.bytes(),
                                weights.source_bytes(role).map_err(binding_error)?,
                            )?,
                            block.kind(),
                        );
                    }
                    let aux = [
                        result.add_f32(weights.conv())?,
                        result.add_f32(weights.dt())?,
                        result.add_f32(weights.a())?,
                        result.add_f32(weights.norm())?,
                    ];
                    Some(GdnResident {
                        owner: result.owner.clone(),
                        weights,
                        matrices,
                        aux,
                    })
                } else {
                    None
                };
                let qsa = if layer.kind() == BoundLayerKind::Qsa {
                    let weights = Rc::new(binding.qsa_weights(id).map_err(binding_error)?);
                    let mut matrices = [(0, QsaMatrixKind::Bf16); 6];
                    for (i, role) in [
                        QsaMatrixRole::Q,
                        QsaMatrixRole::K,
                        QsaMatrixRole::V,
                        QsaMatrixRole::IndexQ,
                        QsaMatrixRole::IndexK,
                        QsaMatrixRole::Out,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let block = binding
                            .qsa_matrix_block(&weights, role, 0, weights.shape(role).1)
                            .map_err(binding_error)?;
                        matrices[i] = (
                            result.add(
                                block.bytes(),
                                weights.source_bytes(role).map_err(binding_error)?,
                            )?,
                            block.kind(),
                        );
                    }
                    let norms = [
                        result.add_f32(weights.q_norm())?,
                        result.add_f32(weights.k_norm())?,
                        result.add_f32(weights.index_q_norm())?,
                        result.add_f32(weights.index_k_norm())?,
                    ];
                    Some(QsaResident {
                        owner: result.owner.clone(),
                        weights,
                        matrices,
                        norms,
                    })
                } else {
                    None
                };
                let mirror = gdn
                    .as_ref()
                    .map(|_| {
                        GdnStateMirror::new(
                            result.binding.clone(),
                            id,
                            context,
                            result.mirror_failed.clone(),
                        )
                    })
                    .transpose()?
                    .map(RefCell::new);
                result.gdn.push(gdn);
                result.gdn_mirrors.push(mirror);
                result.qsa.push(qsa);
                for role in [GrRole::Attention(id), GrRole::Ffn(id)] {
                    result.add_gr(binding, role)?;
                }
                let weights = binding.moe_route_weights(id).map_err(binding_error)?;
                let block = binding
                    .moe_route_matrix_block(&weights, 0, 512)
                    .map_err(binding_error)?;
                let index = result.add(block.bytes(), block.bytes().len())?;
                result.router.push(index);
            }
            result.add_gr(binding, GrRole::Final)?;
            result.add_ple(binding)?;
            let mirror_count = result
                .gdn_mirrors
                .iter()
                .filter(|entry| entry.is_some())
                .count();
            if mirror_count.checked_mul(786432 * 4) != Some(ALL_MIRROR_BYTES) {
                return Err(Error::InvalidDimension);
            }
            result.validate(binding)?;
            Ok(())
        })();
        match loaded {
            Ok(()) => Ok(result),
            Err(primary) => {
                // A failed eager load publishes no cache. Explicitly attempt
                // every owned release, preserving the original load refusal.
                let _ = result.close();
                Err(primary)
            }
        }
    }
    fn add(&mut self, bytes: &[u8], source_bytes: usize) -> Result<usize> {
        if self
            .context
            .allocated_bytes()
            .checked_add(bytes.len())
            .and_then(|n| n.checked_add(RESERVE))
            .is_none_or(|n| n > self.context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        let mut b = self.context.allocate(bytes.len()).map_err(driver_error)?;
        if let Err(error) = b.copy_from(bytes) {
            let primary = driver_error(error);
            let _ = b.release();
            return Err(primary);
        }
        let index = self.buffers.len();
        self.buffers.push(b);
        let mut c = self.counters.get();
        c.matrices = c.matrices.checked_add(1).ok_or(Error::Overflow)?;
        c.read_bytes = c
            .read_bytes
            .checked_add(source_bytes as u64)
            .ok_or(Error::Overflow)?;
        c.upload_bytes = c
            .upload_bytes
            .checked_add(bytes.len() as u64)
            .ok_or(Error::Overflow)?;
        self.counters.set(c);
        Ok(index)
    }
    fn add_f32(&mut self, values: &[f32]) -> Result<usize> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for v in values {
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add(&bytes, bytes.len())
    }
    fn add_bf16(&mut self, values: &[u16], source_bytes: usize) -> Result<usize> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(2).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for v in values {
            if !f32::from_bits(u32::from(*v) << 16).is_finite() {
                return Err(Error::NonFinite);
            }
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add(&bytes, source_bytes)
    }
    fn add_gr(&mut self, binding: &ModelBinding, role: GrRole) -> Result<()> {
        let weights = Rc::new(binding.gr_weights(role).map_err(binding_error)?);
        let source_bytes = binding.gr_source_bytes(role).map_err(binding_error)?;
        let buffers = [
            Some(self.add_f32(weights.norm())?),
            Some(self.add_bf16(weights.down(), source_bytes[1])?),
            Some(self.add_bf16(weights.up(), source_bytes[2])?),
            weights
                .inject()
                .map(|v| self.add_bf16(v, source_bytes[3]))
                .transpose()?,
        ];
        self.gr.push(GrResident {
            owner: self.owner.clone(),
            weights,
            buffers,
        });
        Ok(())
    }
    fn add_ple(&mut self, binding: &ModelBinding) -> Result<()> {
        let weights = Rc::new(binding.ple_weights().map_err(binding_error)?);
        // Key retains one complete immutable matrix with the same total byte
        // charge as its former 160 tiles; per-row projection math is unchanged.
        let key_matrix = binding
            .ple_matrix_full(&weights, PleMatrixRole::Key)
            .map_err(binding_error)?;
        if key_matrix.rows() != 10240 || key_matrix.bytes().len() != 52_428_800 {
            return Err(Error::InvalidDimension);
        }
        let key = self.add(key_matrix.bytes(), key_matrix.bytes().len())?;
        drop(key_matrix);
        // Value retains one whole immutable matrix; forty CTAs keep the original row arithmetic.
        let value_matrix = binding
            .ple_matrix_full(&weights, PleMatrixRole::Value)
            .map_err(binding_error)?;
        if value_matrix.rows() != 2560 || value_matrix.bytes().len() != 2560 * 2560 * 2 {
            return Err(Error::InvalidDimension);
        }
        let value = self.add(value_matrix.bytes(), value_matrix.bytes().len())?;
        drop(value_matrix);
        let mut conv = Vec::new();
        conv.try_reserve_exact(weights.conv().len() * 2)
            .map_err(|_| Error::InputAllocation)?;
        for v in weights.conv() {
            if !leleka_quant_core::f16_bits_to_f32(*v).is_finite() {
                return Err(Error::NonFinite);
            }
            conv.extend_from_slice(&v.to_le_bytes());
        }
        let aux = [
            self.add_f32(weights.norm_key())?,
            self.add_f32(weights.norm_query())?,
            self.add_f32(weights.norm_conv())?,
            self.add(&conv, conv.len())?,
        ];
        self.ple = Some(PleResident {
            owner: self.owner.clone(),
            weights,
            key,
            value,
            aux,
        });
        Ok(())
    }
    pub(super) fn validate(&self, binding: &ModelBinding) -> Result<()> {
        self.check(binding)?;
        binding.validate_dense_sources().map_err(binding_error)?;
        binding.validate_ple_sources().map_err(binding_error)
    }
    fn check(&self, binding: &ModelBinding) -> Result<()> {
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        if self.mirror_failed.get() {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    pub(super) fn retained_context(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<&'ctx Context<'ctx>> {
        self.check(binding)?;
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(self.context)
    }
    pub(super) fn gr_scratch(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<RefMut<'_, GrScratch<'ctx>>> {
        self.retained_context(binding, context)?;
        self.gr_scratch
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)
    }
    pub(super) fn transport_failure_flag(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<Cell<bool>>> {
        self.retained_context(binding, context)?;
        Ok(self.mirror_failed.clone())
    }
    pub(super) fn qsa_input<'slot, 'source>(
        &'slot self,
        binding: &ModelBinding,
        layer: u32,
        context: &Context<'_>,
        source: &'source [f32],
    ) -> Result<QsaInputLease<'slot, 'source, 'ctx>> {
        self.retained_context(binding, context)?;
        let resident = self
            .qsa
            .get(layer as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner) || resident.weights.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        let slot = self
            .qsa_input
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        QsaInputScratch::lease(slot, &self.binding, context, layer, source)
    }
    pub(super) fn gdn_input<'slot, 'source>(
        &'slot self,
        binding: &ModelBinding,
        layer: u32,
        context: &Context<'_>,
        source: &'source [f32],
    ) -> Result<GdnInputLease<'slot, 'source, 'ctx>> {
        self.retained_context(binding, context)?;
        let resident = self
            .gdn
            .get(layer as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner) || resident.weights.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        let slot = self
            .gdn_input
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        GdnInputScratch::lease(slot, &self.binding, context, layer, source)
    }
    fn hit(&self) -> Result<()> {
        let mut c = self.counters.get();
        c.hits = c.hits.checked_add(1).ok_or(Error::Overflow)?;
        self.counters.set(c);
        Ok(())
    }
    pub(super) fn gdn(&self, binding: &ModelBinding, layer: u32) -> Result<&GdnResident> {
        self.check(binding)?;
        self.hit()?;
        self.gdn
            .get(layer as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidLayer)
    }
    pub(super) fn gdn_mirror(
        &self,
        binding: &ModelBinding,
        layer: u32,
        context: &Context<'_>,
    ) -> Result<RefMut<'_, GdnStateMirror<'ctx>>> {
        self.check(binding)?;
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        let resident = self
            .gdn
            .get(layer as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner) || resident.weights.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        self.gdn_mirrors
            .get(layer as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidLayer)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)
    }
    pub(super) fn qsa(&self, binding: &ModelBinding, layer: u32) -> Result<&QsaResident> {
        self.check(binding)?;
        self.hit()?;
        self.qsa
            .get(layer as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidLayer)
    }
    pub(super) fn gr(&self, binding: &ModelBinding, role: GrRole) -> Result<&GrResident> {
        self.check(binding)?;
        self.hit()?;
        let index = match role {
            GrRole::Attention(l) if l < 48 => l as usize * 2,
            GrRole::Ffn(l) if l < 48 => l as usize * 2 + 1,
            GrRole::Final => 96,
            _ => return Err(Error::InvalidLayer),
        };
        self.gr.get(index).ok_or(Error::InvalidLayer)
    }
    pub(super) fn router(&self, binding: &ModelBinding, layer: u32) -> Result<&DeviceBuffer<'ctx>> {
        self.check(binding)?;
        self.hit()?;
        let i = *self.router.get(layer as usize).ok_or(Error::InvalidLayer)?;
        self.buffer(i)
    }
    fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers.get(index).ok_or(Error::IdentityMismatch)
    }
    pub(super) fn ple(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<&PleResident> {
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
    pub(super) fn ple_key(&self, entry: &PleResident) -> Result<&DeviceBuffer<'ctx>> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        let matrix = self.buffer(entry.key)?;
        if matrix.len() != 52_428_800 {
            return Err(Error::InvalidDimension);
        }
        Ok(matrix)
    }
    pub(super) fn ple_value(&self, entry: &PleResident) -> Result<&DeviceBuffer<'ctx>> {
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
    pub(super) fn ple_value_tile(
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
        Err(Error::Unsupported(super::contract::Stage::Input))
    }
    pub(super) fn ple_aux(&self, entry: &PleResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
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
    pub(super) fn gdn_matrix(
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
    pub(super) fn gdn_aux(&self, entry: &GdnResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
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
    pub(super) fn qsa_matrix(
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
    pub(super) fn qsa_norms(&self, entry: &QsaResident) -> Result<[&DeviceBuffer<'ctx>; 4]> {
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
    pub(super) fn gr_buffers(
        &self,
        entry: &GrResident,
    ) -> Result<[Option<&DeviceBuffer<'ctx>>; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok([
            entry.buffers[0].map(|i| self.buffer(i)).transpose()?,
            entry.buffers[1].map(|i| self.buffer(i)).transpose()?,
            entry.buffers[2].map(|i| self.buffer(i)).transpose()?,
            entry.buffers[3].map(|i| self.buffer(i)).transpose()?,
        ])
    }
    pub(crate) fn counters(&self) -> DenseCacheCounters {
        self.counters.get()
    }
    pub(crate) fn close(self) -> Result<()> {
        let mut error = self.mirror_failed.get().then_some(Error::CudaExecution);
        if let Some(slot) = self.qsa_input
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.gdn_input
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.gr_scratch
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        for mirror in self.gdn_mirrors.into_iter().flatten() {
            if let Err(e) = mirror.into_inner().close() {
                error.get_or_insert(e);
            }
        }
        for b in self.buffers {
            if let Err(e) = b.release() {
                error.get_or_insert(driver_error(e));
            }
        }
        error.map_or(Ok(()), Err)
    }
}
