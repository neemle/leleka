//! Lookups of the dense cache that the decode and prompt paths borrow from: GDN batch resources, QSA workspace,
//! GDN and QSA scratch loans, and the per-layer GDN, QSA, GR and router entries with buffer handles for a held
//! verify assembly.

use super::{
    Cell, Context, DenseWeightCache, DeviceBuffer, DeviceRef, Error, GdnInputLease, GdnInputScratch, GdnResident,
    GdnStateMirror, GrResident, GrRole, ModelBinding, QkScratch, QsaInputLease, QsaInputScratch, QsaResident,
    QsaSelectedCache, QsaSelectionRequest, Rc, RefMut, Result,
};

impl<'ctx> DenseWeightCache<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn gdn_batch_resources(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, super::super::super::gdn::prefill_batch::GdnBatchResources<'ctx>>>> {
        self.retained_context(binding, context)?;
        if self.mirror_failed.get() {
            return Err(Error::CudaExecution);
        }
        self.workspaces
            .gdn_batch_resources
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn qsa_native_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, leleka_cuda_driver::QsaNativeBatchWorkspace<'ctx>>>> {
        self.retained_context(binding, context)?;
        if self.mirror_failed.get() {
            return Err(Error::CudaExecution);
        }
        self.workspaces
            .qsa_native_workspace
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn test_record_gr_batch_completed(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<()> {
        self.retained_context(binding, context)?;
        if self.workspaces.gr_batch_workspace.is_none() {
            return Err(Error::IdentityMismatch);
        }
        let count = self.workspaces.gr_batch_completed.get().checked_add(1).ok_or(Error::Overflow)?;
        self.workspaces.gr_batch_completed.set(count);
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_gr_batch_completions(&self) -> u64 {
        self.workspaces.gr_batch_completed.get()
    }
    pub(in super::super::super) fn has_gdn_qk_workspace(&self) -> bool {
        self.workspaces.gdn_qk_workspace.is_some()
    }
    pub(in super::super::super) fn gdn_qk_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        identity: super::super::super::contract::TokenLayer,
    ) -> Result<Rc<QkScratch<'ctx>>> {
        self.retained_context(binding, context)?;
        let resident =
            self.gdn.get(identity.layer().get() as usize).and_then(Option::as_ref).ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner)
            || resident.weights.layer() != identity.layer().get()
            || identity.layer().get() % 4 == 3
        {
            return Err(Error::IdentityMismatch);
        }
        self.workspaces.gdn_qk_workspace.clone().ok_or(Error::IdentityMismatch)
    }
    pub(in super::super::super) fn gdn_four_borrow(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<bool> {
        self.retained_context(binding, context)?;
        Ok(self.gdn_four_borrow)
    }
    pub(in super::super::super) fn transport_failure_flag(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<Cell<bool>>> {
        self.retained_context(binding, context)?;
        Ok(self.mirror_failed.clone())
    }
    pub(in super::super::super) fn qsa_input<'slot, 'source>(
        &'slot self,
        binding: &ModelBinding,
        layer: u32,
        context: &Context<'_>,
        source: &'source [f32],
    ) -> Result<QsaInputLease<'slot, 'source, 'ctx>> {
        self.retained_context(binding, context)?;
        let resident = self.qsa.get(layer as usize).and_then(Option::as_ref).ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner) || resident.weights.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        let slot = self
            .workspaces
            .qsa_input
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        QsaInputScratch::lease(slot, &self.binding, context, layer, source)
    }
    pub(in super::super::super) fn has_qsa_selected(&self) -> bool {
        self.workspaces.qsa_selected.is_some()
    }
    pub(in super::super::super) fn qsa_selected(
        &self,
        binding: &ModelBinding,
        layer: u32,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, QsaSelectedCache<'ctx>>>> {
        self.retained_context(binding, context)?;
        let resident = self.qsa.get(layer as usize).and_then(Option::as_ref).ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner) || resident.weights.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        self.workspaces
            .qsa_selected
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    pub(in super::super::super) fn qsa_select(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        request: QsaSelectionRequest<'_>,
    ) -> Result<Box<[i32]>> {
        self.retained_context(binding, context)?;
        self.workspaces
            .qsa_keys
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?
            .select(&self.binding, context, request)
    }
    pub(in super::super::super) fn gdn_input<'slot, 'source>(
        &'slot self,
        binding: &ModelBinding,
        layer: u32,
        context: &Context<'_>,
        source: &'source [f32],
    ) -> Result<GdnInputLease<'slot, 'source, 'ctx>> {
        self.retained_context(binding, context)?;
        let resident = self.gdn.get(layer as usize).and_then(Option::as_ref).ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner) || resident.weights.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        let slot = self
            .workspaces
            .gdn_input
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        GdnInputScratch::lease(slot, &self.binding, context, layer, source)
    }
    pub(in super::super) fn hit(&self) -> Result<()> {
        let mut c = self.counters.get();
        c.hits = c.hits.checked_add(1).ok_or(Error::Overflow)?;
        self.counters.set(c);
        Ok(())
    }
    pub(in super::super::super) fn gdn(&self, binding: &ModelBinding, layer: u32) -> Result<&GdnResident> {
        self.check(binding)?;
        self.hit()?;
        self.gdn.get(layer as usize).and_then(Option::as_ref).ok_or(Error::InvalidLayer)
    }
    pub(in super::super::super) fn gdn_mirror(
        &self,
        binding: &ModelBinding,
        layer: u32,
        context: &Context<'_>,
    ) -> Result<RefMut<'_, GdnStateMirror<'ctx>>> {
        self.check(binding)?;
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        let resident = self.gdn.get(layer as usize).and_then(Option::as_ref).ok_or(Error::InvalidLayer)?;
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
    pub(in super::super::super) fn qsa(&self, binding: &ModelBinding, layer: u32) -> Result<&QsaResident> {
        self.check(binding)?;
        self.hit()?;
        self.qsa.get(layer as usize).and_then(Option::as_ref).ok_or(Error::InvalidLayer)
    }
    pub(in super::super::super) fn gr(&self, binding: &ModelBinding, role: GrRole) -> Result<&GrResident> {
        self.check(binding)?;
        self.hit()?;
        let layers = binding.layer_count();
        let index = match role {
            GrRole::Attention(l) if l < layers => l as usize * 2,
            GrRole::Ffn(l) if l < layers => l as usize * 2 + 1,
            GrRole::Final => layers as usize * 2,
            _ => return Err(Error::InvalidLayer),
        };
        self.gr.get(index).ok_or(Error::InvalidLayer)
    }
    pub(in super::super::super) fn router(&self, binding: &ModelBinding, layer: u32) -> Result<&DeviceBuffer<'ctx>> {
        self.check(binding)?;
        self.hit()?;
        let i = *self.router.get(layer as usize).ok_or(Error::InvalidLayer)?;
        self.buffer(i)
    }
    pub(in super::super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers.get(index).map(|slice| &**slice).ok_or(Error::IdentityMismatch)
    }
    /// A shared handle to buffer `index` for a held verify assembly: one reference-count increment, so the
    /// allocation outlives this cache's own release of it.
    pub(in super::super) fn handle(&self, index: usize) -> Result<DeviceRef<'ctx>> {
        self.buffers.get(index).cloned().ok_or(Error::IdentityMismatch)
    }
    /// `handle` of several slots at once, in order.
    pub(in super::super) fn handles<const N: usize>(&self, slots: [usize; N]) -> Result<[DeviceRef<'ctx>; N]> {
        let mut out = Vec::new();
        out.try_reserve_exact(N).map_err(|_| Error::InputAllocation)?;
        for slot in slots {
            out.push(self.handle(slot)?);
        }
        out.try_into().map_err(|_| Error::InvalidDimension)
    }
}
