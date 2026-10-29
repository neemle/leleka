//! Actor-owned immutable selected-model weights. Numeric session state is separate.
use super::contract::{Error, Result};
use super::gdn::{ALL_MIRROR_BYTES, GdnStateMirror};
use super::gdn::{GdnInputLease, GdnInputScratch, QkScratch};
use super::gr::GrScratch;
use super::qsa_attention::attention_scratch::QsaAttentionScratch;
use super::qsa_index::{QsaIndexKeyCache, QsaPrior, QsaSelectedCache};
use super::qsa_index::{QsaInputLease, QsaInputScratch};
use super::qsa_index::{binding_error, driver_error};
use super::router_scratch::{RouterLease, RouterScratch};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, BoundLayerKind, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole, GrWeights,
    ModelBinding, PleMatrixRole, PleWeights, QsaMatrixKind, QsaMatrixRole, QsaWeights,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::GrBatchInjectWorkspace;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::OriginalVerifyGdnWeights;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::{
    OriginalVerifyGdnProjections, OriginalVerifyGeometry, OriginalVerifyNativeMatrix,
    OriginalVerifyProjBinding, OriginalVerifyQsaProjections,
};
use leleka_cuda_driver::{Context, DeviceBuffer, DeviceSlice, SlabAllocator, SlabPolicy};
use std::{
    cell::{Cell, RefCell, RefMut},
    rc::Rc,
};
const RESERVE: usize = 128 * 1024 * 1024;
// Verifier-window GR/PLE and QSA weight bindings over this cache's own allocations.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "dense_original_verify.rs"]
mod original_verify_weights;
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
type GdnVerificationWorkspace<'ctx> = Rc<RefCell<super::gdn::verification::Workspace<'ctx>>>;
pub(crate) struct DenseWeightCache<'ctx> {
    modules: Option<super::chunk_modules::ChunkModules<'ctx>>,
    binding: BindingIdentity,
    owner: Rc<()>,
    context: &'ctx Context<'ctx>,
    /// Every resident weight, in `add` order. Small ones are sub-ranges of 64 MiB slabs (`dense_slab_policy`): the driver rounds each
    /// separate allocation above 1 MiB up to 2 MiB, which took 688 MiB for about 700 buffers.
    buffers: Vec<DeviceSlice<'ctx>>,
    slabs: Option<SlabAllocator<'ctx>>,
    gdn: Vec<Option<GdnResident>>,
    gdn_mirrors: Vec<Option<RefCell<GdnStateMirror<'ctx>>>>,
    mirror_failed: Rc<Cell<bool>>,
    gdn_four_borrow: bool,
    gdn_input: Option<RefCell<GdnInputScratch<'ctx>>>,
    gdn_qk_workspace: Option<Rc<QkScratch<'ctx>>>,
    qsa_attention_workspace: Option<RefCell<QsaAttentionScratch<'ctx>>>,
    gdn_verification: Option<Rc<RefCell<super::gdn::verification::Workspace<'ctx>>>>,
    /// Idle GDN next-state finite guards (each owns a loaded module and a status word): a prompt chunk's GDN
    /// layer borrows one and gives it back, instead of loading the module once per layer and chunk.
    gdn_guards: RefCell<Vec<leleka_cuda_driver::GdnStateFiniteGuard<'ctx>>>,
    /// Idle 3.1 MB GDN state buffers (`LELEKA_PREFILL_GDN_POOL`): the chunk device's ping-pong scratch and the mirror's spare used to be a
    /// cuMemAlloc / cuMemFree pair each per GDN layer and chunk (4 driver calls x 36 layers, each free a device-wide synchronization).
    gdn_scratch: RefCell<Vec<DeviceBuffer<'ctx>>>,
    gr_scratch: Option<RefCell<GrScratch<'ctx>>>,
    qsa_input: Option<RefCell<QsaInputScratch<'ctx>>>,
    qsa_keys: Option<RefCell<QsaIndexKeyCache<'ctx>>>,
    qsa_selected: Option<RefCell<QsaSelectedCache<'ctx>>>,
    router_scratch: Option<RefCell<RouterScratch<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    gr_batch_workspace: Option<RefCell<GrBatchInjectWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    ple_queue: Option<RefCell<leleka_cuda_driver::PleClosedQueue<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_prompt_capacity: usize,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_batch_workspace: Option<RefCell<leleka_cuda_driver::NativeBatchWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    ple_batch_queue: Option<RefCell<leleka_cuda_driver::PleBatchQueue<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    gdn_batch_resources: Option<RefCell<super::gdn::prefill_batch::GdnBatchResources<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    qsa_native_workspace: Option<RefCell<leleka_cuda_driver::QsaNativeBatchWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_qsa: Option<RefCell<super::qsa_native_resources::NativeQsaResources<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_gdn_fused: Option<Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    gr_batch_completed: Cell<u64>,
    qsa: Vec<Option<QsaResident>>,
    gr: Vec<GrResident>,
    router: Vec<usize>,
    ple: Option<PleResident>,
    counters: Cell<DenseCacheCounters>,
}
impl<'ctx> DenseWeightCache<'ctx> {
    pub(crate) fn new(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_with_selected(binding, context, false)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Self::new_with_selected(binding, context, true)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let mut result = Self::new_qsa_selected(binding, context)?;
        match RouterScratch::new(
            result.binding.clone(),
            context,
            result.mirror_failed.clone(),
        ) {
            Ok(slot) => result.router_scratch = Some(RefCell::new(slot)),
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        result.gdn_four_borrow = true;
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router_gr_batch(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let mut result = Self::new_qsa_selected_router(binding, context)?;
        match context.gr_batch_inject_workspace() {
            Ok(slot) => result.gr_batch_workspace = Some(RefCell::new(slot)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router_gr_batch_qk(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let mut result = Self::new_qsa_selected_router_gr_batch(binding, context)?;
        match QkScratch::new(
            result.binding.clone(),
            context,
            result.mirror_failed.clone(),
        ) {
            Ok(slot) => result.gdn_qk_workspace = Some(Rc::new(slot)),
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        // Caller creates its real PrefixPlan/preload only AFTER this factory.
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router_gr_batch_qk_attention(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Self::new_attention_capacity(binding,context,64)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn new_attention_capacity(binding:&ModelBinding,context:&'ctx Context<'ctx>,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidDimension);}
        let mut result = Self::new_qsa_selected_router_gr_batch_qk(binding, context)?;
        result.native_prompt_capacity=capacity;
        match QsaAttentionScratch::new_experimental(binding, context, result.mirror_failed.clone())
        {
            Ok(slot) => {
                if slot.allocated_bytes() != super::qsa_attention::attention_scratch::SCRATCH_BYTES
                {
                    let _ = slot.close();
                    let _ = result.close();
                    return Err(Error::InvalidDimension);
                }
                result.qsa_attention_workspace = Some(RefCell::new(slot));
            }
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        // This selected actor eagerly owns the actual PLE queue before any
        // expert cache budget is admitted. Default actors retain their path.
        match context.ple_closed_queue() {
            Ok(queue) => result.ple_queue = Some(RefCell::new(queue)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        // Literal prefill GEMM has one model-lifetime vendor handle, stream and
        // actual 32 MiB workspace. Each producer releases its exclusive loan
        // after completion; a row bank never carries it across attention.
        match context.native_batch_workspace() {
            Ok(workspace) => result.native_batch_workspace = Some(RefCell::new(workspace)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        // Original selected mode17 profile has STRATA_PREFILL_BF16X2 absent.
        // HighOnly is explicit. Hi+Lo is a separately qualified load profile.
        match if capacity==64 {context.ple_batch_queue(leleka_cuda_driver::PleBf16Mode::HighOnly)}else{context.ple_batch_queue_for_prompt(leleka_cuda_driver::PleBf16Mode::HighOnly,capacity)} {
            Ok(queue) => result.ple_batch_queue = Some(RefCell::new(queue)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        match if capacity==64 {super::gdn::prefill_batch::GdnBatchResources::new(context,super::gdn::prefill_batch::Bf16Profile::HighOnly)}else{super::gdn::prefill_batch::GdnBatchResources::new_for_prompt(context,super::gdn::prefill_batch::Bf16Profile::HighOnly,capacity)} {
            Ok(resources) => result.gdn_batch_resources = Some(RefCell::new(resources)),
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        match if capacity==64 {context.qsa_native_batch_workspace(leleka_cuda_driver::QsaNativePacking::HighOnly)}else{context.qsa_native_batch_workspace_for_prompt(leleka_cuda_driver::QsaNativePacking::HighOnly,capacity)} {
            Ok(owner) => result.qsa_native_workspace = Some(RefCell::new(owner)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        match if capacity==64 {super::qsa_native_resources::NativeQsaResources::new(context,result.mirror_failed.clone())}else{super::qsa_native_resources::NativeQsaResources::new_for_prompt(context,result.mirror_failed.clone(),capacity)} {
            Ok(owner) => result.native_qsa = Some(RefCell::new(owner)),
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        // The selected native target and verification journal share one actual
        // closed fused program owner, charged before any routed PrefixPlan.
        match context.gdn_fused_t1() {
            Ok(owner) => result.native_gdn_fused = Some(Rc::new(RefCell::new(owner))),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        // Actual scratch, mapped/canonical KV ledger and exact64 banks are eager before routed PrefixPlan.
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn native_qsa(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<std::cell::RefMut<'_, super::qsa_native_resources::NativeQsaResources<'ctx>>> {
        self.retained_context(binding, context)?;
        let resource = self.native_qsa.as_ref().ok_or(Error::IdentityMismatch)?;
        let owner = resource
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        owner.validate(context)?;
        Ok(owner)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn has_native_qsa(&self) -> bool {
        self.native_qsa.is_some()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_gdn_fused(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>> {
        self.retained_context(binding, context)?;
        let owner = self.native_gdn_fused.as_ref().ok_or(Error::IdentityMismatch)?;
        if owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.is_failed() {
            self.mirror_failed.set(true);
            return Err(Error::CudaExecution);
        }
        Ok(owner.clone())
    }
    pub(super) fn qsa_attention_workspace(&self) -> Option<&RefCell<QsaAttentionScratch<'ctx>>> {
        self.qsa_attention_workspace.as_ref()
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_retained_scratch_witness(&self) -> Result<(usize, u64)> {
        let qk = self
            .gdn_qk_workspace
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .test_slot_bytes()?;
        let qsa = self
            .qsa_attention_workspace
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?;
        Ok((
            qk.checked_add(qsa.allocated_bytes())
                .ok_or(Error::Overflow)?,
            qsa.completed_rows(),
        ))
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router_gr_batch_qk_attention_mtp_journal(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let mut cache = Self::new_qsa_selected_router_gr_batch_qk_attention(binding, context)?;
        match super::gdn::verification::Workspace::new(
            cache.binding.clone(),
            context,
            cache.mirror_failed.clone(),
        ) {
            Ok(workspace) => cache.gdn_verification = Some(Rc::new(RefCell::new(workspace))),
            Err(primary) => {
                let _ = cache.close();
                return Err(primary);
            }
        }
        Ok(cache)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_original_prompt_capacity(binding:&ModelBinding,context:&'ctx Context<'ctx>,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity){return Err(Error::InvalidDimension);}
        // Actual weights and scalar/decode state remain model-lifetime owners.
        // Prompt payloads live in the Original aliased arena, so this factory
        // never allocates the legacy capacity-sized PLE/GDN/QSA row banks.
        let mut cache=startup_step("new_with_selected",Self::new_with_selected(binding,context,false))?;
        cache.native_prompt_capacity=capacity;
        let loaded=(||->Result<()>{
            cache.native_batch_workspace=Some(RefCell::new(startup_step("native_batch_workspace",context.native_batch_workspace()).map_err(driver_error)?));
            cache.ple_queue=Some(RefCell::new(startup_step("ple_closed_queue",context.ple_closed_queue()).map_err(driver_error)?));
            cache.native_gdn_fused=Some(Rc::new(RefCell::new(startup_step("gdn_fused_t1",context.gdn_fused_t1()).map_err(driver_error)?)));
            cache.gdn_verification=Some(Rc::new(RefCell::new(startup_step("gdn verification workspace",super::gdn::verification::Workspace::new(
                cache.binding.clone(),context,cache.mirror_failed.clone()))?)));
            cache.gdn_qk_workspace=Some(Rc::new(startup_step("gdn qk scratch",QkScratch::new(cache.binding.clone(),context,cache.mirror_failed.clone()))?));
            cache.router_scratch=Some(RefCell::new(startup_step("router scratch",RouterScratch::new(cache.binding.clone(),context,cache.mirror_failed.clone()))?));
            cache.gr_batch_workspace=Some(RefCell::new(startup_step("gr_batch_inject_workspace",context.gr_batch_inject_workspace()).map_err(driver_error)?));
            cache.gdn_four_borrow=true;
            startup_step("validate",cache.validate(binding))
        })();
        if loaded.is_ok() && let Some(slabs) = cache.slabs.as_ref() {
            let stats = slabs.stats();
            eprintln!(
                "leleka-serve dense weights: {} buffers; {} slabs of {} MiB hold {} of them ({:.1} MiB), {} buffers above {} MiB keep their own allocation ({:.1} MiB driver-estimated)",
                cache.buffers.len(), stats.slabs, SlabPolicy::DENSE.slab_bytes >> 20, stats.carved, stats.carved_bytes as f64 / 1048576.0,
                stats.direct, SlabPolicy::DENSE.direct_above >> 20, stats.direct_bytes as f64 / 1048576.0,
            );
        }
        match loaded{Ok(())=>Ok(cache),Err(primary)=>{let _=cache.close();Err(primary)}}
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_prompt_capacity(&self,binding:&ModelBinding,context:&Context<'_>)->Result<usize> {
        self.retained_context(binding,context)?;
        if self.native_batch_workspace.is_none()||!(1..=8192).contains(&self.native_prompt_capacity) {return Err(Error::IdentityMismatch);}
        Ok(self.native_prompt_capacity)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_prompt_transient_device_bytes(&self,binding:&ModelBinding,context:&Context<'_>)->Result<usize> {
        let capacity=self.native_prompt_capacity(binding,context)?;
        let gr=leleka_cuda_driver::GrNativeBatch::prompt_device_bytes(capacity).map_err(driver_error)?;
        let qsa=leleka_cuda_driver::QsaPromptIndexWorkspace::prompt_output_bytes(capacity).map_err(driver_error)?;
        gr.checked_add(qsa).ok_or(Error::Overflow)
    }
    /// An idle GDN next-state finite guard of this cache's Context, or a new one.
    pub(in crate::qwen_forward) fn take_gdn_guard(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<leleka_cuda_driver::GdnStateFiniteGuard<'ctx>> {
        let context = self.retained_context(binding, context)?;
        let idle = self.gdn_guards.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.pop();
        match idle {
            Some(guard) if !guard.is_failed() => Ok(guard),
            Some(guard) => {
                let _ = guard.close();
                context.gdn_state_finite_guard().map_err(driver_error)
            }
            None => context.gdn_state_finite_guard().map_err(driver_error),
        }
    }
    /// A 3.1 MB GDN state buffer: an idle pooled one when `LELEKA_PREFILL_GDN_POOL` is on, else a fresh allocation. Contents are never assumed.
    pub(in crate::qwen_forward) fn take_gdn_scratch(&self, context: &'ctx Context<'ctx>, bytes: usize) -> Result<DeviceBuffer<'ctx>> {
        if super::gdn::pool_enabled() {
            let idle = self.gdn_scratch.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.pop();
            if let Some(buffer) = idle {
                if buffer.len() == bytes {
                    return Ok(buffer);
                }
                buffer.release().map_err(driver_error)?;
            }
        }
        context.allocate(bytes).map_err(driver_error)
    }
    /// Give a GDN state buffer back: pooled (at most 4) when the switch is on, else released as before.
    pub(in crate::qwen_forward) fn return_gdn_scratch(&self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        if super::gdn::pool_enabled() {
            let mut idle = self.gdn_scratch.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            if idle.len() < 4 {
                idle.push(buffer);
                return Ok(());
            }
        }
        buffer.release().map_err(driver_error)
    }
    /// Give a guard back after a clean use; a failed one is closed instead.
    pub(in crate::qwen_forward) fn return_gdn_guard(
        &self,
        guard: leleka_cuda_driver::GdnStateFiniteGuard<'ctx>,
    ) -> Result<()> {
        if guard.is_failed() {
            return guard.close().map_err(driver_error);
        }
        let mut idle = self.gdn_guards.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        if idle.len() >= 4 {
            drop(idle);
            return guard.close().map_err(driver_error);
        }
        idle.push(guard);
        Ok(())
    }
    pub(in crate::qwen_forward) fn has_gdn_verification_workspace(&self) -> bool {
        self.gdn_verification.is_some()
    }
    pub(in crate::qwen_forward) fn gdn_verification_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<GdnVerificationWorkspace<'ctx>>> {
        self.retained_context(binding, context)?;
        if self.mirror_failed.get() {
            return Err(Error::CudaExecution);
        }
        Ok(self.gdn_verification.clone())
    }
    fn new_with_selected(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        selected: bool,
    ) -> Result<Self> {
        let n = usize::try_from(binding.layer_count()).map_err(|_| Error::Overflow)?;
        if n != 48 {
            return Err(Error::InvalidDimension);
        }
        let mut result = Self {
            modules: None,
            binding: binding.identity(),
            owner: Rc::new(()),
            context,
            buffers: Vec::new(),
            slabs: Some(SlabAllocator::new(context, dense_slab_policy()).map_err(driver_error)?),
            gdn: Vec::new(),
            gdn_mirrors: Vec::new(),
            mirror_failed: Rc::new(Cell::new(false)),
            gdn_four_borrow: false,
            gdn_input: None,
            gdn_qk_workspace: None,
            qsa_attention_workspace: None,
            gdn_verification: None,
            gdn_guards: RefCell::new(Vec::new()),
            gdn_scratch: RefCell::new(Vec::new()),
            gr_scratch: None,
            qsa_input: None,
            qsa_keys: None,
            qsa_selected: None,
            router_scratch: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            gr_batch_workspace: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            ple_queue: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_prompt_capacity: 64,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_batch_workspace: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            ple_batch_queue: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            gdn_batch_resources: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            qsa_native_workspace: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_qsa: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_gdn_fused: None,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            gr_batch_completed: Cell::new(0),
            qsa: Vec::new(),
            gr: Vec::new(),
            router: Vec::new(),
            ple: None,
            counters: Cell::new(DenseCacheCounters::default()),
        };
        result.modules = Some(super::chunk_modules::ChunkModules::new(
            context,
            result.mirror_failed.clone(),
        ));
        let loaded = (|| -> Result<()> {
            // Optional fixed byte workspace is eagerly charged before lazy MoE growth.
            if selected {
                result.qsa_selected = Some(RefCell::new(QsaSelectedCache::new(
                    result.binding.clone(),
                    context,
                    result.mirror_failed.clone(),
                )?));
            }
            result.qsa_keys = Some(RefCell::new(QsaIndexKeyCache::new(
                result.binding.clone(),
                context,
                result.mirror_failed.clone(),
            )?));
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
        let mut b = self.slabs.as_mut().ok_or(Error::IdentityMismatch)?.allocate(bytes.len()).map_err(driver_error)?;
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
            #[cfg(test)]
            eprintln!(
                "PUBLIC CUDA stage=dense-cache-fence shared_failed=true context_poisoned={} allocated={} budget={}",
                self.context.is_poisoned(),
                self.context.allocated_bytes(),
                self.context.budget_bytes()
            );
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
    pub(super) fn router_scratch<'loan>(
        &'loan self,
        binding: &ModelBinding,
        context: &Context<'_>,
        source: &'loan super::gr::ResidualReady,
    ) -> Result<Option<RouterLease<'loan, 'ctx>>> {
        self.retained_context(binding, context)?;
        let Some(slot) = &self.router_scratch else {
            return Ok(None);
        };
        // This matrix is an actual immutable buffer created by this cache on
        // the retained Context for this bound layer; no external view is used.
        let matrix = self.router(binding, source.identity().layer().get())?;
        let slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        RouterScratch::lease(slot, &self.binding, context, source, matrix).map(Some)
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_router_witness(&self) -> Result<u64> {
        self.router_scratch
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow()
            .map(|slot| slot.completed())
            .map_err(|_| Error::IdentityMismatch)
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
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn gr_batch_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, GrBatchInjectWorkspace<'ctx>>>> {
        let Some(slot) = &self.gr_batch_workspace else {
            return Ok(None);
        };
        self.retained_context(binding, context)?;
        slot.try_borrow_mut()
            .map(Some)
            .map_err(|_| Error::IdentityMismatch)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn ple_queue(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, leleka_cuda_driver::PleClosedQueue<'ctx>>>> {
        self.retained_context(binding, context)?;
        self.ple_queue
            .as_ref()
            .map(|queue| queue.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn native_batch_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, leleka_cuda_driver::NativeBatchWorkspace<'ctx>>>> {
        self.retained_context(binding, context)?;
        self.native_batch_workspace
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn ple_batch_queue(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, leleka_cuda_driver::PleBatchQueue<'ctx>>>> {
        self.retained_context(binding, context)?;
        self.ple_batch_queue
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn gdn_batch_resources(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, super::gdn::prefill_batch::GdnBatchResources<'ctx>>>> {
        self.retained_context(binding, context)?;
        if self.mirror_failed.get() {
            return Err(Error::CudaExecution);
        }
        self.gdn_batch_resources
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn qsa_native_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, leleka_cuda_driver::QsaNativeBatchWorkspace<'ctx>>>> {
        self.retained_context(binding, context)?;
        if self.mirror_failed.get() {
            return Err(Error::CudaExecution);
        }
        self.qsa_native_workspace
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn test_record_gr_batch_completed(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<()> {
        self.retained_context(binding, context)?;
        if self.gr_batch_workspace.is_none() {
            return Err(Error::IdentityMismatch);
        }
        let count = self
            .gr_batch_completed
            .get()
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        self.gr_batch_completed.set(count);
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_gr_batch_completions(&self) -> u64 {
        self.gr_batch_completed.get()
    }
    pub(super) fn has_gdn_qk_workspace(&self) -> bool {
        self.gdn_qk_workspace.is_some()
    }
    pub(super) fn gdn_qk_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        identity: super::contract::TokenLayer,
    ) -> Result<Rc<QkScratch<'ctx>>> {
        self.retained_context(binding, context)?;
        let resident = self
            .gdn
            .get(identity.layer().get() as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner)
            || resident.weights.layer() != identity.layer().get()
            || identity.layer().get() % 4 == 3
        {
            return Err(Error::IdentityMismatch);
        }
        self.gdn_qk_workspace.clone().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn gdn_four_borrow(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<bool> {
        self.retained_context(binding, context)?;
        Ok(self.gdn_four_borrow)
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
    pub(super) fn has_qsa_selected(&self) -> bool {
        self.qsa_selected.is_some()
    }
    pub(super) fn qsa_selected(
        &self,
        binding: &ModelBinding,
        layer: u32,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, QsaSelectedCache<'ctx>>>> {
        self.retained_context(binding, context)?;
        let resident = self
            .qsa
            .get(layer as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidLayer)?;
        if !Rc::ptr_eq(&self.owner, &resident.owner) || resident.weights.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        self.qsa_selected
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    pub(super) fn qsa_select(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        candidate: &QsaPrior,
        iq: &[f32],
        position: u32,
    ) -> Result<Box<[i32]>> {
        self.retained_context(binding, context)?;
        self.qsa_keys
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?
            .select(&self.binding, context, candidate, iq, position)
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
        self.buffers.get(index).map(|slice| &**slice).ok_or(Error::IdentityMismatch)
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
    /// Ordered, retained operands for the native verifier's thirty-six GDN
    /// layers.  These are the cache's actual allocations: no host-side weight
    /// conversion or subrange projection is permitted at this boundary.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn original_verify_gdn_weights<'a>(
        &'a self,
        binding: &ModelBinding,
    ) -> Result<[OriginalVerifyGdnWeights<'a, 'ctx>; 36]> {
        self.check(binding)?;
        let mut retained = Vec::new();
        retained
            .try_reserve_exact(36)
            .map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Gdn {
                continue;
            }
            let resident = self.gdn(binding, layer.index())?;
            let (alpha, alpha_kind) = self.gdn_matrix(resident, GdnMatrixRole::Alpha)?;
            let (beta, beta_kind) = self.gdn_matrix(resident, GdnMatrixRole::Beta)?;
            if alpha_kind != GdnMatrixKind::Bf16 || beta_kind != GdnMatrixKind::Bf16 {
                return Err(Error::Unsupported(super::contract::Stage::Gdn));
            }
            let aux = self.gdn_aux(resident)?;
            retained.push(OriginalVerifyGdnWeights {
                conv: aux[0],
                alpha,
                beta,
                dt: aux[1],
                a: aux[2],
                norm: aux[3],
            });
        }
        retained.try_into().map_err(|_| Error::InvalidDimension)
    }
    /// The twelve QSA layers' indexer K norm gamma (128 F32 each), in layer order: the verifier's
    /// indexer append re-normalizes each raw index key with exactly these cache allocations.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn original_verify_qsa_gamma<'a>(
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
    /// The native-format (GGUF block) MMVQ projection matrices of the 36 GDN and 12 QSA
    /// layers for the literal Verifier window: the cache's own allocations, borrowed.
    /// A matrix the cache holds as BF16 has no native MMVQ owner and is refused.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn original_verify_projections<'a>(
        &'a self,
        binding: &ModelBinding,
        geometry: &OriginalVerifyGeometry,
    ) -> Result<OriginalVerifyProjBinding<'a, 'ctx>> {
        self.check(binding)?;
        let gdn_type = |kind: GdnMatrixKind| -> Result<u32> {
            match kind {
                GdnMatrixKind::Q8_0 => Ok(8),
                GdnMatrixKind::Q4K => Ok(12),
                GdnMatrixKind::Q5K => Ok(13),
                GdnMatrixKind::Q6K => Ok(14),
                GdnMatrixKind::Iq4Nl => Ok(20),
                GdnMatrixKind::Iq4Xs => Ok(23),
                GdnMatrixKind::Bf16 => Err(Error::Unsupported(super::contract::Stage::Gdn)),
            }
        };
        let qsa_type = |kind: QsaMatrixKind| -> Result<u32> {
            match kind {
                QsaMatrixKind::Q4K => Ok(12),
                QsaMatrixKind::Q5K => Ok(13),
                QsaMatrixKind::Q6K => Ok(14),
                QsaMatrixKind::Iq4Xs => Ok(23),
                QsaMatrixKind::Bf16 => Err(Error::Unsupported(super::contract::Stage::QsaAttention)),
            }
        };
        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        gdn.try_reserve_exact(36).map_err(|_| Error::InputAllocation)?;
        qsa.try_reserve_exact(12).map_err(|_| Error::InputAllocation)?;
        for layer in binding.ordered_layers() {
            match layer.kind() {
                BoundLayerKind::Gdn => {
                    let resident = self.gdn(binding, layer.index())?;
                    let mut matrix = |role| -> Result<OriginalVerifyNativeMatrix<'_, 'ctx>> {
                        let (buffer, kind) = self.gdn_matrix(resident, role)?;
                        Ok(OriginalVerifyNativeMatrix { kind: gdn_type(kind)?, buffer })
                    };
                    gdn.push(OriginalVerifyGdnProjections {
                        qkv: matrix(GdnMatrixRole::Qkv)?,
                        gate: matrix(GdnMatrixRole::Z)?,
                        out: matrix(GdnMatrixRole::Out)?,
                    });
                }
                BoundLayerKind::Qsa => {
                    let resident = self.qsa(binding, layer.index())?;
                    let mut matrix = |role| -> Result<OriginalVerifyNativeMatrix<'_, 'ctx>> {
                        let (buffer, kind) = self.qsa_matrix(resident, role)?;
                        Ok(OriginalVerifyNativeMatrix { kind: qsa_type(kind)?, buffer })
                    };
                    qsa.push(OriginalVerifyQsaProjections {
                        k: matrix(QsaMatrixRole::K)?,
                        v: matrix(QsaMatrixRole::V)?,
                        q: matrix(QsaMatrixRole::Q)?,
                        out: matrix(QsaMatrixRole::Out)?,
                    });
                }
            }
        }
        OriginalVerifyProjBinding::new(self.context, geometry, gdn, qsa).map_err(driver_error)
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
    pub(super) fn chunk_modules(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<&super::chunk_modules::ChunkModules<'ctx>> {
        self.retained_context(binding, context)?;
        self.modules.as_ref().ok_or(Error::IdentityMismatch)
    }
    pub(crate) fn close(self) -> Result<()> {
        let mut error = self.mirror_failed.get().then_some(Error::CudaExecution);
        for guard in self.gdn_guards.take() {
            if let Err(e) = guard.close() {
                error.get_or_insert(driver_error(e));
            }
        }
        for buffer in self.gdn_scratch.take() {
            if let Err(e) = buffer.release() {
                error.get_or_insert(driver_error(e));
            }
        }
        if let Some(modules) = self.modules
            && let Err(e) = modules.close()
        {
            error.get_or_insert(e);
        }
        if let Some(selected) = self.qsa_selected
            && let Err(e) = selected.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(keys) = self.qsa_keys
            && let Err(e) = keys.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.gdn_verification {
            let result = Rc::try_unwrap(slot)
                .map_err(|_| Error::IdentityMismatch)
                .and_then(|slot| slot.into_inner().close());
            if let Err(failure) = result {
                error.get_or_insert(failure);
            }
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.native_gdn_fused {
            let result = Rc::try_unwrap(owner)
                .map_err(|_| Error::IdentityMismatch)
                .and_then(|owner| owner.into_inner().close().map_err(driver_error));
            if let Err(failure) = result {
                error.get_or_insert(failure);
            }
        }
        if let Some(slot) = self.qsa_attention_workspace
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.qsa_input
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.gdn_qk_workspace
            && let Err(e) = QkScratch::close(slot)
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
        if let Some(slot) = self.router_scratch
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(slot) = self.gr_batch_workspace
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(queue) = self.ple_queue
            && let Err(e) = queue.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(queue) = self.ple_batch_queue
            && let Err(e) = queue.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(resources) = self.gdn_batch_resources
            && let Err(e) = resources.into_inner().close()
        {
            error.get_or_insert(e);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.native_qsa
            && let Err(e) = owner.into_inner().close()
        {
            error.get_or_insert(e);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.qsa_native_workspace
            && let Err(e) = owner.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(workspace) = self.native_batch_workspace
            && let Err(e) = workspace.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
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
        if let Some(slabs) = self.slabs
            && let Err(e) = slabs.release()
        {
            error.get_or_insert(driver_error(e));
        }
        error.map_or(Ok(()), Err)
    }
}
/// `LELEKA_DENSE_SLAB=0` keeps one allocation per weight (the A/B arm and the rollback); otherwise the dense weights are packed
/// into 64 MiB slabs. Both place the same bytes: only buffer addresses move.
fn dense_slab_policy() -> SlabPolicy {
    if std::env::var("LELEKA_DENSE_SLAB").is_ok_and(|v| v == "0" || v == "off") {
        // every request above one byte exceeds the direct limit: no slab is ever opened
        SlabPolicy { direct_above: 1, ..SlabPolicy::DENSE }
    } else {
        SlabPolicy::DENSE
    }
}
/// Startup refusals collapse into one error class; name the step that refused on stderr.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn startup_step<T, E: std::fmt::Debug>(step: &str, result: std::result::Result<T, E>) -> std::result::Result<T, E> {
    if let Err(error) = &result {
        eprintln!("DenseWeightCache::new_original_prompt_capacity: {step} refused: {error:?}");
    }
    result
}
