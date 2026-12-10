//! The base constructors of the MoE cache: the empty cache of one binding and context, the pinned MTP pack upload
//! (with or without its expert bank), and the MMQ, native MMQ and integer IQ3 variants with the retained MTP KV.

use super::{
    Cell, Context, Dense, Error, HashMap, MmqRoutingPolicy, ModelBinding, MoeWeightCache, MtpKind, MtpKvResident,
    MtpRole, Rc, RefCell, Result, WeightCacheCounters, binding_error, driver_error, room_fits,
};

/// The unfilled cache of one binding/context: every owner empty, every counter zero. The field list is a data literal
/// of the cache struct, kept out of the constructor's body.
macro_rules! blank_cache {
    ($binding:expr, $context:expr) => {
        Self {
            context: $context,
            binding: $binding.identity(),
            main: HashMap::new(),
            main_bytes: 0,
            lru: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            pinned: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            learned_main: false,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            learned_metadata_bytes: 0,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            adaptive: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            cpu_miss: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            routed_outputs: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            ephemeral_routed: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            adaptive_shared: None,
            age: 0,
            window_pins: Default::default(),
            raw_evictions: Cell::new(0),
            failed: Cell::new(false),
            bank: None,
            dense: Vec::new(),
            counters: WeightCacheCounters::default(),
            mtp_hits: Cell::new(0),
            mmq_workspace: None,
            mmq_policy: MmqRoutingPolicy::Existing,
            original_prompt_mmq: false,
            mmq_owner: Rc::new(()),
            mtp_kv: RefCell::new(None),
            mtp_experts: RefCell::new(None),
            target_shared: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_prefill: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_prompt_device: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_expert_bank: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_copy_schedule: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_prompt_metadata_bytes: 0,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_finite_experts: [0; crate::qwen_forward::moe_weight_cache::FINITE_EXPERT_WORDS],
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            original_span_cache: (0, Vec::new()),
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            prompt_routing: None,
            routed_finite: None,
            routed_workspace: None,
            routed_resident: None,
            mtp_input_workspace: None,
            #[cfg(test)]
            mtp_input_completions: Cell::new(0),
            #[cfg(test)]
            shared_tail_witness: Cell::new(0),
            #[cfg(test)]
            lru_witness: Cell::new((0, 0, 0)),
            #[cfg(test)]
            mmq_dispatch_witness: Cell::new((0, 0, 0)),
            #[cfg(test)]
            mmq_triplet_witness: Cell::new((0, 0, 0)),
        }
    };
}

use crate::model_binding::weight_binding::MtpWeights;

/// F32 dense rows keep a host copy of their words; every other kind keeps none.
fn dense_f32_words(kind: MtpKind, bytes: &[u8]) -> Result<Option<Box<[f32]>>> {
    if kind != MtpKind::F32 {
        return Ok(None);
    }
    let mut values = Vec::new();
    values.try_reserve_exact(bytes.len() / 4).map_err(|_| Error::InputAllocation)?;
    for word in bytes.as_chunks::<4>().0 {
        values.push(f32::from_le_bytes(*word));
    }
    Ok(Some(values.into_boxed_slice()))
}
/// The `(dense.bin, experts.bin)` lengths of a pinned pack, as host sizes.
fn pack_file_bytes(pack: &MtpWeights) -> Result<(usize, usize)> {
    let host = |bytes: u64| usize::try_from(bytes).map_err(|_| Error::Overflow);
    Ok((host(pack.dense_file_bytes())?, host(pack.expert_file_bytes())?))
}
impl<'ctx> MoeWeightCache<'ctx> {
    /// Source-only experimental candidate: preserve a reusable 1 GiB spill floor.
    /// Root must bind this policy in fixture/serving identity before selection.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::profile_with_mtp_input_and_spill_floor(binding, context, bytes, true, 1usize << 30)
    }
    pub(in super::super::super) fn note_transport_failure(&self) {
        self.failed.set(true);
    }
    pub(crate) fn new(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_with_mtp_experts(binding, context, true)
    }
    /// Bytes `new` charges against the budget for the pinned MTP pack, from its `(dense.bin, experts.bin)` lengths:
    /// the dense roles always, the expert bank only when it is uploaded.
    pub(in crate::qwen_forward) const fn mtp_pack_charge(files: (usize, usize), mtp_experts: bool) -> usize {
        (if mtp_experts { files.1 } else { 0 }) + files.0
    }
    /// `mtp_experts == false` leaves the pinned pack's EXPERT BANK (the draft layer's routed experts, 707,788,800
    /// bytes for Flash-Next) out of VRAM. The serve stack
    /// passes false when it loads the draft layer from an RT directory (`--mtp-rt-dir`, the product path): that path
    /// streams its own copy of the
    /// experts (`original_mtp_rt_bank`) and never reads this one, so keeping both held 675 MiB of VRAM (and the host
    /// copy during the upload) for nothing.
    /// The pack's dense roles are still uploaded: the draft-KV recording of the prompt path reads them through
    /// `mtp_matrix`.
    pub(crate) fn new_with_mtp_experts(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        mtp_experts: bool,
    ) -> Result<Self> {
        let mut cache = blank_cache!(binding, context);
        cache.room(0)?;
        if binding.has_mtp() {
            cache.upload_mtp_pack(binding, mtp_experts)?;
        }
        Ok(cache)
    }
    fn upload_mtp_pack(&mut self, binding: &ModelBinding, mtp_experts: bool) -> Result<()> {
        let pack = binding.mtp_weights().map_err(binding_error)?;
        self.room(Self::mtp_pack_charge(pack_file_bytes(pack)?, mtp_experts))?;
        if mtp_experts {
            let data = pack.expert_bank(binding).map_err(binding_error)?;
            let bank = self.upload(&data)?;
            self.bank = Some(Rc::new(bank));
            drop(data);
            self.counters.misses = self.counters.misses.saturating_add(1);
        }
        let mut total = 0usize;
        for role in pack.dense_roles(binding).map_err(binding_error)? {
            self.upload_dense_role(pack, binding, role, &mut total)?;
        }
        Ok(())
    }
    fn upload_dense_role(
        &mut self,
        pack: &MtpWeights,
        binding: &ModelBinding,
        role: MtpRole,
        total: &mut usize,
    ) -> Result<()> {
        let rows = pack.dense_complete(binding, role).map_err(binding_error)?;
        *total = total.checked_add(rows.bytes().len()).ok_or(Error::Overflow)?;
        if *total as u64 > pack.dense_file_bytes() {
            return Err(Error::InvalidDimension);
        }
        let f32 = dense_f32_words(rows.kind(), rows.bytes())?;
        let buffer = self.upload(rows.bytes())?;
        self.dense.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        self.counters.misses = self.counters.misses.saturating_add(1);
        self.dense.push(Dense {
            role,
            kind: rows.kind(),
            rows: rows.rows(),
            columns: rows.columns(),
            buffer: Rc::new(buffer),
            f32,
        });
        Ok(())
    }
    /// Explicit private experiment only. Allocate/charge the persistent
    /// workspace before MTP-bank upload or any lazy main-LRU fill. Normal new()
    /// creates no workspace and keeps the unchanged native T1 path.
    pub(crate) fn new_mmq(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        let workspace = context.mmq_workspace().map_err(driver_error)?;
        Self::assemble_mmq(binding, context, workspace)
    }
    /// Explicit private native-certified activation experiment. The immutable
    /// workspace policy applies to GU and Down; normal new()/new_mmq() retain
    /// their existing native/original-D4 policy, respectively.
    pub(crate) fn new_native_mmq(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        let workspace = context.native_mmq_workspace().map_err(driver_error)?;
        Self::assemble_mmq(binding, context, workspace)
    }
    /// Private source-only candidate: raw integer MMA is admitted only for
    /// legal routed GU18. All persistent scratch (including 13,107,200 bytes
    /// of integer dots) is charged before MTP upload and main-cache growth.
    pub(crate) fn new_native_integer_iq3_mmq(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_native_integer_iq3_mmq_with_prompt(binding, context, false)
    }
    pub(in super::super) fn new_native_integer_iq3_mmq_with_prompt(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        original_prompt: bool,
    ) -> Result<Self> {
        let workspace = if original_prompt {
            context.native_integer_iq3_mmq_original_formats_workspace()
        } else {
            context.native_integer_iq3_mmq_workspace()
        }
        .map_err(driver_error)?;
        let mut cache = Self::assemble_mmq(binding, context, workspace)?;
        cache.mmq_policy = MmqRoutingPolicy::NativeIntegerIq3;
        cache.original_prompt_mmq = original_prompt;
        if binding.has_mtp() {
            let result = cache.admit_fixed_mtp_experts(binding, context);
            if let Err(primary) = result {
                let _ = cache.close();
                return Err(primary);
            }
        }
        Ok(cache)
    }
    fn admit_fixed_mtp_experts(&mut self, binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<()> {
        let charge = super::super::super::mtp_experts::fixed_workspace::ALLOCATED_BYTES;
        self.reserve_mmq_transient(binding, context, charge.checked_add(512 * 1024).ok_or(Error::Overflow)?)?;
        let fixed = super::super::super::mtp_experts::fixed_workspace::MtpExpertWorkspace::new(
            binding.identity(),
            Rc::clone(&self.mmq_owner),
            context,
        )?;
        *self.mtp_experts.get_mut() = Some(fixed);
        Ok(())
    }
    /// Existing explicit NativeDown outer256 retained-GR mode only. All old
    /// constructors keep the original full-window MTP transport.
    pub(crate) fn new_native_integer_iq3_mmq_retained_mtp_kv(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Self::new_native_integer_iq3_mmq_retained_mtp_kv_with_prompt(binding, context, false)
    }
    pub(in super::super) fn new_native_integer_iq3_mmq_retained_mtp_kv_with_prompt(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        original_prompt: bool,
    ) -> Result<Self> {
        if !binding.has_mtp() {
            return Err(Error::IdentityMismatch);
        }
        if !room_fits(context.allocated_bytes(), context.budget_bytes(), 0, 128 * 1024 * 1024) {
            return Err(Error::InputAllocation);
        }
        let ring = context.mtp_dense_kv_ring().map_err(driver_error)?;
        let cache = match Self::new_native_integer_iq3_mmq_with_prompt(binding, context, original_prompt) {
            Ok(cache) => cache,
            Err(primary) => {
                let _ = ring.close();
                return Err(primary);
            }
        };
        let resident = MtpKvResident::new(binding.identity(), context, Rc::clone(&cache.mmq_owner), ring)?;
        *cache.mtp_kv.borrow_mut() = Some(resident);
        Ok(cache)
    }
}
