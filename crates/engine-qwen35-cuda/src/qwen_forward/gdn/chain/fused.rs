//! The fused T1 row of the step-local chain (STRA-169). Child of the chain module: it needs the private slot,
//! epoch and operand machinery, and adds no new authority. ONE closed driver drain (`GdnFusedT1`) runs the Original
//! default `fused_gdn_conv_l2` + `fused_gdn_ab` + `fused_gdn_step_norm`; every stage output has a complete finite
//! scan; nothing is published unless the whole drain was clean (the pending `y` operand becomes a `DeviceProduct`
//! only then, exactly like `run_row_queue`).
use crate::qwen_forward::gdn::shape_of;
use super::{
    Chain, DeviceBuffer, DeviceOperand, DeviceProduct, Error, Product, Result, Role, allocate, download, driver_error,
    validate_values,
};
use leleka_cuda_driver::{GdnFusedCompletion, GdnFusedPrefix, GdnFusedStage, GdnFusedT1};

/// Every operand of one fused row. The host-validated QKV product is the unchanged scalar-chain product; Z stays on
/// device as a pending operand the program scans first.
pub(in crate::qwen_forward::gdn) struct FusedInputs<'a, 'ctx> {
    pub(in crate::qwen_forward::gdn) qkv: &'a Product,
    pub(in crate::qwen_forward::gdn) z: &'a DeviceOperand,
    /// Canonical immutable prior history `[10240][3]` (host, finite-checked).
    pub(in crate::qwen_forward::gdn) prior_history: &'a [f32],
    /// The exact f32 `[2560]` activation (the Original passes `mixed` to `fused_gdn_ab`).
    pub(in crate::qwen_forward::gdn) mixed: &'a DeviceBuffer<'ctx>,
    /// The exact BF16 `[48][2560]` alpha / beta matrices (raw device bytes, as the Original kernel reads them).
    pub(in crate::qwen_forward::gdn) w_alpha: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward::gdn) w_beta: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward::gdn) conv_weights: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward::gdn) dt: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward::gdn) a: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward::gdn) gamma: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward::gdn) epsilon: f32,
}
/// Canonical next history is the only chain-owned host product; the normalized readout stays on device for the
/// unchanged Out projection. The updated state is returned separately for the mirror's candidate.
pub(in crate::qwen_forward::gdn) struct FusedRow {
    pub(in crate::qwen_forward::gdn) next_history: Product,
    pub(in crate::qwen_forward::gdn) normalized: DeviceProduct,
}

/// The device state a fused row reads and updates: the bit-exact resident mirror of the prior state on a key hit, and
/// the candidate state buffer, updated in place.
#[derive(Clone, Copy)]
struct FusedState<'a, 'ctx> {
    resident: Option<&'a DeviceBuffer<'ctx>>,
    next_state: &'a DeviceBuffer<'ctx>,
}

/// The five chain slots one fused row writes.
struct FusedSlots {
    next: DeviceOperand,
    h: DeviceOperand,
    gate: DeviceOperand,
    beta: DeviceOperand,
    y: DeviceOperand,
}
/// The driver buffers behind one fused row's operands, resolved in the original order.
struct FusedBuffers<'a> {
    qkv: &'a DeviceBuffer<'a>,
    z: &'a DeviceBuffer<'a>,
    next: &'a DeviceBuffer<'a>,
    h: &'a DeviceBuffer<'a>,
    gate: &'a DeviceBuffer<'a>,
    beta: &'a DeviceBuffer<'a>,
    y: &'a DeviceBuffer<'a>,
}

impl<'ctx> Chain<'ctx> {
    /// ONE drain for conv + SiLU + L2, alpha/beta + gate, the state update and the output norm, with a full finite
    /// scan of every stage output and the fetch of the candidate state/history after a clean drain. `resident` is the
    /// bit-exact device mirror of the prior state on a key hit (`None`: `next_state` already holds the canonical
    /// prior bytes). `next_state` is the candidate state buffer, updated in place.
    pub(in crate::qwen_forward::gdn) fn run_fused_row(
        &mut self,
        program: &mut GdnFusedT1<'ctx>,
        resident: Option<&DeviceBuffer<'ctx>>,
        next_state: &DeviceBuffer<'ctx>,
        inputs: FusedInputs<'_, 'ctx>,
    ) -> Result<(FusedRow, Box<[f32]>)> {
        self.check()?;
        if self.verification_pool.is_some() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(inputs.prior_history, Role::NextHistory.count(shape_of(self.context)))?;
        // Product allocations first: all of them are chain slots, so any later refusal is freed by the ordinary
        // drain. The candidate history slot is seeded with the canonical prior (the Original updates it in place).
        let slots = self.reserve_fused_slots(Self::reserve_device)?;
        self.seed_fused_history(&slots.next, inputs.prior_history)?;
        let drained = self.drain_fused_row(program, FusedState { resident, next_state }, &inputs, &slots);
        let completion = self.note_err(drained)?;
        // A completed numerical refusal is the same NonFinite as the decomposed chain's full readback validation;
        // neither the candidate state nor the history is returned.
        let (state, history) = completion.into_fetched().map_err(|_| Error::NonFinite)?;
        validate_values(&history, Role::NextHistory.count(shape_of(self.context)))?;
        validate_values(&state, shape_of(self.context).state)?;
        Ok((self.fused_row(slots, history), state))
    }
    fn reserve_fused_slots(
        &mut self,
        mut reserve: impl FnMut(&mut Self, Role) -> Result<DeviceOperand>,
    ) -> Result<FusedSlots> {
        let next = reserve(self, Role::NextHistory)?;
        let h = reserve(self, Role::H)?;
        let gate = reserve(self, Role::Gate)?;
        let beta = reserve(self, Role::Beta)?;
        let y = reserve(self, Role::Normalized)?;
        Ok(FusedSlots { next, h, gate, beta, y })
    }
    // Seed the candidate history slot with the canonical prior (the Original updates it in place).
    fn seed_fused_history(&mut self, next: &DeviceOperand, prior_history: &[f32]) -> Result<()> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(prior_history.len() * 4).map_err(|_| Error::InputAllocation)?;
        for value in prior_history {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let seeded = self
            .buffers
            .get_mut(next.slot)
            .and_then(Option::as_mut)
            .ok_or(Error::IdentityMismatch)?
            .copy_from(&bytes)
            .map_err(driver_error);
        if let Err(primary) = seeded {
            self.note(primary);
            return Err(primary);
        }
        Ok(())
    }
    fn fused_buffers<'a>(&'a self, inputs: &FusedInputs<'_, 'ctx>, slots: &FusedSlots) -> Result<FusedBuffers<'a>> {
        let qkv = self.buffer(inputs.qkv, Role::Qkv)?;
        let z = self.operand_buffer(inputs.z, Role::Z)?;
        let next = self.operand_buffer(&slots.next, Role::NextHistory)?;
        let h = self.operand_buffer(&slots.h, Role::H)?;
        let gate = self.operand_buffer(&slots.gate, Role::Gate)?;
        let beta = self.operand_buffer(&slots.beta, Role::Beta)?;
        let y = self.operand_buffer(&slots.y, Role::Normalized)?;
        Ok(FusedBuffers { qkv, z, next, h, gate, beta, y })
    }
    // The ordered admission shared by the default and the verification row.
    fn admit_fused<'l>(
        prefix: &mut GdnFusedPrefix<'l, 'ctx>,
        resident: Option<&'l DeviceBuffer<'l>>,
        next_state: &'l DeviceBuffer<'l>,
        inputs: &FusedInputs<'l, 'ctx>,
        bufs: &FusedBuffers<'l>,
    ) -> Result<()> {
        prefix.scan_inputs(bufs.qkv, bufs.z).map_err(driver_error)?;
        prefix.seed_state(resident, next_state).map_err(driver_error)?;
        prefix.conv_l2(bufs.next, inputs.conv_weights, bufs.h, inputs.epsilon).map_err(driver_error)?;
        prefix
            .ab(leleka_cuda_driver::GdnAbBuffers {
                mixed: inputs.mixed,
                w_alpha: inputs.w_alpha,
                w_beta: inputs.w_beta,
                dt: inputs.dt,
                ssm_a: inputs.a,
                gate: bufs.gate,
                beta: bufs.beta,
            })
            .map_err(driver_error)?;
        prefix.step_norm(inputs.gamma, bufs.y, inputs.epsilon).map_err(driver_error)?;
        Ok(())
    }
    fn drain_fused_row(
        &self,
        program: &mut GdnFusedT1<'ctx>,
        state: FusedState<'_, 'ctx>,
        inputs: &FusedInputs<'_, 'ctx>,
        slots: &FusedSlots,
    ) -> Result<GdnFusedCompletion> {
        let bufs = self.fused_buffers(inputs, slots)?;
        let mut prefix = program.begin().map_err(driver_error)?;
        let admitted = Self::admit_fused(&mut prefix, state.resident, state.next_state, inputs, &bufs)
            .and_then(|()| prefix.fetch_candidate().map_err(driver_error));
        // The driver's methods latch admission errors; drain every real
        // admitted command so earlier numerics remain primary.
        let _ = admitted;
        prefix.finish().map_err(driver_error)
    }
    fn fused_row(&self, slots: FusedSlots, history: Box<[f32]>) -> FusedRow {
        FusedRow {
            next_history: Product {
                slot: slots.next.slot,
                role: Role::NextHistory,
                epoch: slots.next.epoch.clone(),
                values: history,
            },
            normalized: self.complete(slots.y),
        }
    }
}

// Fixed verification pool admission is private to this genuine fused row.
// Existing queued/default reserve_device remains untouched.
impl<'ctx> Chain<'ctx> {
    fn reserve_fused_verified(&mut self, role: Role) -> Result<DeviceOperand> {
        self.check()?;
        let pool = self.verification_pool.as_ref().ok_or(Error::IdentityMismatch)?;
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        self.fixed_slots.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let fixed = pool.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take(role)?;
        let is_fixed = fixed.is_some();
        let buffer = match fixed {
            Some(buffer) => buffer,
            None => allocate(self.context, role.count(shape_of(self.context)))?,
        };
        let operand = self.track_device(role, buffer);
        if is_fixed {
            self.fixed_slots.push((operand.slot, role));
        }
        Ok(operand)
    }
    fn check_fused_row_inputs(&self, inputs: &FusedInputs<'_, 'ctx>) -> Result<()> {
        self.check()?;
        if self.verification_pool.is_none() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(inputs.prior_history, Role::NextHistory.count(shape_of(self.context)))
    }
    pub(in crate::qwen_forward::gdn) fn run_fused_verification_row(
        &mut self,
        program: &mut GdnFusedT1<'ctx>,
        resident: Option<&DeviceBuffer<'ctx>>,
        next_state: &DeviceBuffer<'ctx>,
        inputs: FusedInputs<'_, 'ctx>,
    ) -> Result<FusedRow> {
        self.check_fused_row_inputs(&inputs)?;
        // Product allocations first: all of them are chain slots, so any later refusal is freed by the ordinary
        // drain. The candidate history slot is seeded with the canonical prior (the Original updates it in place).
        let slots = self.reserve_fused_slots(Self::reserve_fused_verified)?;
        self.seed_fused_history(&slots.next, inputs.prior_history)?;
        let state = FusedState { resident, next_state };
        let drained = self.drain_fused_verification_row(program, state, &inputs, &slots);
        let completion = self.note_err(drained)?;
        if completion.is_some() {
            return Err(Error::NonFinite);
        }
        self.journal_fused_qk(&slots.h)?;
        let count = Role::NextHistory.count(shape_of(self.context));
        let history = download(self.operand_buffer(&slots.next, Role::NextHistory)?, count)?;
        Ok(self.fused_row(slots, history))
    }
    fn drain_fused_verification_row(
        &self,
        program: &mut GdnFusedT1<'ctx>,
        state: FusedState<'_, 'ctx>,
        inputs: &FusedInputs<'_, 'ctx>,
        slots: &FusedSlots,
    ) -> Result<Option<GdnFusedStage>> {
        let bufs = self.fused_buffers(inputs, slots)?;
        let mut prefix = program.begin().map_err(driver_error)?;
        let admitted = Self::admit_fused(&mut prefix, state.resident, state.next_state, inputs, &bufs);
        let _ = admitted;
        prefix.finish_device().map_err(driver_error)
    }
    // Full completed native H already contains the Original normalized Q/K.
    // Copy all actual bytes into the separately owned QK journal slot; do
    // not relabel H or reconstruct a caller-supplied numeric certificate.
    fn journal_fused_qk(&mut self, h: &DeviceOperand) -> Result<()> {
        let h_values = download(self.operand_buffer(h, Role::H)?, Role::H.count(shape_of(self.context)))?;
        let qk = self.reserve_fused_verified(Role::Qk)?;
        let mut qk_bytes = Vec::new();
        qk_bytes.try_reserve_exact(Role::Qk.count(shape_of(self.context)) * 4).map_err(|_| Error::InputAllocation)?;
        for value in &h_values {
            qk_bytes.extend_from_slice(&value.to_le_bytes());
        }
        let copied = self
            .buffers
            .get_mut(qk.slot)
            .and_then(Option::as_mut)
            .ok_or(Error::IdentityMismatch)?
            .copy_from_owned(qk_bytes)
            .map_err(driver_error);
        if let Err(primary) = copied {
            self.note(primary);
            return Err(primary);
        }
        Ok(())
    }
}
