//! The fused T1 row of the step-local chain (STRA-169). Child of the chain module: it needs the private slot,
//! epoch and operand machinery, and adds no new authority. ONE closed driver drain (`GdnFusedT1`) runs the Original
//! default `fused_gdn_conv_l2` + `fused_gdn_ab` + `fused_gdn_step_norm`; every stage output has a complete finite
//! scan; nothing is published unless the whole drain was clean (the pending `y` operand becomes a `DeviceProduct`
//! only then, exactly like `run_row_queue`).
use super::*;
use leleka_cuda_driver::GdnFusedT1;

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
        validate_values(inputs.prior_history, Role::NextHistory.count())?;
        // Product allocations first: all of them are chain slots, so any later refusal is freed by the ordinary
        // drain. The candidate history slot is seeded with the canonical prior (the Original updates it in place).
        let next = self.reserve_device(Role::NextHistory)?;
        let h = self.reserve_device(Role::H)?;
        let gate = self.reserve_device(Role::Gate)?;
        let beta = self.reserve_device(Role::Beta)?;
        let y = self.reserve_device(Role::Normalized)?;
        {
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(inputs.prior_history.len() * 4)
                .map_err(|_| Error::InputAllocation)?;
            for value in inputs.prior_history {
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
        }
        let drained = (|| -> Result<_> {
            let this = &*self;
            let qkv = this.buffer(inputs.qkv, Role::Qkv)?;
            let z = this.operand_buffer(inputs.z, Role::Z)?;
            let next_buffer = this.operand_buffer(&next, Role::NextHistory)?;
            let h_buffer = this.operand_buffer(&h, Role::H)?;
            let gate_buffer = this.operand_buffer(&gate, Role::Gate)?;
            let beta_buffer = this.operand_buffer(&beta, Role::Beta)?;
            let y_buffer = this.operand_buffer(&y, Role::Normalized)?;
            let mut prefix = program.begin().map_err(driver_error)?;
            let admitted = (|| -> Result<()> {
            prefix.scan_inputs(qkv, z).map_err(driver_error)?;
            prefix.seed_state(resident, next_state).map_err(driver_error)?;
            prefix
                .conv_l2(next_buffer, inputs.conv_weights, h_buffer, inputs.epsilon)
                .map_err(driver_error)?;
            prefix
                .ab(
                    inputs.mixed,
                    inputs.w_alpha,
                    inputs.w_beta,
                    inputs.dt,
                    inputs.a,
                    gate_buffer,
                    beta_buffer,
                )
                .map_err(driver_error)?;
            prefix
                .step_norm(inputs.gamma, y_buffer, inputs.epsilon)
                .map_err(driver_error)?;
            prefix.fetch_candidate().map_err(driver_error)?;
            Ok(())
            })();
            // The driver's methods latch admission errors; drain every real
            // admitted command so earlier numerics remain primary.
            let _ = admitted;
            prefix.finish().map_err(driver_error)
        })();
        let completion = match drained {
            Ok(completion) => completion,
            Err(primary) => {
                self.note(primary);
                return Err(primary);
            }
        };
        // A completed numerical refusal is the same NonFinite as the decomposed chain's full readback validation;
        // neither the candidate state nor the history is returned.
        let (state, history) = completion.into_fetched().map_err(|_| Error::NonFinite)?;
        validate_values(&history, Role::NextHistory.count())?;
        validate_values(&state, super::super::STATE_ELEMENTS)?;
        Ok((
            FusedRow {
                next_history: Product {
                    slot: next.slot,
                    role: Role::NextHistory,
                    epoch: next.epoch.clone(),
                    values: history,
                },
                normalized: self.complete(y),
            },
            state,
        ))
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
        let buffer = match fixed { Some(buffer) => buffer, None => allocate(self.context, role.count())? };
        let operand = self.track_device(role, buffer);
        if is_fixed { self.fixed_slots.push((operand.slot, role)); }
        Ok(operand)
    }
    pub(in crate::qwen_forward::gdn) fn run_fused_verification_row(
        &mut self,
        program: &mut GdnFusedT1<'ctx>,
        resident: Option<&DeviceBuffer<'ctx>>,
        next_state: &DeviceBuffer<'ctx>,
        inputs: FusedInputs<'_, 'ctx>,
    ) -> Result<FusedRow> {
        self.check()?;
        if self.verification_pool.is_none() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(inputs.prior_history, Role::NextHistory.count())?;
        // Product allocations first: all of them are chain slots, so any later refusal is freed by the ordinary
        // drain. The candidate history slot is seeded with the canonical prior (the Original updates it in place).
        let next = self.reserve_fused_verified(Role::NextHistory)?;
        let h = self.reserve_fused_verified(Role::H)?;
        let gate = self.reserve_fused_verified(Role::Gate)?;
        let beta = self.reserve_fused_verified(Role::Beta)?;
        let y = self.reserve_fused_verified(Role::Normalized)?;
        {
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(inputs.prior_history.len() * 4)
                .map_err(|_| Error::InputAllocation)?;
            for value in inputs.prior_history {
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
        }
        let drained = (|| -> Result<_> {
            let this = &*self;
            let qkv = this.buffer(inputs.qkv, Role::Qkv)?;
            let z = this.operand_buffer(inputs.z, Role::Z)?;
            let next_buffer = this.operand_buffer(&next, Role::NextHistory)?;
            let h_buffer = this.operand_buffer(&h, Role::H)?;
            let gate_buffer = this.operand_buffer(&gate, Role::Gate)?;
            let beta_buffer = this.operand_buffer(&beta, Role::Beta)?;
            let y_buffer = this.operand_buffer(&y, Role::Normalized)?;
            let mut prefix = program.begin().map_err(driver_error)?;
            let admitted = (|| -> Result<()> {
            prefix.scan_inputs(qkv, z).map_err(driver_error)?;
            prefix.seed_state(resident, next_state).map_err(driver_error)?;
            prefix
                .conv_l2(next_buffer, inputs.conv_weights, h_buffer, inputs.epsilon)
                .map_err(driver_error)?;
            prefix
                .ab(
                    inputs.mixed,
                    inputs.w_alpha,
                    inputs.w_beta,
                    inputs.dt,
                    inputs.a,
                    gate_buffer,
                    beta_buffer,
                )
                .map_err(driver_error)?;
            prefix
                .step_norm(inputs.gamma, y_buffer, inputs.epsilon)
                .map_err(driver_error)?;
            Ok(())
            })();
            let _ = admitted;
            prefix.finish_device().map_err(driver_error)
        })();
        let completion = match drained {
            Ok(completion) => completion,
            Err(primary) => {
                self.note(primary);
                return Err(primary);
            }
        };
        if completion.is_some() { return Err(Error::NonFinite); }
        // Full completed native H already contains the Original normalized Q/K.
        // Copy all actual bytes into the separately owned QK journal slot; do
        // not relabel H or reconstruct a caller-supplied numeric certificate.
        let h_values = download(self.operand_buffer(&h, Role::H)?, Role::H.count())?;
        let qk = self.reserve_fused_verified(Role::Qk)?;
        let mut qk_bytes = Vec::new();
        qk_bytes.try_reserve_exact(Role::Qk.count() * 4).map_err(|_| Error::InputAllocation)?;
        for value in &h_values { qk_bytes.extend_from_slice(&value.to_le_bytes()); }
        let copied = self.buffers.get_mut(qk.slot).and_then(Option::as_mut)
            .ok_or(Error::IdentityMismatch)?.copy_from_owned(qk_bytes).map_err(driver_error);
        if let Err(primary) = copied { self.note(primary); return Err(primary); }
        let history = download(self.operand_buffer(&next, Role::NextHistory)?, Role::NextHistory.count())?;
        Ok(FusedRow {
            next_history: Product { slot: next.slot, role: Role::NextHistory,
                epoch: next.epoch.clone(), values: history },
            normalized: self.complete(y),
        })
    }
}
