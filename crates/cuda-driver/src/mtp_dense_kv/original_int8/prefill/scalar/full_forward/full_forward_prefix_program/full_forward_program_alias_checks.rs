//! Builds the OriginalMtpForwardProgram of one draft step (prefix, tail commands, addresses, owners) and refuses any
//! device buffer of the full-forward scratch that aliases a weight, scalar or ring buffer it must not overlap.

use super::super::POS_ROW_BYTES;
use super::super::mtp_original_check_batch_program::{CheckBatchModules, merge_prefix, merge_tail};
use super::{
    Arg, Arguments, BufferHandle, Context, DeviceBuffer, Error, F, FA, ForwardPrefix, FullCommand, Module,
    MtpOriginalInt8, OriginalMtpForwardProgram, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpScalarPrefill, PrefixOwners, Rc, Result, ScalarAddrs, ScalarCommand, ScalarPrefixPlan, TAIL_FLAGS,
    TailArgs, abi, full_abi, validate_scalar_prefix,
};

impl<'ctx> OriginalMtpFullForward<'ctx> {
    // Called ONLY at scalar capture preparation, immediately after the genuine
    // prefix plan builder has emitted its real current step append commands.
    pub(in super::super::super) fn program(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        plan: ScalarPrefixPlan<'ctx>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpForwardProgram<'ctx>> {
        let ScalarPrefixPlan { commands: prefix, native_embedding, step_row } = plan;
        self.program_reject_aliases(scalar, ring)?;
        let p = self.program_prefix(scalar, ring, step_row)?;
        let (prefix, commands, check_batch) = self.program_commands(scalar.context, &p, (prefix, policy))?;
        let window = self.program_window(&p, ring)?;
        let coupled_stage = self.program_coupled_stage(policy)?;
        Ok(OriginalMtpForwardProgram {
            context: scalar.context,
            owners: Self::program_owners(scalar)?,
            ring: ring.retain_physical_resources()?,
            tail: Rc::clone(&self.inner),
            prefix,
            tail_commands: commands,
            args: self.program_tail_args(window)?,
            native_embedding,
            coupled_stage,
            addrs: Self::program_addrs(scalar)?,
            accumulate_flags: false,
            check_batch,
        })
    }

    /// The tail commands of the step, and with `LELEKA_DRAFT_CHECK_MERGE` the adjacent checks of the scalar prefix and
    /// of the tail launched as batches, with the module that launches them. Without it the lists are as planned.
    fn program_commands(
        &self,
        context: &'ctx Context<'ctx>,
        p: &ForwardPrefix<'_, 'ctx>,
        (prefix, policy): (Vec<ScalarCommand>, &OriginalMtpFullPolicy),
    ) -> Result<(Vec<ScalarCommand>, Vec<FullCommand>, Option<CheckBatchModules>)> {
        let tail = self.plan(p, policy)?;
        if !policy.check_merge {
            return Ok((prefix, tail, None));
        }
        let batch = CheckBatchModules::load(context)?;
        Ok((merge_prefix(prefix)?, merge_tail(tail)?, Some(batch)))
    }

    fn program_addrs(scalar: &OriginalMtpScalarPrefill<'ctx>) -> Result<ScalarAddrs> {
        Ok(ScalarAddrs {
            residual_offset: scalar.layout.offsets[1],
            input: scalar.address(0, 4 * scalar.shape.hc_width())?,
            token: scalar.address(12, 4)?,
        })
    }

    fn program_prefix<'a>(
        &self,
        scalar: &'a OriginalMtpScalarPrefill<'ctx>,
        ring: &'a MtpOriginalInt8<'ctx>,
        step_row: usize,
    ) -> Result<ForwardPrefix<'a, 'ctx>> {
        let shape = &scalar.shape;
        Ok(ForwardPrefix {
            scalar,
            ring,
            step: self.inner.address(31)? + (step_row * 16) as u64,
            pos: self.inner.address(32)? + (step_row * POS_ROW_BYTES) as u64,
            q: scalar.address(15, 8 * (shape.n / 32) * 36)?,
            r: scalar.address(1, 4 * shape.hc_width())?,
            mixed: scalar.address(11, 4 * shape.n)?,
            inj: scalar.address(10, 4 * shape.hc)?,
        })
    }

    fn program_window(&self, p: &ForwardPrefix<'_, 'ctx>, ring: &MtpOriginalInt8<'ctx>) -> Result<abi::Arguments> {
        abi::Arguments::new(vec![
            abi::Arg::U64(p.step),
            abi::Arg::I32(32768),
            abi::Arg::U64(self.inner.attention(ring)?.3),
            abi::Arg::I64(32768),
        ])
    }

    /// The retained scalar prefix modules and buffers.
    fn program_owners(scalar: &OriginalMtpScalarPrefill<'ctx>) -> Result<PrefixOwners<'ctx>> {
        Ok(PrefixOwners {
            modules: Self::program_modules(scalar)?,
            scratch: Rc::clone(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?),
            status: Rc::clone(scalar.status.as_ref().ok_or(Error::ContextPoisoned)?),
            records: Rc::clone(scalar.records.as_ref().ok_or(Error::ContextPoisoned)?),
            mapped: Rc::clone(&scalar.mapped),
        })
    }

    fn program_tail_args(&self, window: abi::Arguments) -> Result<TailArgs> {
        Ok(TailArgs {
            split: Box::new(full_abi::Copy2D::q_split(
                self.inner.address(0)?,
                self.inner.address(1)?,
                &self.inner.shape,
            )),
            window,
            reset: Arguments::new(vec![Arg::U64(self.inner.address(27)?), Arg::I32(TAIL_FLAGS as i32)])?,
        })
    }
    /// Every buffer the full-forward scratch must not alias: all prefix and tail weights, the expert bank, the head
    /// and the scalar scratch, status and records.
    fn program_buffers<'a>(
        &'a self,
        scalar: &'a OriginalMtpScalarPrefill<'ctx>,
    ) -> Result<impl Iterator<Item = &'a Rc<DeviceBuffer<'ctx>>> + 'a> {
        Ok(self
            .inner
            .weights
            .prefix
            .roles
            .iter()
            .chain(self.inner.weights.roles.iter())
            .chain([&self.inner.weights.experts, &self.inner.weights.head])
            .chain([
                scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                scalar.status.as_ref().ok_or(Error::ContextPoisoned)?,
                scalar.records.as_ref().ok_or(Error::ContextPoisoned)?,
            ]))
    }

    /// The tail scratch, the extra banks and the ring state may overlap nothing but the genuinely shared scalar
    /// scratch.
    fn program_reject_aliases(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
    ) -> Result<()> {
        let (scratch, sh) = self.program_validate(scalar, ring)?;
        self.program_reject_scratch_overlap(scalar, scratch, sh)?;
        if self.inner.original_layout.is_some() && !self.inner.shares_original(scalar) {
            return Err(Error::InvalidQwenShape);
        }
        for extra in self.inner.extras.iter().flatten() {
            self.program_reject_extra_alias(scalar, ring, extra)?;
        }
        Self::prefix_reject_ring_overlap(ring, sh, scratch.bytes)
    }

    /// Context checks; returns the tail scratch and its handle.
    fn program_validate(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
    ) -> Result<(&Rc<DeviceBuffer<'ctx>>, BufferHandle)> {
        validate_scalar_prefix(scalar)?;
        ring.validate_context(self.inner.context)?;
        self.validate_context(scalar.context)?;
        let scratch = self.inner.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        ring.reject_state_alias(scratch)?;
        let sh = scratch.handle.ok_or(Error::ContextPoisoned)?;
        Ok((scratch, sh))
    }

    /// The tail scratch overlaps a weight or scalar buffer only when that buffer is the genuinely shared scalar
    /// scratch.
    fn program_reject_scratch_overlap(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        scratch: &DeviceBuffer<'ctx>,
        sh: BufferHandle,
    ) -> Result<()> {
        for b in self.program_buffers(scalar)? {
            if sh.overlaps(scratch.bytes, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                let genuine_shared = self.inner.shares_original(scalar)
                    && Rc::ptr_eq(b, scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?);
                if !genuine_shared {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }

    fn program_reject_extra_alias(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        extra: &DeviceBuffer<'ctx>,
    ) -> Result<()> {
        ring.reject_state_alias(extra)?;
        let h = extra.handle.ok_or(Error::ContextPoisoned)?;
        for b in self.program_buffers(scalar)? {
            ring.reject_state_alias(b)?;
            if h.overlaps(extra.bytes, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Self::prefix_reject_ring_overlap(ring, h, extra.bytes)
    }

    /// The six scalar-prefix modules the program retains.
    fn program_modules(scalar: &OriginalMtpScalarPrefill<'ctx>) -> Result<[Rc<Module>; 6]> {
        let mut modules = Vec::new();
        modules.try_reserve_exact(6).map_err(|_| Error::HostAllocation)?;
        for m in &scalar.modules {
            modules.push(Rc::clone(m.as_ref().ok_or(Error::ContextPoisoned)?));
        }
        modules.try_into().map_err(|_| Error::InvalidSize)
    }

    /// The staging arguments of a coupled draft whose sampler runs at step 0.
    fn program_coupled_stage(&self, policy: &OriginalMtpFullPolicy) -> Result<Option<FA>> {
        if policy.coupled_j != Some(0) {
            return Ok(None);
        }
        let base = self.inner.max_t * 236 + 384;
        Ok(Some(FA::new(vec![
            F::U64(self.inner.mapped_address(base, 64)?),
            F::U64(self.inner.mapped_address(base + 64, 4096 * 4)?),
            F::U64(self.inner.address(28)?),
            F::U64(self.inner.address(29)?),
            F::I32(4096),
        ])?))
    }
}
