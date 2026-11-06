//! Moved out of the parent module by STRA-338: impl OriginalMtpFullForward (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpFullForward<'ctx> {
    // Called ONLY at scalar capture preparation, immediately after the genuine
    // prefix plan builder has emitted its real current step append commands.
    pub(in super::super::super) fn program(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        prefix: Vec<ScalarCommand>,
        policy: &OriginalMtpFullPolicy,
        native_embedding: Option<OriginalMtpNativeGather<'ctx>>,
        step_row: usize,
    ) -> Result<OriginalMtpForwardProgram<'ctx>> {
        self.program_reject_aliases(scalar, ring)?;
        let p = ForwardPrefix {
            scalar,
            ring,
            step: self.inner.address(31)? + (step_row * 16) as u64,
            pos: self.inner.address(32)? + (step_row * 96) as u64,
            q: scalar.address(15, 8 * 80 * 36)?,
            r: scalar.address(1, 40960)?,
            mixed: scalar.address(11, 10240)?,
            inj: scalar.address(10, 16)?,
        };
        let commands = self.plan(&p, policy)?;
        let modules = Self::program_modules(scalar)?;
        let window = abi::Arguments::new(vec![
            abi::Arg::U64(p.step),
            abi::Arg::I32(32768),
            abi::Arg::U64(self.inner.attention(ring)?.3),
            abi::Arg::I64(32768),
        ])?;
        let coupled_stage = self.program_coupled_stage(policy)?;
        Ok(OriginalMtpForwardProgram {
            context: scalar.context,
            prefix_modules: modules,
            prefix_scratch: Rc::clone(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_status: Rc::clone(scalar.status.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_records: Rc::clone(scalar.records.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_mapped: Rc::clone(&scalar.mapped),
            ring: ring.retain_physical_resources()?,
            tail: Rc::clone(&self.inner),
            prefix,
            tail_commands: commands,
            split: Box::new(full_abi::Copy2D::q_split(self.inner.address(0)?, self.inner.address(1)?)),
            window,
            tail_reset: Arguments::new(vec![Arg::U64(self.inner.address(27)?), Arg::I32(TAIL_FLAGS as i32)])?,
            native_embedding,
            coupled_stage,
            residual_offset: scalar.layout.offsets[1],
            input_address: scalar.address(0, 40960)?,
            token_address: scalar.address(12, 4)?,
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
        validate_scalar_prefix(scalar)?;
        ring.validate_context(self.inner.context)?;
        self.validate_context(scalar.context)?;
        let scratch = self.inner.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        ring.reject_state_alias(scratch)?;
        let sh = scratch.handle.ok_or(Error::ContextPoisoned)?;
        for b in self.program_buffers(scalar)? {
            if sh.overlaps(scratch.bytes, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                let genuine_shared = self.inner.shares_original(scalar)
                    && Rc::ptr_eq(b, scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?);
                if !genuine_shared {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self.inner.original_layout.is_some() && !self.inner.shares_original(scalar) {
            return Err(Error::InvalidQwenShape);
        }
        for extra in self.inner.extras.iter().flatten() {
            self.program_reject_extra_alias(scalar, ring, extra)?;
        }
        for b in ring.buffers()?.iter().flatten() {
            if sh.overlaps(scratch.bytes, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                return Err(Error::OutputAliasesInput);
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
        for b in ring.buffers()?.iter().flatten() {
            if h.overlaps(extra.bytes, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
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
