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
        validate_scalar_prefix(scalar)?;
        ring.validate_context(self.inner.context)?;
        self.validate_context(scalar.context)?;
        let scratch = self.inner.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        ring.reject_state_alias(scratch)?;
        let sh = scratch.handle.ok_or(Error::ContextPoisoned)?;
        for b in self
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
            ])
        {
            if sh.overlaps(
                scratch.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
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
            ring.reject_state_alias(extra)?;
            let h = extra.handle.ok_or(Error::ContextPoisoned)?;
            for b in self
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
                ])
            {
                ring.reject_state_alias(b)?;
                if h.overlaps(
                    extra.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for b in ring.buffers()?.iter().flatten() {
                if h.overlaps(
                    extra.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        for b in ring.buffers()?.iter().flatten() {
            if sh.overlaps(
                scratch.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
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
        let mut modules = Vec::new();
        modules
            .try_reserve_exact(6)
            .map_err(|_| Error::HostAllocation)?;
        for m in &scalar.modules {
            modules.push(Rc::clone(m.as_ref().ok_or(Error::ContextPoisoned)?));
        }
        let window = abi::Arguments::new(vec![
            abi::Arg::U64(p.step),
            abi::Arg::I32(32768),
            abi::Arg::U64(self.inner.attention(ring)?.3),
            abi::Arg::I64(32768),
        ])?;
        let coupled_stage = if policy.coupled_j == Some(0) {
            let base = self.inner.max_t * 236 + 384;
            Some(FA::new(vec![
                F::U64(self.inner.mapped_address(base, 64)?),
                F::U64(self.inner.mapped_address(base + 64, 4096 * 4)?),
                F::U64(self.inner.address(28)?),
                F::U64(self.inner.address(29)?),
                F::I32(4096),
            ])?)
        } else {
            None
        };
        Ok(OriginalMtpForwardProgram {
            context: scalar.context,
            prefix_modules: modules.try_into().map_err(|_| Error::InvalidSize)?,
            prefix_scratch: Rc::clone(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_status: Rc::clone(scalar.status.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_records: Rc::clone(scalar.records.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_mapped: Rc::clone(&scalar.mapped),
            ring: ring.retain_physical_resources()?,
            tail: Rc::clone(&self.inner),
            prefix,
            tail_commands: commands,
            split: Box::new(full_abi::Copy2D::q_split(
                self.inner.address(0)?,
                self.inner.address(1)?,
            )),
            window,
            tail_reset: Arguments::new(vec![
                Arg::U64(self.inner.address(27)?),
                Arg::I32(TAIL_FLAGS as i32),
            ])?,
            native_embedding,
            coupled_stage,
            residual_offset: scalar.layout.offsets[1],
            input_address: scalar.address(0, 40960)?,
            token_address: scalar.address(12, 4)?,
        })
    }
}
