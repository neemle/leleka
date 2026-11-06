//! Moved out of the parent module by STRA-338: impl OriginalVerifyGdnJournal.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalVerifyGdnJournal<'_, 'ctx> {
    /// The device history image the window rows advance (and the commit graph sets from `hist_snap`): the one buffer all aggregates share.
    pub(crate) fn ple_buffer(&self) -> Option<&DeviceBuffer<'ctx>> {
        self.ple
    }
    pub(crate) fn submit(&self, capture: &mut OriginalCapture<'_, 'ctx>, commands: Vec<Command>) -> Result<()> {
        capture.validate_context(self.physical.context)?;
        let stream = capture.stream_handle(self.physical.context)?;
        let module = self.physical.module.as_ref().ok_or(Error::ContextPoisoned)?;
        for c in &commands {
            module.admit(c)?
        }
        let mut retained = self.commands.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        retained.try_reserve_exact(commands.len()).map_err(|_| Error::HostAllocation)?;
        let first = retained.len();
        retained.extend(commands);
        check_commands(&retained)?;
        for c in &mut retained[first..] {
            if let Err(e) = module.launch(stream, c) {
                if transport(&e) {
                    self.physical.failed.set(true);
                    poison(self.physical.context)
                }
                return Err(e);
            }
        }
        Ok(())
    }
    pub(crate) fn submit_qsa(&self, capture: &mut OriginalCapture<'_, 'ctx>, commands: Vec<Command>) -> Result<()> {
        capture.validate_context(self.physical.context)?;
        let stream = capture.stream_handle(self.physical.context)?;
        let module = self.physical.qsa_module.as_ref().ok_or(Error::ContextPoisoned)?;
        for c in &commands {
            module.admit(c)?;
        }
        let mut retained = self.commands.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        retained.try_reserve_exact(commands.len()).map_err(|_| Error::HostAllocation)?;
        let first = retained.len();
        retained.extend(commands);
        check_commands(&retained)?;
        for c in &mut retained[first..] {
            if let Err(error) = module.launch(stream, c) {
                if transport(&error) {
                    self.physical.failed.set(true);
                    poison(self.physical.context)
                }
                return Err(error);
            }
        }
        Ok(())
    }
    /// Pre-capture: load the sealed PTX assets the window producers will launch from.
    pub(crate) fn ensure_window_assets(&self, specs: &[&'static kernels::AssetSpec]) -> Result<()> {
        self.physical.ensure_window_assets(specs)
    }
    pub(crate) fn configure_window_shared(
        &self,
        attrs: &[(&'static kernels::AssetSpec, &'static str, usize)],
    ) -> Result<()> {
        self.physical.configure_window_shared(attrs)
    }
    pub(crate) fn window_device_attribute(&self, attribute: i32) -> Result<i32> {
        self.physical.window_device_attribute(attribute)
    }
    /// Launch window kernels (any loaded sealed asset) on the capture stream, in order.
    pub(crate) fn submit_launches(
        &self,
        capture: &mut OriginalCapture<'_, 'ctx>,
        launches: Vec<kernels::Launch>,
    ) -> Result<()> {
        capture.validate_context(self.physical.context)?;
        let stream = capture.stream_handle(self.physical.context)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(launches.len()).map_err(|_| Error::HostAllocation)?;
        for l in &launches {
            commands.push(l.command()?)
        }
        let modules = self.physical.window.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        for (l, c) in launches.iter().zip(&commands) {
            let m = modules
                .iter()
                .find(|(n, _, _)| *n == l.asset.key())
                .ok_or(Error::InvalidDriverValue(l.asset.unsealed))?;
            m.1.admit(c)?
        }
        let mut retained = self.commands.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        retained.try_reserve_exact(commands.len()).map_err(|_| Error::HostAllocation)?;
        let first = retained.len();
        retained.extend(commands);
        check_commands(&retained)?;
        for (i, c) in retained[first..].iter_mut().enumerate() {
            let m = modules
                .iter()
                .find(|(n, _, _)| *n == launches[i].asset.key())
                .ok_or(Error::InvalidDriverValue(launches[i].asset.unsealed))?;
            if let Err(e) = m.1.launch(stream, c) {
                if transport(&e) {
                    self.physical.failed.set(true);
                    poison(self.physical.context)
                }
                return Err(e);
            }
        }
        Ok(())
    }
    pub(crate) fn context(&self) -> &'ctx Context<'ctx> {
        self.physical.context
    }
    pub(crate) fn address(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        self.physical.span(name, offset, bytes)
    }
    /// Literal mapped token/step/position copies at the start of each T graph.
    pub fn capture_inputs(&self, capture: &mut OriginalCapture<'_, 'ctx>, t: usize) -> Result<()> {
        let g = self.geometry();
        if !(1..=g.max_t).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let mut commands = Vec::new();
        commands.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
        for (name, slot, count) in
            [("tok", 0, t), ("step", 1, t * 4), ("pos", 2, g.max_t * (g.heads + g.kv_heads + g.index_heads))]
        {
            commands.push(command(
                "verify_copy_i32_from_mapped_kernel",
                [1, 1, 1],
                [128, 1, 1],
                vec![
                    Arg::Address(self.physical.span(name, 0, count * 4)?),
                    Arg::Address(self.physical.mapped_address(slot, 0, count * 4)?),
                    Arg::I32(count as i32),
                ],
            )?);
        }
        if self.ple.is_some() {
            let words = t * g.n;
            commands.push(command(
                "verify_copy_from_mapped_kernel",
                [(words / 4).div_ceil(256).min(64) as u32, 1, 1],
                [256, 1, 1],
                vec![
                    Arg::Address(self.physical.span("ple", 0, words * 4)?),
                    Arg::Address(self.physical.mapped_address(4, 0, words * 4)?),
                    Arg::I64((words / 4) as i64),
                ],
            )?);
        }
        self.submit(capture, commands)
    }
    /// Literal `gpu_stamp(prof_, l*33+i, cs)` of `STRATA_VERIFY_PROFILE`; recorded for group 0 only
    /// and a no-op when the profile is off, so the captured graph is Original's either way.
    pub fn capture_stamp(&self, capture: &mut OriginalCapture<'_, 'ctx>, layer: usize, stage: usize) -> Result<()> {
        let Some(b) = self.physical.prof.as_ref() else { return Ok(()) };
        if layer > 48 || stage >= profile::PROFILE_STAMPS_PER_LAYER || (layer == 48 && stage > 1) {
            return Err(Error::InvalidQwenShape);
        }
        let slot = profile::profile_stamp_slot(layer, stage);
        self.submit(
            capture,
            vec![command(
                "verify_gpu_stamp_kernel",
                [1, 1, 1],
                [1, 1, 1],
                vec![Arg::Address(handle(b)?.qwen_address()), Arg::I32(slot as i32)],
            )?],
        )
    }
    /// Real group doorbell after the original router. The host may borrow only
    /// this completed group's mapped rows, while the captured GPU waits for M/A/B.
    pub fn capture_doorbell(&self, capture: &mut OriginalCapture<'_, 'ctx>, begin: usize, end: usize) -> Result<()> {
        let g = self.geometry();
        if begin >= end || end > g.max_t {
            return Err(Error::InvalidQwenShape);
        }
        let n = end - begin;
        if chain::flags().glue {
            let a = |name: &str, off: usize, bytes: usize| self.physical.span(name, off, bytes);
            return self.submit_launches(
                capture,
                vec![kernels::Launch::new(
                    &chain::CHAIN,
                    chain::E_DOORBELL,
                    [1, 1, 1],
                    [1024, 1, 1],
                    0,
                    vec![
                        kernels::A::P(a("mixed", begin * g.n * 4, n * g.n * 4)?),
                        kernels::A::P(a("ids", begin * g.k * 4, n * g.k * 4)?),
                        kernels::A::P(a("w", begin * g.k * 4, n * g.k * 4)?),
                        kernels::A::I32((n * g.n) as i32),
                        kernels::A::I32((n * g.k) as i32),
                        kernels::A::P(self.physical.mapped_address(6, begin * g.n * 4, n * g.n * 4)?),
                        kernels::A::P(self.physical.mapped_address(7, begin * g.k * 4, n * g.k * 4)?),
                        kernels::A::P(self.physical.mapped_address(8, begin * g.k * 4, n * g.k * 4)?),
                        kernels::A::P(self.physical.mapped_address(9, 0, 4)?),
                    ],
                )?],
            );
        }
        self.submit(
            capture,
            vec![command(
                "verify_doorbell_publish_kernel",
                [1, 1, 1],
                [1024, 1, 1],
                vec![
                    Arg::Address(self.physical.span("mixed", begin * g.n * 4, n * g.n * 4)?),
                    Arg::Address(self.physical.span("ids", begin * g.k * 4, n * g.k * 4)?),
                    Arg::Address(self.physical.span("w", begin * g.k * 4, n * g.k * 4)?),
                    Arg::I32((n * g.n) as i32),
                    Arg::I32((n * g.k) as i32),
                    Arg::Address(self.physical.mapped_address(6, begin * g.n * 4, n * g.n * 4)?),
                    Arg::Address(self.physical.mapped_address(7, begin * g.k * 4, n * g.k * 4)?),
                    Arg::Address(self.physical.mapped_address(8, begin * g.k * 4, n * g.k * 4)?),
                    Arg::Address(self.physical.mapped_address(9, 0, 4)?),
                ],
            )?],
        )
    }
}
