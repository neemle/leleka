//! Launch plumbing of the GDN journal: admits and submits window commands and launches on the capture stream, loads
//! window assets, and records the graph inputs, profile stamps and the group doorbell.

use super::{
    Arg, Command, Context, DeviceBuffer, Error, Module, OriginalCapture, OriginalVerifyGdnJournal, Rc, Result, chain,
    check_commands, command, handle, kernels, poison, profile, transport,
};

impl<'ctx> OriginalVerifyGdnJournal<'ctx> {
    /// The device history image the window rows advance (and the commit graph sets from `hist_snap`): the one buffer
    /// all aggregates share.
    pub(crate) fn ple_buffer(&self) -> Option<&DeviceBuffer<'ctx>> {
        self.ple.as_deref()
    }
    pub(crate) fn submit(&self, capture: &mut OriginalCapture<'_, 'ctx>, commands: Vec<Command>) -> Result<()> {
        capture.validate_context(self.physical.context)?;
        let stream = capture.stream_handle(self.physical.context)?;
        let module = self.physical.module.as_ref().ok_or(Error::ContextPoisoned)?;
        self.submit_with(module, stream, commands)
    }
    pub(crate) fn submit_qsa(&self, capture: &mut OriginalCapture<'_, 'ctx>, commands: Vec<Command>) -> Result<()> {
        capture.validate_context(self.physical.context)?;
        let stream = capture.stream_handle(self.physical.context)?;
        let module = self.physical.qsa_module.as_ref().ok_or(Error::ContextPoisoned)?;
        self.submit_with(module, stream, commands)
    }
    /// Admits the commands against `module`, retains them (the graph keeps their ABI alive) and launches them in order.
    fn submit_with(&self, module: &Module, stream: usize, commands: Vec<Command>) -> Result<()> {
        for c in &commands {
            module.admit(c)?;
        }
        let (mut retained, first) = self.retain_commands(commands)?;
        for c in &mut retained[first..] {
            self.launch_checked(module, stream, c)?;
        }
        Ok(())
    }
    /// Appends `commands` to the retained list; returns it with the index of the first new command.
    fn retain_commands(&self, commands: Vec<Command>) -> Result<(std::cell::RefMut<'_, Vec<Command>>, usize)> {
        let mut retained = self.commands.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        retained.try_reserve_exact(commands.len()).map_err(|_| Error::HostAllocation)?;
        let first = retained.len();
        retained.extend(commands);
        check_commands(&retained)?;
        Ok((retained, first))
    }
    /// A transport failure of a launch poisons the context.
    fn launch_checked(&self, module: &Module, stream: usize, command: &mut Command) -> Result<()> {
        if let Err(e) = module.launch(stream, command) {
            if transport(&e) {
                self.physical.failed.set(true);
                poison(self.physical.context)
            }
            return Err(e);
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
        let commands = launch_commands(&launches)?;
        let modules = self.physical.window.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        admit_window_launches(&modules, &launches, &commands)?;
        let (mut retained, first) = self.retain_commands(commands)?;
        self.launch_retained(&modules, stream, &launches, &mut retained[first..])
    }
    fn launch_retained(
        &self,
        modules: &[(&'static str, Rc<Module>, Vec<&'static str>)],
        stream: usize,
        launches: &[kernels::Launch],
        retained: &mut [Command],
    ) -> Result<()> {
        for (l, c) in launches.iter().zip(retained.iter_mut()) {
            self.launch_checked(window_module(modules, l)?, stream, c)?;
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
        let mut commands = self.mapped_input_copies(t)?;
        if self.ple.is_some() {
            commands.push(self.ple_input_copy(t)?);
        }
        self.submit(capture, commands)
    }
    fn mapped_input_copies(&self, t: usize) -> Result<Vec<Command>> {
        let g = self.geometry();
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
        Ok(commands)
    }
    fn ple_input_copy(&self, t: usize) -> Result<Command> {
        let words = t * self.geometry().n;
        command(
            "verify_copy_from_mapped_kernel",
            [(words / 4).div_ceil(256).min(64) as u32, 1, 1],
            [256, 1, 1],
            vec![
                Arg::Address(self.physical.span("ple", 0, words * 4)?),
                Arg::Address(self.physical.mapped_address(4, 0, words * 4)?),
                Arg::I64((words / 4) as i64),
            ],
        )
    }
    /// Literal `gpu_stamp(prof_, l*33+i, cs)` of `STRATA_VERIFY_PROFILE`; recorded for group 0 only
    /// and a no-op when the profile is off, so the captured graph is Original's either way.
    pub fn capture_stamp(&self, capture: &mut OriginalCapture<'_, 'ctx>, layer: usize, stage: usize) -> Result<()> {
        let Some(b) = self.physical.prof.as_ref() else { return Ok(()) };
        let layers = self.physical.layout.geometry.layers;
        if layer > layers || stage >= profile::PROFILE_STAMPS_PER_LAYER || (layer == layers && stage > 1) {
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
        if chain::flags().glue {
            return self.submit_launches(capture, vec![self.doorbell_glue_launch(begin, end)?]);
        }
        self.submit(capture, vec![self.doorbell_command(begin, end)?])
    }
    fn doorbell_glue_launch(&self, begin: usize, end: usize) -> Result<kernels::Launch> {
        let g = self.geometry();
        let n = end - begin;
        let a = |name: &str, off: usize, bytes: usize| self.physical.span(name, off, bytes);
        kernels::Launch::new(
            &chain::CHAIN,
            chain::E_DOORBELL,
            kernels::LaunchExtent::new([1, 1, 1], [1024, 1, 1], 0),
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
        )
    }
    fn doorbell_command(&self, begin: usize, end: usize) -> Result<Command> {
        let g = self.geometry();
        let n = end - begin;
        command(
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
        )
    }
}

/// The commands of window launches, in order.
fn launch_commands(launches: &[kernels::Launch]) -> Result<Vec<Command>> {
    let mut commands = Vec::new();
    commands.try_reserve_exact(launches.len()).map_err(|_| Error::HostAllocation)?;
    for l in launches {
        commands.push(l.command()?)
    }
    Ok(commands)
}

/// The loaded window module of a launch's asset.
fn admit_window_launches(
    modules: &[(&'static str, Rc<Module>, Vec<&'static str>)],
    launches: &[kernels::Launch],
    commands: &[Command],
) -> Result<()> {
    for (l, c) in launches.iter().zip(commands) {
        window_module(modules, l)?.admit(c)?
    }
    Ok(())
}
fn window_module<'a>(
    modules: &'a [(&'static str, Rc<Module>, Vec<&'static str>)],
    launch: &kernels::Launch,
) -> Result<&'a Module> {
    modules
        .iter()
        .find(|(n, _, _)| *n == launch.asset.key())
        .map(|m| &*m.1)
        .ok_or(Error::InvalidDriverValue(launch.asset.unsealed))
}
