//! Moved out of the parent module by STRA-338: impl MmqExperiment.

#[allow(unused_imports)]
use super::*;

impl<'ctx> MmqExperiment<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let mut owner = Self {
            context,
            modules: [None, None, None, None, None],
            functions: None,
            fixups: None,
            quantizer: None,
            sms: 0,
            original_modules: [None, None],
            original_functions: None,
            original_fixups: None,
        };
        let guard = context.enter()?;
        crate::arch_ptx::latch_stream_k_policy();
        let result = owner.load_native();
        let result = combine(result, guard.finish());
        if let Err(error) = result {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }

    /// Capabilities, the five modules, the native tile functions and fixups, and the activation quantizer.
    fn load_native(&mut self) -> Result<()> {
        let api = &self.context.driver.api;
        self.sms = api.mmq_capabilities()?;
        for kind in 0..5 {
            self.modules[kind as usize] = Some(api.load_mmq(kind)?);
        }
        let (functions, fixups) = self.native_tables()?;
        self.functions = Some(functions);
        self.fixups = Some(fixups);
        self.quantizer = Some(api.mmq_function(self.modules[1].ok_or(Error::ContextPoisoned)?, None, false)?);
        Ok(())
    }

    /// The projection and fixup function of every (format, tile) of the four native formats.
    fn native_tables(&self) -> Result<(TileFunctions, TileFunctions)> {
        let mut fixups = Vec::new();
        fixups.try_reserve_exact(28).map_err(|_| Error::HostAllocation)?;
        let mut functions = Vec::new();
        functions.try_reserve_exact(28).map_err(|_| Error::HostAllocation)?;
        for format in [MmqFormat::Iq3XxsGateUp, MmqFormat::Iq2SGateUp, MmqFormat::Iq4NlDown, MmqFormat::Q2Down] {
            for tile in Tile::ALL {
                let (f, fixup) = self.native_tile(format, tile)?;
                functions.push(f);
                fixups.push(fixup);
            }
        }
        let functions: [ffi::FunctionHandle; 28] = functions.try_into().map_err(|_| Error::InvalidProjectionShape)?;
        let fixups: [ffi::FunctionHandle; 28] = fixups.try_into().map_err(|_| Error::InvalidProjectionShape)?;
        Ok((
            std::array::from_fn(|f| std::array::from_fn(|j| functions[f * 7 + j])),
            std::array::from_fn(|f| std::array::from_fn(|j| fixups[f * 7 + j])),
        ))
    }

    /// One tile's projection function (with its shared-memory size set) and fixup function.
    fn native_tile(&self, format: MmqFormat, tile: Tile) -> Result<(ffi::FunctionHandle, ffi::FunctionHandle)> {
        let api = &self.context.driver.api;
        let module = if tile == Tile::J64 { 0 } else { 3 };
        let fixup_module = if tile == Tile::J64 { 2 } else { 4 };
        let f = api.mmq_function(self.modules[module].ok_or(Error::ContextPoisoned)?, Some((format, tile)), false)?;
        let mut l = format.layout(1)?;
        l.tile = tile;
        let j = tile.width();
        let stride = if format == MmqFormat::Iq2SGateUp { 84 } else { 76 };
        l.shared = 128 * stride * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024;
        api.mmq_shared(f, l.shared)?;
        let fixup =
            api.mmq_function(self.modules[fixup_module].ok_or(Error::ContextPoisoned)?, Some((format, tile)), true)?;
        Ok((f, fixup))
    }

    pub(super) fn enable_original_formats(&mut self) -> Result<()> {
        self.check()?;
        if self.original_modules.iter().any(Option::is_some) {
            return Err(Error::InvalidProjectionShape);
        }
        original_formats_asset(5)?;
        original_formats_asset(6)?;
        let guard = self.context.enter()?;
        let result = self.load_original();
        combine(result, guard.finish())
    }

    fn load_original(&mut self) -> Result<()> {
        self.original_modules[0] = Some(self.context.driver.api.load_mmq(5)?);
        self.original_modules[1] = Some(self.context.driver.api.load_mmq(6)?);
        let mut functions = Vec::new();
        let mut fixups = Vec::new();
        functions.try_reserve_exact(14).map_err(|_| Error::HostAllocation)?;
        fixups.try_reserve_exact(14).map_err(|_| Error::HostAllocation)?;
        for format in [MmqFormat::Iq3SGateUp, MmqFormat::Iq4XsGateUp] {
            for tile in Tile::ALL {
                let (f, fixup) = self.original_tile(format, tile)?;
                functions.push(f);
                fixups.push(fixup);
            }
        }
        let functions: [ffi::FunctionHandle; 14] = functions.try_into().map_err(|_| Error::InvalidProjectionShape)?;
        let fixups: [ffi::FunctionHandle; 14] = fixups.try_into().map_err(|_| Error::InvalidProjectionShape)?;
        self.original_functions = Some(std::array::from_fn(|i| std::array::from_fn(|j| functions[i * 7 + j])));
        self.original_fixups = Some(std::array::from_fn(|i| std::array::from_fn(|j| fixups[i * 7 + j])));
        Ok(())
    }

    /// One original-format tile's projection function (shared size set) and fixup function.
    fn original_tile(&self, format: MmqFormat, tile: Tile) -> Result<(ffi::FunctionHandle, ffi::FunctionHandle)> {
        let api = &self.context.driver.api;
        let module = self.original_modules[0].ok_or(Error::ContextPoisoned)?;
        let f = api.mmq_function(module, Some((format, tile)), false)?;
        let l = format.adaptive_layout(tile.width(), MmqProfile::OriginalAdaptive)?;
        api.mmq_shared(f, l.shared)?;
        let fixup_module = self.original_modules[1].ok_or(Error::ContextPoisoned)?;
        Ok((f, api.mmq_function(fixup_module, Some((format, tile)), true)?))
    }

    pub(super) fn function(&self, format: MmqFormat, tile: Tile, fixup: bool) -> Result<ffi::FunctionHandle> {
        self.check()?;
        if format.index() < 4 {
            let table = if fixup { self.fixups } else { self.functions };
            Ok(table.ok_or(Error::ContextPoisoned)?[format.index()][tile.index()])
        } else {
            let table = if fixup { self.original_fixups } else { self.original_functions };
            Ok(table.ok_or(Error::UnsupportedProjection)?[format.index() - 4][tile.index()])
        }
    }
    pub fn weights(&self, format: MmqFormat, raw: &[u8]) -> Result<MmqWeights<'ctx>> {
        self.check()?;
        self.context.mmq_weights(format, raw)
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.context.is_poisoned()
            || self.functions.is_none()
            || self.fixups.is_none()
            || self.quantizer.is_none()
            || self.modules.iter().any(Option::is_none)
        {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    pub(super) fn release_buffer(&self, b: DeviceBuffer<'_>) -> Result<()> {
        let r = b.release();
        if r.is_err() {
            self.context.poisoned.set(true)
        }
        r
    }
    /// Original D4 quantizer then original int8 MMA. Full finite readbacks retained.
    pub fn project(
        &self,
        profile: MmqProfile,
        weights: &MmqWeights<'_>,
        input: &DeviceBuffer<'_>,
        tokens: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<Box<[f32]>> {
        let (values, packed) = self.project_observed(profile, weights, input, tokens, output)?;
        drop(packed);
        Ok(values)
    }
    pub(super) fn project_observed(
        &self,
        profile: MmqProfile,
        weights: &MmqWeights<'_>,
        input: &DeviceBuffer<'_>,
        tokens: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<MmqObservation> {
        self.check()?;
        let l = weights.format.adaptive_layout(tokens, profile)?;
        let hs = self.observed_admit(weights, input, output, &l)?;
        self.observed_host_input(input, &l)?;
        let (tiles, grid) = self.observed_grid(&l, profile);
        let fixup = tiles % grid != 0;
        let mut temporary = None;
        let mut packed = self.context.allocate(l.packed)?;
        let result = self.observed_run(weights, output, l, (grid, fixup), hs, (&mut packed, &mut temporary));
        if matches!(&result, Err(Error::Driver { .. }) | Err(Error::Multiple { .. }) | Err(Error::UnexpectedContext)) {
            self.context.poisoned.set(true)
        }
        let cleanup = temporary.map_or(Ok(()), |b| self.release_buffer(b));
        combine(result, combine(cleanup, self.release_buffer(packed)))
    }

    /// All buffers belong to this context and have the layout's sizes; returns the weight buffer.
    fn observed_contexts<'w, 'c>(
        &self,
        weights: &'w MmqWeights<'c>,
        input: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        l: &Layout,
    ) -> Result<&'w DeviceBuffer<'c>> {
        let w = weights.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, weights.context)
            || !std::ptr::eq(self.context, w.context)
            || !std::ptr::eq(self.context, input.context)
            || !std::ptr::eq(self.context, output.context)
        {
            return Err(Error::ContextMismatch);
        }
        if w.bytes != l.weight || input.bytes != l.input || output.bytes != l.output {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(w)
    }

    /// Context, size and alias admission of the three buffers; returns their handles `[weights, input, output]`.
    fn observed_admit(
        &self,
        weights: &MmqWeights<'_>,
        input: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        l: &Layout,
    ) -> Result<[ffi::BufferHandle; 3]> {
        let w = self.observed_contexts(weights, input, output, l)?;
        let wh = w.handle.ok_or(Error::ContextPoisoned)?;
        let ih = input.handle.ok_or(Error::ContextPoisoned)?;
        let oh = output.handle.ok_or(Error::ContextPoisoned)?;
        wh.validate_projection_extent(l.weight, 2)?;
        ih.validate_projection_extent(l.input, 16)?;
        oh.validate_projection_extent(l.output, 4)?;
        Self::observed_reject_aliases(l, [wh, ih, oh])?;
        Ok([wh, ih, oh])
    }

    fn observed_reject_aliases(l: &Layout, [wh, ih, oh]: [ffi::BufferHandle; 3]) -> Result<()> {
        if wh.overlaps(l.weight, ih, l.input)
            || oh.overlaps(l.output, wh, l.weight)
            || oh.overlaps(l.output, ih, l.input)
        {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }

    fn observed_host_input(&self, input: &DeviceBuffer<'_>, l: &Layout) -> Result<()> {
        let mut host = bytes(l.input)?;
        if let Err(e) = input.copy_to(&mut host) {
            self.context.poisoned.set(true);
            return Err(e);
        }
        if !finite_f32(&host) {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }

    /// `(tiles, grid)`: complete tiles, or the stream-k grid when the tile count fills the SMs poorly.
    fn observed_grid(&self, l: &Layout, profile: MmqProfile) -> (u32, u32) {
        let tiles = l.rows / 128;
        let efficiency = 100 * tiles / (self.sms * tiles.div_ceil(self.sms));
        let grid = match profile {
            MmqProfile::CompleteTiles => tiles,
            MmqProfile::OriginalStreamK | MmqProfile::OriginalAdaptive
                if efficiency >= 90 || crate::arch_ptx::stream_k_off() =>
            {
                tiles
            }
            MmqProfile::OriginalStreamK | MmqProfile::OriginalAdaptive => self.sms,
        };
        (tiles, grid)
    }

    fn observed_run(
        &self,
        weights: &MmqWeights<'_>,
        output: &DeviceBuffer<'_>,
        l: Layout,
        (grid, fixup): (u32, bool),
        hs: [ffi::BufferHandle; 3],
        (packed, temporary): (&mut DeviceBuffer<'ctx>, &mut Option<DeviceBuffer<'ctx>>),
    ) -> Result<MmqObservation> {
        let [wh, ih, oh] = hs;
        let ph = self.observed_prepare_packed(l, hs, packed)?;
        let q = self.observed_quantize(l, (ih, ph), packed)?;
        if fixup {
            self.observed_alloc_fixup(l, [wh, ih, oh, ph], grid, temporary)?;
        }
        let th = temporary.as_ref().and_then(|b| b.handle);
        self.observed_project(weights, l, grid, ([wh, ph, oh], th))?;
        let mut out = bytes(l.output)?;
        output.copy_to(&mut out)?;
        if !finite_f32(&out) {
            return Err(Error::InvalidQ8Activation);
        }
        let mut values = Vec::new();
        values.try_reserve_exact(out.len() / 4).map_err(|_| Error::HostAllocation)?;
        values.extend(out.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)));
        Ok((values.into_boxed_slice(), q.into_boxed_slice()))
    }

    /// Zeroes the packed activation buffer and checks it overlaps none of the three buffers.
    fn observed_prepare_packed(
        &self,
        l: Layout,
        [wh, ih, oh]: [ffi::BufferHandle; 3],
        packed: &mut DeviceBuffer<'ctx>,
    ) -> Result<ffi::BufferHandle> {
        let zeros = bytes(l.packed)?;
        packed.copy_from(&zeros)?;
        let ph = packed.handle.ok_or(Error::ContextPoisoned)?;
        ph.validate_projection_extent(l.packed, 16)?;
        if [(wh, l.weight), (ih, l.input), (oh, l.output)].into_iter().any(|(h, n)| ph.overlaps(l.packed, h, n)) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(ph)
    }

    /// Launches the activation quantizer and returns the packed bytes after checking them.
    fn observed_quantize(
        &self,
        l: Layout,
        (ih, ph): (ffi::BufferHandle, ffi::BufferHandle),
        packed: &DeviceBuffer<'ctx>,
    ) -> Result<Vec<u8>> {
        let mut quant = ffi::MmqQuantArguments::new(ih, ph, l);
        let guard = self.context.enter()?;
        let launch = self.context.driver.api.quantize_mmq(self.quantizer.ok_or(Error::ContextPoisoned)?, l, &mut quant);
        if launch.is_err() {
            self.context.poisoned.set(true)
        }
        self.context.complete_launch(launch, quant, guard)?;
        let mut q = bytes(l.packed)?;
        packed.copy_to(&mut q)?;
        if q[l.payload..].iter().any(|b| *b != 0)
            || q[..l.payload].as_chunks::<144>().0.iter().any(|block| !finite_f32(&block[..16]))
        {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(q)
    }

    /// Allocates and zeroes the stream-k fixup scratch; it must overlap none of the four buffers.
    fn observed_alloc_fixup(
        &self,
        l: Layout,
        hs: [ffi::BufferHandle; 4],
        grid: u32,
        temporary: &mut Option<DeviceBuffer<'ctx>>,
    ) -> Result<()> {
        let [wh, ih, oh, ph] = hs;
        let extent =
            (grid as usize).checked_mul(l.tile.width() as usize * 128 * 4).ok_or(Error::InvalidProjectionShape)?;
        let b = self.context.allocate(extent)?;
        *temporary = Some(b);
        let b = temporary.as_mut().ok_or(Error::ContextPoisoned)?;
        b.copy_from(&bytes(extent)?)?;
        let th = b.handle.ok_or(Error::ContextPoisoned)?;
        th.validate_projection_extent(extent, 4)?;
        if [(wh, l.weight), (ih, l.input), (oh, l.output), (ph, l.packed)]
            .into_iter()
            .any(|(h, n)| th.overlaps(extent, h, n))
        {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }

    /// The projection kernel, then the stream-k fixup kernel when a fixup scratch exists.
    fn observed_project(
        &self,
        weights: &MmqWeights<'_>,
        l: Layout,
        grid: u32,
        ([wh, ph, oh], th): ([ffi::BufferHandle; 3], Option<ffi::BufferHandle>),
    ) -> Result<()> {
        let mut args = ffi::MmqArguments::new(wh, ph, oh, th, l);
        let guard = self.context.enter()?;
        let f = self.function(weights.format, l.tile, false)?;
        let launch = self.context.driver.api.project_mmq(f, l, grid, &mut args);
        if launch.is_err() {
            self.context.poisoned.set(true)
        }
        self.context.complete_launch(launch, args, guard)?;
        if let Some(th) = th {
            let mut args = ffi::MmqFixupArguments::new(oh, th, l);
            let guard = self.context.enter()?;
            let f = self.function(weights.format, l.tile, true)?;
            let launch = self.context.driver.api.fixup_mmq(f, grid, &mut args);
            if launch.is_err() {
                self.context.poisoned.set(true)
            }
            self.context.complete_launch(launch, args, guard)?;
        }
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.functions = None;
        self.fixups = None;
        self.quantizer = None;
        self.original_functions = None;
        self.original_fixups = None;
        let mut result = Ok(());
        for module in self.modules.iter_mut().chain(self.original_modules.iter_mut()) {
            if let Some(m) = module.take() {
                let step = match self.context.enter() {
                    Ok(guard) => combine(self.context.driver.api.unload(m), guard.finish()),
                    Err(error) => Err(error),
                };
                if step.is_err() {
                    self.context.poisoned.set(true)
                }
                result = combine(result, step);
            }
        }
        result
    }
}
