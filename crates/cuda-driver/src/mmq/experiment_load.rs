//! Function-table loading of `MmqExperiment` (STRA-338 size split of `mmq_experiment.rs`).

use super::{Error, MmqExperiment, MmqFormat, MmqProfile, Result, Tile, TileFunctions, ffi};

impl<'ctx> MmqExperiment<'ctx> {
    /// Capabilities, the five modules, the native tile functions and fixups, and the activation quantizer.
    pub(super) fn load_native(&mut self) -> Result<()> {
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
    pub(super) fn native_tables(&self) -> Result<(TileFunctions, TileFunctions)> {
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
    pub(super) fn native_tile(
        &self,
        format: MmqFormat,
        tile: Tile,
    ) -> Result<(ffi::FunctionHandle, ffi::FunctionHandle)> {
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

    pub(super) fn load_original(&mut self) -> Result<()> {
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
    pub(super) fn original_tile(
        &self,
        format: MmqFormat,
        tile: Tile,
    ) -> Result<(ffi::FunctionHandle, ffi::FunctionHandle)> {
        let api = &self.context.driver.api;
        let module = self.original_modules[0].ok_or(Error::ContextPoisoned)?;
        let f = api.mmq_function(module, Some((format, tile)), false)?;
        let l = format.adaptive_layout(tile.width(), MmqProfile::OriginalAdaptive)?;
        api.mmq_shared(f, l.shared)?;
        let fixup_module = self.original_modules[1].ok_or(Error::ContextPoisoned)?;
        Ok((f, api.mmq_function(fixup_module, Some((format, tile)), true)?))
    }
}
