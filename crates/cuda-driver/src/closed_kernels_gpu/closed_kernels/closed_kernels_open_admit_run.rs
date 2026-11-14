//! Lifecycle and launch plumbing of ClosedKernels: open (pin gate, module load, entry resolution), close, and the
//! per-launch checks (signature, geometry, operand admission, alias rejection) that turn slots into a Launch.

use super::{
    Admitted, ClosedKernels, Context, DriverResult, Error, Geometry, Launch, Operand, Program, Rc, Result, Role, Slot,
    admit, combine, conforms, failure, ffi, invalid,
};

/// Resolves every entry of the program in order; the first failure is returned and nothing is kept.
fn resolve_functions(
    api: &ffi::Api,
    module: ffi::ModuleHandle,
    program: Program,
) -> DriverResult<Vec<ffi::FunctionHandle>> {
    let mut functions = Vec::with_capacity(program.entries().len());
    for entry in program.entries() {
        functions.push(api.kar_levels_function(module, entry.name)?);
    }
    Ok(functions)
}

/// No two admitted buffers overlap when either of them is written.
fn reject_aliasing(admitted: &[Admitted]) -> Result<()> {
    for (i, a) in admitted.iter().enumerate() {
        for b in &admitted[i + 1..] {
            if (a.writes || b.writes) && a.handle.overlaps(a.bytes, b.handle, b.bytes) {
                return Err(Error::OutputAliasesInput.into());
            }
        }
    }
    Ok(())
}

impl<'c> ClosedKernels<'c> {
    /// Pin gate, then load the module and resolve every entry; nothing is kept unless all of them resolve.
    pub fn open(context: &'c Context<'c>, program: Program) -> Result<Self> {
        admit(program)?;
        if context.poisoned.get() || context.handle.is_none() {
            return Err(Error::ContextPoisoned.into());
        }
        let api = &context.driver.api;
        let guard = context.enter()?;
        let module = match api.load_kar_levels_module(program.ptx()) {
            Ok(module) => module,
            Err(error) => return Err(failure(error, guard.finish())),
        };
        match resolve_functions(api, module, program) {
            Ok(functions) => {
                guard.finish()?;
                Ok(Self { context, program, module, functions })
            }
            Err(error) => {
                let cleanup = api.unload(module);
                if cleanup.is_err() {
                    context.poisoned.set(true);
                    std::mem::forget(Rc::clone(api));
                }
                let primary = combine::<()>(Err(error), cleanup).expect_err("resolution failure is primary");
                Err(failure(primary, guard.finish()))
            }
        }
    }

    /// Unload the module. A program that is dropped instead is unloaded with its context.
    pub fn close(self) -> Result<()> {
        let context = self.context;
        if context.poisoned.get() || context.handle.is_none() {
            return Err(Error::ContextPoisoned.into());
        }
        let guard = context.enter()?;
        let unload = context.driver.api.unload(self.module);
        if unload.is_err() {
            context.poisoned.set(true);
            std::mem::forget(Rc::clone(&context.driver.api));
        }
        combine(unload, guard.finish()).map_err(Into::into)
    }

    pub(in super::super) fn expect(&self, program: Program) -> Result<()> {
        if self.program != program {
            return invalid("this facade call belongs to a different closed program");
        }
        Ok(())
    }

    /// Check the slots against the entry, admit the operands, and build the argument table.
    pub(in super::super) fn build(
        &self,
        entry: usize,
        geometry: Geometry,
        slots: &[Slot],
        operands: &[Operand<'_, '_>],
    ) -> Result<Launch> {
        let Geometry { grid, block, shared } = geometry;
        let spec = &self.program.entries()[entry];
        if !conforms(spec, slots) {
            return invalid("closed launch arguments differ from the entry's fixed signature");
        }
        if block.contains(&0) || grid.contains(&0) || block.iter().map(|b| u64::from(*b)).product::<u64>() > 1024 {
            return invalid("closed launch geometry is empty or exceeds 1024 threads per block");
        }
        let context = self.context;
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let mut args = Vec::with_capacity(slots.len());
        let mut admitted = Vec::new();
        for slot in slots {
            args.push(self.slot_argument(*slot, operands, &mut admitted)?);
        }
        reject_aliasing(&admitted)?;
        Ok(Launch { function: self.functions[entry], grid, block, shared, args: ffi::KarLevelsArgs::new(&args)? })
    }

    /// The launch argument of one slot; a pointer slot admits its operand.
    fn slot_argument(
        &self,
        slot: Slot,
        operands: &[Operand<'_, '_>],
        admitted: &mut Vec<Admitted>,
    ) -> Result<ffi::KarArgument> {
        Ok(match slot {
            Slot::Ptr(role) => self.admit_operand(role, operands, admitted)?,
            Slot::Null => ffi::KarArgument::Scalar64(0),
            Slot::I32(value) => ffi::KarArgument::Scalar(value as u32),
            Slot::I64(value) => ffi::KarArgument::Scalar64(value as u64),
            Slot::F32(value) => ffi::KarArgument::Scalar(value.to_bits()),
        })
    }

    /// Admits the one buffer offered for `role` (this context, extent and alignment); returns its pointer argument.
    fn admit_operand(
        &self,
        role: Role,
        operands: &[Operand<'_, '_>],
        admitted: &mut Vec<Admitted>,
    ) -> Result<ffi::KarArgument> {
        let mut found = operands.iter().filter(|o| o.role == role);
        let (Some(operand), None) = (found.next(), found.next()) else {
            return invalid("closed launch needs exactly one buffer per pointer role");
        };
        if !std::ptr::eq(self.context, operand.buffer.context) {
            return Err(Error::ContextMismatch.into());
        }
        let handle = operand.buffer.handle.ok_or(Error::ContextPoisoned)?;
        let min = usize::try_from(operand.min).or_else(|_| invalid("closed buffer size exceeds usize"))?;
        if min == 0 || operand.buffer.bytes < min {
            return invalid("closed buffer is smaller than the geometry requires");
        }
        handle.validate_projection_extent(operand.buffer.bytes, 16)?;
        admitted.push(Admitted { handle, bytes: operand.buffer.bytes, writes: operand.writes });
        let at = handle.experimental_offset(operand.offset)?;
        Ok(ffi::KarArgument::Scalar64(at.qwen_address()))
    }

    /// The slots agree with the entry and the geometry is non-empty and within 1024 threads per block.
    fn check_launch(&self, entry: usize, grid: [u32; 3], block: [u32; 3], slots: &[Slot]) -> Result<()> {
        if !conforms(&self.program.entries()[entry], slots) {
            return invalid("closed launch arguments differ from the entry's fixed signature");
        }
        if block.contains(&0) || grid.contains(&0) || block.iter().map(|b| u64::from(*b)).product::<u64>() > 1024 {
            return invalid("closed launch geometry is empty or exceeds 1024 threads per block");
        }
        Ok(())
    }

    /// Launch in order and drain with exactly one synchronize.
    pub(in super::super) fn run(&self, mut launches: Vec<Launch>) -> Result<()> {
        let context = self.context;
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let guard = context.enter()?;
        let mut launch = Ok(());
        for l in &mut launches {
            let geometry = Geometry { grid: l.grid, block: l.block, shared: l.shared };
            launch = context.driver.api.launch_closed(l.function, geometry, &mut l.args);
            if launch.is_err() {
                break;
            }
        }
        context.complete_launch(launch, launches, guard).map_err(Into::into)
    }
}
