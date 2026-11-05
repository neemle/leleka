//! Moved out of the parent module by STRA-338: impl ClosedKernels.

#[allow(unused_imports)]
use super::*;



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
        let mut functions = Vec::with_capacity(program.entries().len());
        let mut resolved: DriverResult<()> = Ok(());
        for entry in program.entries() {
            match api.kar_levels_function(module, entry.name) {
                Ok(function) => functions.push(function),
                Err(error) => {
                    resolved = Err(error);
                    break;
                }
            }
        }
        match resolved {
            Ok(()) => {
                guard.finish()?;
                Ok(Self {
                    context,
                    program,
                    module,
                    functions,
                })
            }
            Err(error) => {
                let cleanup = api.unload(module);
                if cleanup.is_err() {
                    context.poisoned.set(true);
                    std::mem::forget(Rc::clone(api));
                }
                let primary =
                    combine::<()>(Err(error), cleanup).expect_err("resolution failure is primary");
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
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        slots: &[Slot],
        operands: &[Operand<'_, '_>],
    ) -> Result<Launch> {
        let spec = &self.program.entries()[entry];
        if !conforms(spec, slots) {
            return invalid("closed launch arguments differ from the entry's fixed signature");
        }
        if block.contains(&0)
            || grid.contains(&0)
            || block.iter().map(|b| u64::from(*b)).product::<u64>() > 1024
        {
            return invalid("closed launch geometry is empty or exceeds 1024 threads per block");
        }
        let context = self.context;
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let mut args = Vec::with_capacity(slots.len());
        let mut admitted = Vec::new();
        for slot in slots {
            match *slot {
                Slot::Ptr(role) => {
                    let mut found = operands.iter().filter(|o| o.role == role);
                    let (Some(operand), None) = (found.next(), found.next()) else {
                        return invalid("closed launch needs exactly one buffer per pointer role");
                    };
                    if !std::ptr::eq(context, operand.buffer.context) {
                        return Err(Error::ContextMismatch.into());
                    }
                    let handle = operand.buffer.handle.ok_or(Error::ContextPoisoned)?;
                    let min = usize::try_from(operand.min)
                        .or_else(|_| invalid("closed buffer size exceeds usize"))?;
                    if min == 0 || operand.buffer.bytes < min {
                        return invalid("closed buffer is smaller than the geometry requires");
                    }
                    handle.validate_projection_extent(operand.buffer.bytes, 16)?;
                    admitted.push(Admitted {
                        handle,
                        bytes: operand.buffer.bytes,
                        writes: operand.writes,
                    });
                    let at = handle.experimental_offset(operand.offset)?;
                    args.push(ffi::KarArgument::Scalar64(at.qwen_address()));
                }
                Slot::Null => args.push(ffi::KarArgument::Scalar64(0)),
                Slot::I32(value) => args.push(ffi::KarArgument::Scalar(value as u32)),
                Slot::I64(value) => args.push(ffi::KarArgument::Scalar64(value as u64)),
                Slot::F32(value) => args.push(ffi::KarArgument::Scalar(value.to_bits())),
            }
        }
        for (i, a) in admitted.iter().enumerate() {
            for b in &admitted[i + 1..] {
                if (a.writes || b.writes) && a.handle.overlaps(a.bytes, b.handle, b.bytes) {
                    return Err(Error::OutputAliasesInput.into());
                }
            }
        }
        Ok(Launch {
            function: self.functions[entry],
            grid,
            block,
            shared,
            args: ffi::KarLevelsArgs::new(&args)?,
        })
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
            launch = context.driver.api.launch_closed(
                l.function,
                l.grid,
                l.block,
                l.shared,
                &mut l.args,
            );
            if launch.is_err() {
                break;
            }
        }
        context
            .complete_launch(launch, launches, guard)
            .map_err(Into::into)
    }
}
