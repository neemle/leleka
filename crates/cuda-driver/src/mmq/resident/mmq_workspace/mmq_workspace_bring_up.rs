//! Construction and bring-up of the resident MmqWorkspace: charges its device budget up front, allocates the
//! eleven fixed buffers, loads the helper kernels and integer/native operators, and runs queued launches.

#[cfg(test)]
use super::commands;
use super::{
    Context, DeviceBuffer, Error, MmqWorkspace, QueuedCommand, Result, bytes, combine, ffi, native_activation,
    native_integer,
};

impl<'ctx> MmqWorkspace<'ctx> {
    pub(in super::super) fn new(
        context: &'ctx Context<'ctx>,
        native_policy: bool,
        integer_policy: bool,
    ) -> Result<Self> {
        Self::check_integer_policy(context, native_policy, integer_policy)?;
        let experiment = context.mmq_experiment()?;
        let scratch = (experiment.sms as usize).checked_mul(64 * 128 * 4).ok_or(Error::BudgetExceeded)?;
        let sizes = [655360, 193536, 193536, 163840, 163840, 163840, 82944, 655360, scratch, 256, 4];
        let charge = Self::charge(&sizes, native_policy, integer_policy)?;
        if context.allocated_bytes().checked_add(charge).is_none_or(|n| n > context.budget) {
            return combine(Err(Error::BudgetExceeded), experiment.close());
        }
        let mut owner = Self {
            experiment: Some(experiment),
            context,
            helper: None,
            functions: None,
            buffers: std::array::from_fn(|_| None),
            failed: false,
            native_activation: None,
            native_integer: None,
            original_group: None,
            weight_file_experts: None,
        };
        if let Err(e) = owner.bring_up(native_policy, integer_policy, sizes) {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    fn check_integer_policy(context: &Context<'ctx>, native_policy: bool, integer_policy: bool) -> Result<()> {
        if integer_policy {
            if context.is_poisoned() || context.handle.is_none() {
                return Err(Error::ContextPoisoned);
            }
            // Refuse before allocating any module/buffer until compiled artifact is sealed.
            native_integer::asset()?;
            if !native_policy {
                return Err(Error::UnsupportedProjection);
            }
        }
        Ok(())
    }
    fn charge(sizes: &[usize; 11], native_policy: bool, integer_policy: bool) -> Result<usize> {
        sizes.iter().try_fold(
            if native_policy {
                native_activation::CHARGE + if integer_policy { native_integer::CHARGE } else { 0 }
            } else {
                0
            },
            |a, b| a.checked_add(*b).ok_or(Error::BudgetExceeded),
        )
    }
    fn bring_up(&mut self, native_policy: bool, integer_policy: bool, sizes: [usize; 11]) -> Result<()> {
        let context = self.context;
        if native_policy {
            self.native_activation = Some(native_activation::NativeActivation::new(context)?);
        }
        if integer_policy {
            self.native_integer = Some(native_integer::NativeInteger::new(context)?);
        }
        let guard = context.enter()?;
        let loaded = self.load_helpers();
        combine(loaded, guard.finish())?;
        for (i, size) in sizes.into_iter().enumerate() {
            self.buffers[i] = Some(context.allocate(size)?);
        }
        Ok(())
    }
    fn load_helpers(&mut self) -> Result<()> {
        let context = self.context;
        let m = context.driver.api.load_mmq_resident()?;
        self.helper = Some(m);
        let mut fs = Vec::new();
        fs.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        for k in 0..3 {
            fs.push(context.driver.api.mmq_resident_function(m, k)?);
        }
        self.functions = Some(fs.try_into().map_err(|_| Error::InvalidProjectionShape)?);
        Ok(())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum::<usize>()
            + self.original_group.as_ref().map_or(0, |b| b.allocated_bytes())
            + self.native_activation.as_ref().map_or(0, |_| native_activation::CHARGE)
            + self.native_integer.as_ref().map_or(0, |_| native_integer::CHARGE)
    }
    pub(in super::super) fn check(&self) -> Result<()> {
        if self.is_unusable() {
            return Err(Error::ContextPoisoned);
        }
        if let Some(integer) = &self.native_integer {
            self.check_integer(integer)?;
        }
        if let Some(native) = &self.native_activation {
            native.check()?;
        }
        Ok(())
    }
    fn is_unusable(&self) -> bool {
        self.failed
            || self.context.is_poisoned()
            || self.context.handle.is_none()
            || self.functions.is_none()
            || self.experiment.is_none()
            || self.buffers.iter().any(Option::is_none)
    }
    fn check_integer(&self, integer: &native_integer::NativeInteger<'ctx>) -> Result<()> {
        integer.check()?;
        let native = self.native_activation.as_ref().ok_or(Error::UnsupportedProjection)?.buffer()?;
        if integer.overlaps(native.handle.ok_or(Error::ContextPoisoned)?, native.bytes)? {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    pub(in super::super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        self.buffers[index].as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn handle(&self, index: usize, bytes: usize, alignment: u64) -> Result<ffi::BufferHandle> {
        let b = self.buffer(index)?;
        if bytes == 0 || bytes > b.bytes {
            return Err(Error::InvalidProjectionShape);
        }
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(b.bytes, alignment)?;
        Ok(h)
    }
    pub(in super::super) fn kernel(&self, kind: usize) -> Result<ffi::FunctionHandle> {
        self.check()?;
        self.functions.ok_or(Error::ContextPoisoned).map(|f| f[kind])
    }
    pub(in super::super) fn fail<T>(&mut self, r: Result<T>) -> Result<T> {
        if r.is_err() {
            self.failed = true;
        }
        r
    }
    pub(in super::super) fn zero_command(&self, index: usize, bytes: usize) -> Result<QueuedCommand> {
        if !bytes.is_multiple_of(4) {
            return Err(Error::InvalidProjectionShape);
        }
        let h = self.handle(index, bytes, 4)?;
        Ok(QueuedCommand::Helper(
            self.kernel(0)?,
            (bytes / 4) as u32,
            ffi::MmqResidentArguments::zero(h, (bytes / 4) as u32),
        ))
    }
    #[cfg(test)]
    pub(in super::super) fn zero(&self, index: usize, bytes: usize) -> Result<()> {
        let mut commands = commands()?;
        commands.push(self.zero_command(index, bytes)?);
        self.run_queued(commands, None).map(|_| ())
    }
    pub(in super::super) fn run_queued(
        &self,
        mut commands: Vec<QueuedCommand>,
        status: Option<ffi::BufferHandle>,
    ) -> Result<u32> {
        self.check()?;
        if commands.is_empty() || commands.len() > 5 {
            return Err(Error::InvalidProjectionShape);
        }
        // Owned host destination, never a borrowed stack slice given to CUDA.
        // Even a failed copy can describe prior work and must retain its storage.
        let mut staging = bytes(4)?;
        let guard = self.context.enter()?;
        let operation = self.launch_queued(&mut commands, status, &mut staging);
        // Identical primary/sync/pop precedence to Context::complete_launch.
        // No argument or status owner can drop before all attempted work ends.
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget((commands, staging));
            return combine(combine(operation, sync), pop).map(|_| 0);
        }
        combine(combine(operation, sync), pop)?;
        Ok(u32::from_le_bytes(staging.as_chunks::<4>().0[0]))
    }
    fn launch_queued(
        &self,
        commands: &mut [QueuedCommand],
        status: Option<ffi::BufferHandle>,
        staging: &mut [u8],
    ) -> Result<()> {
        let mut operation = Ok(());
        for command in commands {
            operation = command.launch(self.context);
            if operation.is_err() {
                break;
            }
        }
        if operation.is_ok()
            && let Some(status) = status
        {
            operation = self.context.driver.api.copy_to(status, staging);
        }
        if operation.is_err() {
            self.context.poisoned.set(true);
        }
        operation
    }
}
