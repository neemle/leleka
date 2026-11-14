//! `State` of a native-parity session: upload, enqueue of the registered entries, drain, health and close, and
//! `Context::native_parity`.
//! Apart from `native_parity_operations`, which holds the expert enqueue and the diagnostics.

use super::{
    Api, BenchResult, CString, Cell, Command, Context, DeviceBuffer, ENTRIES, NativeParity, RefCell, State, first,
    message,
};

impl<'ctx> State<'ctx> {
    pub(super) fn healthy(&self) -> BenchResult<()> {
        if self.failed.get() || self.context.is_poisoned() {
            Err("Original parity owner failed".into())
        } else {
            Ok(())
        }
    }
    pub(super) fn upload(&self, b: &DeviceBuffer<'_>, payload: &[u8]) -> BenchResult<()> {
        self.healthy()?;
        if !std::ptr::eq(b.context, self.context) || payload.len() != b.len() {
            return Err("Original upload whole extent/Context".into());
        }
        let handle = b.handle.ok_or("Original upload released")?;
        let mut staging = Vec::new();
        staging.try_reserve_exact(payload.len()).map_err(|_| "Original upload staging")?;
        staging.extend_from_slice(payload);
        self.staging.borrow_mut().try_reserve_exact(1).map_err(|_| "Original staging directory")?;
        let guard = message(self.context.enter())?;
        self.pending.set(true);
        let copy = message(self.context.driver.api.copy_from(handle, &staging));
        self.staging.borrow_mut().push(staging);
        let pop = message(guard.finish());
        if pop.is_err() {
            self.uncertain();
            return first(copy, pop);
        }
        if copy.is_err() {
            self.failed.set(true);
            return first(copy, self.drain());
        }
        Ok(())
    }
    pub(super) fn enqueue(&self, mut commands: Vec<Command>) -> BenchResult<()> {
        self.healthy()?;
        let api = self.api.as_ref().ok_or("parity ABI closed")?;
        let stream = self.stream.get().ok_or("parity stream closed")?;
        // Reserve every retained argument before the first queued instruction.
        self.commands.borrow_mut().try_reserve_exact(commands.len()).map_err(|_| "parity command allocation")?;
        self.check_registered(&commands)?;
        let guard = message(self.context.enter())?;
        self.pending.set(true);
        let launch = self.launch_each(api, stream, &mut commands)?;
        self.commands.borrow_mut().extend(commands);
        let pop = message(guard.finish());
        if pop.is_err() {
            self.uncertain();
            return first(launch, pop);
        }
        if launch.is_err() {
            self.failed.set(true);
            return first(launch, self.drain());
        }
        Ok(())
    }
    fn check_registered(&self, commands: &[Command]) -> BenchResult<()> {
        for c in commands {
            if !self.entries.iter().any(|(n, _)| *n == c.name) {
                return Err("unregistered parity kernel".into());
            }
        }
        Ok(())
    }
    /// The outer error is an unregistered entry; the inner result is the first launch failure, if any.
    fn launch_each(&self, api: &Api, stream: usize, commands: &mut [Command]) -> BenchResult<BenchResult<()>> {
        for c in commands {
            let f = self.entries.iter().find(|(n, _)| *n == c.name).ok_or("parity entry")?.1;
            if let Err(e) = message(api.launch(f, stream, c)) {
                return Ok(Err(e));
            }
        }
        Ok(Ok(()))
    }
    pub(super) fn new(context: &'ctx Context<'ctx>, api: Api, stream: usize, module: usize) -> Self {
        Self {
            context,
            api: Some(api),
            stream: Cell::new(Some(stream)),
            module: Cell::new(Some(module)),
            pending: Cell::new(false),
            failed: Cell::new(false),
            active: Cell::new(false),
            commands: RefCell::new(Vec::new()),
            staging: RefCell::new(Vec::new()),
            entries: Vec::new(),
        }
    }
    pub(super) fn register_entries(&mut self, module: usize) -> BenchResult<()> {
        self.entries.try_reserve_exact(ENTRIES.len()).map_err(|_| "parity function allocation")?;
        for &name in ENTRIES {
            let c = CString::new(name).map_err(|_| "parity entry NUL")?;
            self.entries.push((name, message(self.api.as_ref().ok_or("parity ABI")?.function(module, &c))?));
        }
        Ok(())
    }
    pub(super) fn uncertain(&self) {
        self.failed.set(true);
        self.context.poison();
        self.context.retain_driver();
    }
    pub(super) fn drain(&self) -> BenchResult<()> {
        if !self.pending.get() {
            return Ok(());
        }
        let guard = match message(self.context.enter()) {
            Ok(g) => g,
            Err(e) => {
                self.uncertain();
                return Err(e);
            }
        };
        let sync = message(
            self.api.as_ref().ok_or("parity ABI closed")?.sync(self.stream.get().ok_or("parity stream closed")?),
        );
        let pop = message(guard.finish());
        if sync.is_err() || pop.is_err() {
            self.uncertain();
            return first(sync, pop);
        }
        self.pending.set(false);
        self.commands.borrow_mut().clear();
        self.staging.borrow_mut().clear();
        Ok(())
    }
    pub(super) fn close(&mut self) -> BenchResult<()> {
        let drain = self.drain();
        if self.context.is_poisoned() || self.pending.get() {
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
            std::mem::forget(std::mem::take(self.commands.get_mut()));
            std::mem::forget(std::mem::take(self.staging.get_mut()));
            self.context.retain_driver();
            return first(drain, Err("Original parity completion/context uncertain".into()));
        }
        let guard = message(self.context.enter())?;
        let api = self.api.as_ref().ok_or("parity ABI closed")?;
        let unload = self.module.take().map_or(Ok(()), |m| message(api.unload(m)));
        let destroy = self.stream.take().map_or(Ok(()), |s| message(api.destroy(s)));
        let pop = message(guard.finish());
        if unload.is_err() || destroy.is_err() || pop.is_err() {
            self.uncertain();
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
        }
        first(first(first(drain, unload), destroy), pop)
    }
}
impl Drop for State<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
impl<'ctx> Context<'ctx> {
    pub fn native_parity(&'ctx self) -> BenchResult<NativeParity<'ctx>> {
        NativeParity::new(self)
    }
}
