//! Physical: the device resources behind a verify bank (kernel modules, mapped staging, arena, profile stamps), its
//! window-module loading with sharing across banks of a context, shared-memory configuration, and teardown.

use super::{
    Cell, Context, DeviceBuffer, ENTRIES, Error, MappedAllocation, Module, OriginalVerifyLayout, Physical, QSA_ENTRIES,
    Rc, RefCell, Result, admission, admit, combine, handle, kernels, poison, profile, share_window_modules, transport,
};

impl Physical<'_> {
    pub(in super::super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed.get() || c.is_poisoned() || self.module.is_none() || self.qsa_module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        admit(c, self.arena.as_ref().ok_or(Error::ContextPoisoned)?, self.layout.bytes).map(|_| ())
    }
    pub(in super::super) fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        self.validate(self.context)?;
        let s = self.layout.span(name)?;
        let b = self.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|n| n > s.bytes) {
            return Err(Error::InvalidSize);
        }
        Ok(handle(b)?.checked_subspan(b.len(), s.offset + offset, bytes)?.qwen_address())
    }
    /// Load (once) the sealed PTX modules a window producer launches from. Runs before any capture
    /// (module loading is not capturable). Specs naming the same PTX file share one module (entries
    /// unioned). Every sealed module is loaded; the first unsealed one fails closed AFTER that, by name.
    pub(in super::super) fn ensure_window_assets(&self, specs: &[&'static kernels::AssetSpec]) -> Result<()> {
        self.validate(self.context)?;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let started = std::time::Instant::now();
        let (ready, unsealed) = self.select_ready(group_specs(specs))?;
        if ready.is_empty() {
            crate::original_gpu_schedule::capture_timing::add(2, started.elapsed().as_secs_f64() * 1e3);
            return unsealed;
        }
        let loaded = self.load_ready(ready)?;
        crate::original_gpu_schedule::capture_timing::add(2, started.elapsed().as_secs_f64() * 1e3);
        combine(loaded, unsealed)
    }
    /// The groups still to load; the first unsealed module fails closed (after the others), by name.
    fn select_ready(&self, groups: Vec<WindowGroup>) -> Result<(Vec<ReadyModule>, Result<()>)> {
        let mut ready = Vec::new();
        let mut unsealed: Result<()> = Ok(());
        let mut loaded = self.window.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let cache = self.context.retained.window_modules.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        for (key, spec, entries) in groups {
            if reuse_loaded(&mut loaded, &cache, key, &entries)? {
                continue;
            }
            match spec.sealed() {
                Ok(ptx) => ready.push((key, ptx, entries)),
                Err(error) => {
                    if unsealed.is_ok() {
                        unsealed = Err(error)
                    }
                }
            }
        }
        Ok((ready, unsealed))
    }
    /// Loads the modules inside an entered context; the outer error is a failed enter.
    fn load_ready(&self, ready: Vec<ReadyModule>) -> Result<Result<()>> {
        let guard = self.context.enter()?;
        let mut result = Ok(());
        for (key, ptx, entries) in ready {
            if let Err(error) = self.load_module(key, ptx, entries) {
                result = combine(result, Err(error));
                break;
            }
        }
        let pop = guard.finish();
        if result.as_ref().err().is_some_and(transport) || pop.is_err() {
            self.failed.set(true);
            poison(self.context)
        }
        Ok(combine(result, pop))
    }
    /// Loads one module and records it in the context cache (shared with later banks) and in this bank.
    fn load_module(&self, key: &'static str, ptx: &'static [u8], entries: Vec<&'static str>) -> Result<()> {
        let m = Rc::new(Module::load(ptx, &entries)?);
        {
            let mut c = self.context.retained.window_modules.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
            c.retain(|(n, _, _)| *n != key);
            if c.try_reserve(1).is_ok() {
                c.push((key, Rc::clone(&m), entries.clone()))
            }
        }
        self.window.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?.push((key, m, entries));
        Ok(())
    }
    /// `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE)` of loaded window entries, once, before any capture
    /// (what Original does for the fused GR down kernels).
    pub(in super::super) fn configure_window_shared(
        &self,
        attrs: &[(&'static kernels::AssetSpec, &'static str, usize)],
    ) -> Result<()> {
        self.validate(self.context)?;
        if attrs.is_empty() {
            return Ok(());
        }
        let guard = self.context.enter()?;
        let mut result = Ok(());
        {
            let loaded = self.window.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            for (spec, entry, bytes) in attrs {
                match loaded.iter().find(|(n, _, _)| *n == spec.key()) {
                    Some((_, m, _)) => result = combine(result, m.set_max_dynamic_shared(entry, *bytes)),
                    None => result = combine(result, Err(Error::InvalidDriverValue(spec.unsealed))),
                }
            }
        }
        let pop = guard.finish();
        if result.as_ref().err().is_some_and(transport) || pop.is_err() {
            self.failed.set(true);
            poison(self.context)
        }
        combine(result, pop)
    }
    /// `cuDeviceGetAttribute` of the verifier context's device (compute capability and shared-memory limits that
    /// Original reads when it picks kernel variants).
    pub(in super::super) fn window_device_attribute(&self, attribute: i32) -> Result<i32> {
        self.validate(self.context)?;
        let guard = self.context.enter()?;
        let value = match self.module.as_ref() {
            Some(m) => m.device_attribute(attribute),
            None => Err(Error::ContextPoisoned),
        };
        let pop = guard.finish();
        if value.as_ref().err().is_some_and(transport) || pop.is_err() {
            self.failed.set(true);
            poison(self.context)
        }
        pop?;
        value
    }
    pub(in super::super) fn mapped_address(&self, i: usize, offset: usize, bytes: usize) -> Result<u64> {
        self.mapped
            .get(i)
            .ok_or(Error::InvalidQwenShape)?
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .address(offset, bytes)
    }
    pub(in super::super) fn close(&mut self) -> Result<()> {
        if self.is_released() {
            return Ok(());
        }
        self.failed.set(true);
        if self.context.is_poisoned() {
            self.retain_poisoned();
            return Err(Error::ContextPoisoned);
        }
        let sync = self.context.synchronize();
        if sync.is_err() {
            poison(self.context);
            return combine(sync, self.close());
        }
        let result = combine(
            self.arena.take().map_or(Ok(()), DeviceBuffer::release),
            self.prof.take().map_or(Ok(()), DeviceBuffer::release),
        );
        if self.context.is_poisoned() {
            return combine(result, self.close());
        }
        self.close_in_context(result)
    }
    fn is_released(&mut self) -> bool {
        self.arena.is_none()
            && self.prof.is_none()
            && self.module.is_none()
            && self.qsa_module.is_none()
            && self.window.get_mut().is_empty()
    }
    /// A poisoned context: nothing may be released, every owner is retained.
    fn retain_poisoned(&mut self) {
        if let Some(b) = self.arena.take() {
            std::mem::forget(b)
        }
        if let Some(b) = self.prof.take() {
            std::mem::forget(b)
        }
        if let Some(m) = self.module.take() {
            std::mem::forget(m)
        }
        if let Some(m) = self.qsa_module.take() {
            std::mem::forget(m)
        }
        for (_, m, _) in self.window.get_mut().drain(..) {
            std::mem::forget(m)
        }
        for m in self.mapped.iter_mut().filter_map(|m| m.get_mut().take()) {
            std::mem::forget(m)
        }
    }
    /// The mapped staging and the modules go back inside an entered context.
    fn close_in_context(&mut self, mut result: Result<()>) -> Result<()> {
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => return combine(combine(result, Err(e)), self.close()),
        };
        for mut m in self.mapped.iter_mut().filter_map(|m| m.get_mut().take()) {
            result = combine(result, m.close());
            if result.is_err() {
                std::mem::forget(m)
            }
        }
        let mut unload = combine(
            self.module.take().map_or(Ok(()), Module::close),
            self.qsa_module.take().map_or(Ok(()), Module::close),
        );
        for (_, m, _) in self.window.get_mut().drain(..) {
            if let Ok(m) = Rc::try_unwrap(m) {
                unload = combine(unload, m.close());
            }
        }
        let pop = guard.finish();
        if unload.is_err() || pop.is_err() {
            poison(self.context)
        }
        combine(combine(result, unload), pop)
    }
}
impl<'ctx> Physical<'ctx> {
    /// A bank that owns nothing yet.
    pub(in super::super) fn empty(context: &'ctx Context<'ctx>, layout: OriginalVerifyLayout) -> Self {
        Self {
            context,
            layout,
            arena: None,
            prof: None,
            mapped: std::array::from_fn(|_| RefCell::new(None)),
            module: None,
            qsa_module: None,
            window: RefCell::new(Vec::new()),
            generation: Cell::new(0),
            failed: Cell::new(false),
        }
    }
    /// Loads the two modules, the mapped staging and the arena inside an entered context.
    pub(in super::super) fn initialize(&mut self, asset: &'static [u8], qsa_asset: &'static [u8]) -> Result<()> {
        let context = self.context;
        let guard = context.enter()?;
        let loaded = self.load_banks(asset, qsa_asset);
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if loaded.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
            poison(context)
        }
        combine(combine(loaded, sync), pop)
    }
    fn load_banks(&mut self, asset: &'static [u8], qsa_asset: &'static [u8]) -> Result<()> {
        self.module = Some(Module::load(asset, ENTRIES)?);
        self.qsa_module = Some(Module::load(qsa_asset, QSA_ENTRIES)?);
        self.load_mapped()?;
        self.load_arena()?;
        self.allocate_profile();
        Ok(())
    }
    /// Original mapped staging is retained and memset before the arena carve.
    fn load_mapped(&mut self) -> Result<()> {
        for (i, n) in self.layout.mapped_bytes.into_iter().enumerate() {
            *self.mapped[i].get_mut() = Some(MappedAllocation::new(n)?);
            self.mapped[i].get_mut().as_mut().ok_or(Error::ContextPoisoned)?.initialize_zero()?;
        }
        Ok(())
    }
    fn load_arena(&mut self) -> Result<()> {
        admission(self.context, self.layout.bytes)?;
        self.arena = Some(self.context.allocate(self.layout.bytes)?);
        let arena = self.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        self.context.driver.api.zero(handle(arena)?.qwen_address(), arena.len())?;
        Ok(())
    }
    /// LELEKA_VERIFY_PROFILE: the device stamp words (Verifier::init `prof_`); a failed allocation just turns the
    /// profile off.
    fn allocate_profile(&mut self) {
        if crate::settings::var_os("LELEKA_VERIFY_PROFILE").is_none() {
            return;
        }
        let context = self.context;
        let bytes = profile::profile_stamp_words(leleka_model_profile::MAX_LAYERS as usize) * 8;
        if let Ok(b) = context.allocate(bytes) {
            let zeroed = handle(&b).and_then(|h| context.driver.api.zero(h.qwen_address(), bytes));
            if zeroed.is_ok() {
                self.prof = Some(b)
            } else {
                let _ = b.release();
            }
        }
    }
}

/// The window assets of the requested specs, one group per PTX file with its entries unioned.
type WindowGroup = (&'static str, &'static kernels::AssetSpec, Vec<&'static str>);
/// A sealed module still to load: key, PTX and entries.
type ReadyModule = (&'static str, &'static [u8], Vec<&'static str>);

fn group_specs(specs: &[&'static kernels::AssetSpec]) -> Vec<WindowGroup> {
    let mut groups: Vec<WindowGroup> = Vec::new();
    for s in specs {
        match groups.iter_mut().find(|g| g.0 == s.key()) {
            Some(g) => {
                for e in s.entries {
                    if !g.2.contains(e) {
                        g.2.push(e)
                    }
                }
            }
            None => groups.push((s.key(), s, s.entries.to_vec())),
        }
    }
    groups
}

/// Whether the group's module is already available: loaded into this bank (it must then have every entry the group
/// needs), or shared from the context cache (sealed and admitted by an earlier bank of this context).
fn reuse_loaded(
    loaded: &mut Vec<(&'static str, Rc<Module>, Vec<&'static str>)>,
    cache: &[(&'static str, Rc<Module>, Vec<&'static str>)],
    key: &'static str,
    entries: &[&'static str],
) -> Result<bool> {
    if let Some((_, _, have)) = loaded.iter().find(|(n, _, _)| *n == key) {
        if entries.iter().all(|e| have.contains(e)) {
            return Ok(true);
        }
        return Err(Error::InvalidDriverValue(
            "Original verifier window module is already loaded without an entry a later graph needs",
        ));
    }
    // A module an earlier bank of this context loaded (sealed and admitted then) is shared, not loaded again:
    // the same sealed image, the same entries, unloaded with the context.
    if let Some((_, m, have)) = cache
        .iter()
        .find(|(n, _, have)| share_window_modules() && *n == key && entries.iter().all(|e| have.contains(e)))
    {
        loaded.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        loaded.push((key, Rc::clone(m), have.clone()));
        return Ok(true);
    }
    Ok(false)
}
impl Drop for Physical<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
