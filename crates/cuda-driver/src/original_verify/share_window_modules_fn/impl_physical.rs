//! Moved out of the parent module by STRA-338: impl Physical, impl Drop_for_Physical.

#[allow(unused_imports)]
use super::*;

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
        let started = std::time::Instant::now();
        let mut groups: Vec<(&'static str, &'static kernels::AssetSpec, Vec<&'static str>)> = Vec::new();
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
        let mut ready = Vec::new();
        let mut unsealed: Result<()> = Ok(());
        {
            let mut loaded = self.window.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
            let cache = self.context.window_modules.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            for (key, spec, entries) in groups {
                if let Some((_, _, have)) = loaded.iter().find(|(n, _, _)| *n == key) {
                    if entries.iter().all(|e| have.contains(e)) {
                        continue;
                    }
                    return Err(Error::InvalidDriverValue(
                        "Original verifier window module is already loaded without an entry a later graph needs",
                    ));
                }
                // A module an earlier bank of this context loaded (sealed and admitted then) is shared, not loaded again:
                // the same sealed image, the same entries, unloaded with the context.
                if let Some((_, m, have)) = cache.iter().find(|(n, _, have)| {
                    share_window_modules() && *n == key && entries.iter().all(|e| have.contains(e))
                }) {
                    loaded.try_reserve(1).map_err(|_| Error::HostAllocation)?;
                    loaded.push((key, Rc::clone(m), have.clone()));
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
        }
        if ready.is_empty() {
            crate::original_gpu_schedule::capture_timing::add(2, started.elapsed().as_secs_f64() * 1e3);
            return unsealed;
        }
        let guard = self.context.enter()?;
        let mut result = Ok(());
        for (key, ptx, entries) in ready {
            match Module::load(ptx, &entries) {
                Ok(m) => {
                    let m = Rc::new(m);
                    match self.context.window_modules.try_borrow_mut() {
                        Ok(mut c) => {
                            c.retain(|(n, _, _)| *n != key);
                            if c.try_reserve(1).is_ok() {
                                c.push((key, Rc::clone(&m), entries.clone()))
                            }
                        }
                        Err(_) => {
                            result = combine(result, Err(Error::InvalidQwenShape));
                            break;
                        }
                    }
                    match self.window.try_borrow_mut() {
                        Ok(mut w) => w.push((key, m, entries)),
                        Err(_) => {
                            result = combine(result, Err(Error::InvalidQwenShape));
                            break;
                        }
                    }
                }
                Err(error) => {
                    result = combine(result, Err(error));
                    break;
                }
            }
        }
        let pop = guard.finish();
        if result.as_ref().err().is_some_and(transport) || pop.is_err() {
            self.failed.set(true);
            poison(self.context)
        }
        crate::original_gpu_schedule::capture_timing::add(2, started.elapsed().as_secs_f64() * 1e3);
        combine(combine(result, pop), unsealed)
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
    /// `cuDeviceGetAttribute` of the verifier context's device (compute capability and shared-memory limits that Original
    /// reads when it picks kernel variants).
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
        if self.arena.is_none()
            && self.prof.is_none()
            && self.module.is_none()
            && self.qsa_module.is_none()
            && self.window.get_mut().is_empty()
        {
            return Ok(());
        }
        self.failed.set(true);
        if self.context.is_poisoned() {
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
            return Err(Error::ContextPoisoned);
        }
        let sync = self.context.synchronize();
        if sync.is_err() {
            poison(self.context);
            return combine(sync, self.close());
        }
        let mut result = combine(
            self.arena.take().map_or(Ok(()), DeviceBuffer::release),
            self.prof.take().map_or(Ok(()), DeviceBuffer::release),
        );
        if self.context.is_poisoned() {
            return combine(result, self.close());
        }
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
impl Drop for Physical<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
