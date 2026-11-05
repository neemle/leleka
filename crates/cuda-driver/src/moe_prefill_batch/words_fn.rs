//! Moved out of the parent module by STRA-338: fn words, fn check_slot_map, fn staging, impl MoePrefillBatch, impl Drop_for_MoePrefillBatch.

#[allow(unused_imports)]
use super::*;

pub(super) fn words<T>(bytes: &[u8], decode: fn([u8; 4]) -> T) -> Result<Box<[T]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|_| Error::HostAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|word| decode(*word)));
    Ok(values.into_boxed_slice())
}
/// The row map must address every one of the `10 * tokens` routed rows exactly once.
pub(super) fn check_slot_map(slot: &[i32], tokens: usize) -> Result<()> {
    let rows = tokens * SELECTED;
    if slot.len() != rows {
        return Err(Error::InvalidQwenShape);
    }
    let mut seen = [false; SELECTED * MOE_BATCH_MAX_TOKENS];
    for &value in slot {
        let index = usize::try_from(value).map_err(|_| Error::InvalidQwenShape)?;
        if index >= rows || std::mem::replace(&mut seen[index], true) {
            return Err(Error::InvalidQwenShape);
        }
    }
    Ok(())
}
pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}

impl MoePrefillBatch<'_> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut result = Ok(());
        if let Some(buffer) = self.status.take() {
            let release = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if release.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, release);
        }
        if let Some(buffer) = self.slots.take() {
            let release = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if release.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, release);
        }
        let modules = std::mem::take(&mut self.modules);
        for module in modules.into_iter().flatten() {
            let release = if self.context.is_poisoned() {
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => {
                        let unload = self.context.driver.api.unload(module);
                        let pop = guard.finish();
                        combine(unload, pop)
                    }
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poisoned.set(true);
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
impl Drop for MoePrefillBatch<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
