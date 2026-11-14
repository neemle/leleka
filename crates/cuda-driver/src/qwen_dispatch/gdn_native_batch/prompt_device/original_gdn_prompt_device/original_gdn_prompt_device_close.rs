//! Teardown of the original GDN prompt device: releases history, scratch, stage module, tensor-core state and batch
//! owner; on a poisoned context buffers are leaked instead of freed, and a failed close poisons the context.

use super::{Context, DeviceBuffer, Error, GdnPrefillBatch, KernelModule, OriginalGdnPromptDevice, Result, combine};

/// Releases one buffer, or leaks it when the context is poisoned (nothing may be freed against an uncertain one).
fn release_buffer(context: &Context<'_>, b: DeviceBuffer<'_>) -> Result<()> {
    if context.is_poisoned() {
        std::mem::forget(b);
        Err(Error::ContextPoisoned)
    } else {
        b.release()
    }
}

impl<'ctx> OriginalGdnPromptDevice<'ctx> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for b in self.history.iter_mut().filter_map(Option::take).chain(self.scratch.take()) {
            result = combine(result, release_buffer(self.context, b));
        }
        if let Some(m) = self.stage.take() {
            result = combine(result, self.release_stage(m));
        }
        result = combine(result, self.release_tensor_core());
        if let Some(b) = self.batch.take() {
            result = combine(result, self.release_batch(b));
        }
        if result.is_err() {
            self.context.poison();
            self.context.retain_driver()
        }
        result
    }
    pub(super) fn release_stage(&self, m: KernelModule) -> Result<()> {
        if self.context.is_poisoned() {
            std::mem::forget(m);
            return Err(Error::ContextPoisoned);
        }
        match self.context.enter() {
            Ok(g) => combine(m.close(), g.finish()),
            Err(e) => {
                std::mem::forget(m);
                Err(e)
            }
        }
    }
    fn release_batch(&self, b: GdnPrefillBatch<'ctx>) -> Result<()> {
        if self.context.is_poisoned() {
            std::mem::forget(b);
            Err(Error::ContextPoisoned)
        } else {
            b.close()
        }
    }
}
