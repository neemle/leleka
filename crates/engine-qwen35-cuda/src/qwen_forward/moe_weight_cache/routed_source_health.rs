//! Health check of the routed source (failed flag, poisoned context, binding identity) and the cache hooks that count
//! lookups, hits, fills and evictions of permanent-pool entries in the active pool (pinned or adaptive shared).

use super::{Context, Error, ModelBinding, MoeWeightCache, MoeWeightDescriptor, Result, RoutedSourceHealth};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl RoutedSourceHealth<'_, '_> {
    pub(in super::super) fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if self.failed.get() || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

impl MoeWeightCache<'_> {
    pub(super) fn note_permanent_lookup(&mut self, key: MoeWeightDescriptor, hit: bool) {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if (self.pinned.as_ref().is_some_and(|pool| pool.shared.is_some()) || self.adaptive_shared.is_some())
            && let Some(charged) = self.main.get(&key).map(|entry| entry.charged_bytes)
        {
            if hit {
                self.note_permanent_hit(key);
            } else {
                self.note_permanent_fill(key, key.bytes, charged);
            }
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let _ = (key, hit);
    }
    pub(super) fn note_permanent_hit(&mut self, key: MoeWeightDescriptor) {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(shared) = self.pinned.as_mut().and_then(|pool| pool.shared.as_mut()) {
            shared.hit(key);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(shared) = self.adaptive_shared.as_mut() {
            shared.hit(key);
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let _ = key;
    }
    pub(super) fn note_permanent_fill(&mut self, key: MoeWeightDescriptor, read: usize, upload: usize) {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(shared) = self.pinned.as_mut().and_then(|pool| pool.shared.as_mut()) {
            shared.fill(key, read, upload);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(shared) = self.adaptive_shared.as_mut() {
            shared.fill(key, read, upload);
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let _ = (key, read, upload);
    }
    pub(super) fn note_permanent_eviction(&mut self, key: MoeWeightDescriptor, bytes: usize) {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(shared) = self.pinned.as_mut().and_then(|pool| pool.shared.as_mut()) {
            shared.evict(key, bytes);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(shared) = self.adaptive_shared.as_mut() {
            shared.evict(key, bytes);
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let _ = (key, bytes);
    }
}
