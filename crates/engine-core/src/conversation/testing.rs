//! Host-memory implementation of [`StateMemory`] with fault injection, the
//! Rust counterpart of the `CONVERSATION_TEST_TRANSFERS` link-wrapped
//! `cudaMemcpy`/`cudaDeviceSynchronize` of `conversation_validation_test.cpp`.
//! It exercises the real control flow without a device; it is not a claim
//! about hardware-failure recovery.

use super::model::{KvLayer, StateMemory, StateRegion};
use std::collections::HashMap;

#[derive(Default)]
pub struct HostMemory {
    pub regions: HashMap<StateRegion, Vec<u8>>,
    pub ple_prev: [i32; 2],
    /// Calls to `read`/`write` (each is one `cudaMemcpy`), `synchronize`.
    pub copy_calls: usize,
    pub sync_calls: usize,
    /// Fail the n-th (1-based) copy / synchronize; 0 disables.
    pub fail_copy: usize,
    pub fail_sync: usize,
    pub copied_bytes: usize,
    /// Streamed layers' page tables; `reset_streaming_residency` sets -1.
    pub page_tables: HashMap<KvLayer, Vec<i32>>,
    /// Pages of each ring layer (`n_pages`), for `restore_ring`.
    pub ring_pages: HashMap<KvLayer, usize>,
}

impl HostMemory {
    pub fn new() -> Self {
        Self {
            ple_prev: [-1, -1],
            ..Self::default()
        }
    }

    pub fn put(&mut self, region: StateRegion, bytes: Vec<u8>) {
        self.regions.insert(Self::key(region), bytes);
    }

    /// Pooled indexer rows have one storage regardless of residency.
    fn key(region: StateRegion) -> StateRegion {
        match region {
            StateRegion::Kv {
                layer,
                pool: super::model::KvPool::Pooled,
                ..
            } => StateRegion::Kv {
                layer,
                pool: super::model::KvPool::Pooled,
                resident: false,
            },
            other => other,
        }
    }

    pub fn get(&self, region: StateRegion) -> &[u8] {
        &self.regions[&Self::key(region)]
    }

    pub fn get_mut(&mut self, region: StateRegion) -> &mut Vec<u8> {
        self.regions
            .get_mut(&Self::key(region))
            .expect("region exists")
    }

    pub fn reset_counters(&mut self) {
        self.copy_calls = 0;
        self.sync_calls = 0;
        self.fail_copy = 0;
        self.fail_sync = 0;
    }

    fn account(&mut self, n: usize) -> Result<(), String> {
        self.copy_calls += 1;
        if self.copy_calls == self.fail_copy {
            return Err("invalid value".into());
        }
        self.copied_bytes += n;
        Ok(())
    }
}

impl StateMemory for HostMemory {
    fn synchronize(&mut self) -> Result<(), String> {
        self.sync_calls += 1;
        if self.sync_calls == self.fail_sync {
            Err("unknown error".into())
        } else {
            Ok(())
        }
    }

    fn read(&mut self, region: StateRegion, offset: usize, dst: &mut [u8]) -> Result<(), String> {
        self.account(dst.len())?;
        let source = self
            .regions
            .get(&Self::key(region))
            .ok_or("no such region")?;
        let end = offset
            .checked_add(dst.len())
            .filter(|&e| e <= source.len())
            .ok_or("read out of range")?;
        dst.copy_from_slice(&source[offset..end]);
        Ok(())
    }

    fn write(&mut self, region: StateRegion, offset: usize, src: &[u8]) -> Result<(), String> {
        self.account(src.len())?;
        let target = self
            .regions
            .get_mut(&Self::key(region))
            .ok_or("no such region")?;
        let end = offset
            .checked_add(src.len())
            .filter(|&e| e <= target.len())
            .ok_or("write out of range")?;
        target[offset..end].copy_from_slice(src);
        Ok(())
    }

    fn set_ple_prev(&mut self, prev: [i32; 2]) {
        self.ple_prev = prev;
    }

    fn reset_streaming_residency(&mut self, layer: KvLayer) -> Result<(), String> {
        self.page_tables
            .entry(layer)
            .or_default()
            .iter_mut()
            .for_each(|slot| *slot = -1);
        Ok(())
    }

    fn restore_ring(
        &mut self,
        layer: KvLayer,
        _format: i32,
        begin_block: i64,
        end_block: i64,
        n_slots: i64,
    ) -> Result<(), String> {
        let pages = *self.ring_pages.get(&layer).ok_or("not a ring layer")?;
        for pool in [
            super::model::KvPool::K,
            super::model::KvPool::V,
            super::model::KvPool::KScale,
            super::model::KvPool::VScale,
        ] {
            let host = StateRegion::Kv {
                layer,
                pool,
                resident: false,
            };
            let slots = StateRegion::Kv {
                layer,
                pool,
                resident: true,
            };
            let Some(source) = self.regions.get(&host).cloned() else {
                continue;
            };
            if source.is_empty() || !self.regions.contains_key(&slots) {
                continue;
            }
            let page_bytes = source.len() / pages;
            let target = self.regions.get_mut(&slots).expect("checked above");
            for block in begin_block..end_block {
                let from = block as usize * page_bytes;
                let to = (block % n_slots) as usize * page_bytes;
                target[to..to + page_bytes].copy_from_slice(&source[from..from + page_bytes]);
            }
        }
        Ok(())
    }
}
