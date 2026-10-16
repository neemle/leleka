//! One explicit experimental loaded provider, on its CUDA owner thread.
//! Cache mappings publish only after synchronized scatter + decode + finite readback.
#![allow(dead_code)]
use super::contract::{Error, Result};
use crate::model_binding::qwen4exp_input::{BindingIdentity, PLE_ROWS};
use crate::model_binding::qwen4exp_kar_ple::KarPleBinding;
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::collections::HashMap;
const CACHE_BYTES: usize = 64 * 1024 * 1024;
const SLOTS: u32 = (CACHE_BYTES / 64) as u32;
const OUTPUT_BYTES: usize = 16 * 160 * 4;
#[derive(Clone, Copy)]
struct Entry {
    slot: u32,
    age: u64,
}
struct Miss {
    row: u64,
    slot: u32,
    victim: Option<u64>,
    payload: [u8; 50],
    part: u16,
}
pub(crate) struct KarPleCache<'ctx> {
    context: &'ctx Context<'ctx>,
    cache: DeviceBuffer<'ctx>,
    books: DeviceBuffer<'ctx>,
    slots: DeviceBuffer<'ctx>,
    output: DeviceBuffer<'ctx>,
    binding: BindingIdentity,
    archive: [u8; 32],
    profile: [u8; 32],
    entries: HashMap<u64, Entry>,
    next_slot: u32,
    age: u64,
    failed: bool,
}
impl<'ctx> KarPleCache<'ctx> {
    pub(crate) fn new(context: &'ctx Context<'ctx>, binding: &KarPleBinding) -> Result<Self> {
        let book_bytes = binding
            .books()
            .len()
            .checked_mul(8)
            .ok_or(Error::Overflow)?;
        let needed = CACHE_BYTES
            .checked_add(book_bytes)
            .and_then(|n| n.checked_add(64 + OUTPUT_BYTES + 16 * 56))
            .ok_or(Error::Overflow)?;
        if context
            .allocated_bytes()
            .checked_add(needed)
            .is_none_or(|n| n > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(book_bytes)
            .map_err(|_| Error::InputAllocation)?;
        for book in binding.books() {
            for value in book {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        let cache = context
            .allocate(CACHE_BYTES)
            .map_err(|_| Error::CudaExecution)?;
        let mut books = context
            .allocate(book_bytes)
            .map_err(|_| Error::CudaExecution)?;
        books.copy_from(&data).map_err(|_| Error::CudaExecution)?;
        let slots = context.allocate(64).map_err(|_| Error::CudaExecution)?;
        let output = context
            .allocate(OUTPUT_BYTES)
            .map_err(|_| Error::CudaExecution)?;
        Ok(Self {
            context,
            cache,
            books,
            slots,
            output,
            binding: binding.identity(),
            archive: *binding.archive_digest(),
            profile: *binding.profile_digest(),
            entries: HashMap::new(),
            next_slot: 0,
            age: 0,
            failed: false,
        })
    }
    pub(super) fn context_matches(&self, context: &Context<'_>) -> bool {
        std::ptr::eq(self.context, context)
    }
    pub(super) fn gather(
        &mut self,
        binding: &KarPleBinding,
        rows: &[u64; 16],
    ) -> Result<Box<[f32]>> {
        if self.failed {
            return Err(Error::CudaExecution);
        }
        if !binding.matches(&self.binding)
            || &self.archive != binding.archive_digest()
            || &self.profile != binding.profile_digest()
        {
            return Err(Error::IdentityMismatch);
        }
        let final_age = self.age.checked_add(16).ok_or(Error::Overflow)?;
        // Read/validate every packet before any cache/device mutation. The FD stays in model_binding.
        if rows.iter().any(|r| *r >= PLE_ROWS) {
            return Err(Error::InvalidDimension);
        }
        let packets = if rows.iter().any(|r| !self.entries.contains_key(r)) {
            Some(
                binding
                    .read_rows(rows)
                    .map_err(super::input::binding_error)?,
            )
        } else {
            None
        };
        let mut misses = Vec::<Miss>::new();
        misses
            .try_reserve_exact(16)
            .map_err(|_| Error::InputAllocation)?;
        let mut selected = [0u32; 16];
        let mut next_slot = self.next_slot;
        for (i, row) in rows.iter().enumerate() {
            if let Some(entry) = self.entries.get(row) {
                selected[i] = entry.slot;
                continue;
            }
            if let Some(miss) = misses.iter().find(|m| m.row == *row) {
                selected[i] = miss.slot;
                continue;
            }
            let (slot, victim) = if next_slot < SLOTS {
                let slot = next_slot;
                next_slot += 1;
                (slot, None)
            } else {
                let (victim, entry) = self
                    .entries
                    .iter()
                    .filter(|(r, _)| {
                        !rows.contains(r) && !misses.iter().any(|m| m.victim == Some(**r))
                    })
                    .min_by_key(|(_, e)| e.age)
                    .ok_or(Error::InvalidDimension)?;
                (entry.slot, Some(*victim))
            };
            selected[i] = slot;
            let packet = &packets.as_ref().expect("missing rows require packets")[i];
            misses.push(Miss {
                row: *row,
                slot,
                victim,
                payload: *packet.payload(),
                part: packet.partition(),
            });
        }
        let growth = misses.iter().filter(|m| m.victim.is_none()).count();
        self.entries
            .try_reserve(growth)
            .map_err(|_| Error::InputAllocation)?;
        let mut updates = Vec::new();
        updates
            .try_reserve_exact(misses.len() * 56)
            .map_err(|_| Error::InputAllocation)?;
        for m in &misses {
            updates.extend_from_slice(&m.slot.to_le_bytes());
            updates.extend_from_slice(&m.payload);
            updates.extend_from_slice(&m.part.to_le_bytes());
        }
        let mut slot_bytes = [0u8; 64];
        for (i, slot) in selected.iter().enumerate() {
            slot_bytes[i * 4..i * 4 + 4].copy_from_slice(&slot.to_le_bytes());
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(OUTPUT_BYTES)
            .map_err(|_| Error::InputAllocation)?;
        output.resize(OUTPUT_BYTES, 0);
        let mut values = Vec::new();
        values
            .try_reserve_exact(2560)
            .map_err(|_| Error::InputAllocation)?;
        // From the first mutating operation onward, any failure permanently invalidates
        // this cache, including a partial scatter; no stale success mapping is reusable.
        let completed = (|| {
            if !updates.is_empty() {
                let mut device = self
                    .context
                    .allocate(updates.len())
                    .map_err(|_| Error::CudaExecution)?;
                device
                    .copy_from(&updates)
                    .map_err(|_| Error::CudaExecution)?;
                self.context
                    .kar_ple_scatter(&mut self.cache, &device, misses.len() as u32)
                    .map_err(|_| Error::CudaExecution)?;
                device.release().map_err(|_| Error::CudaExecution)?;
            }
            self.slots
                .copy_from(&slot_bytes)
                .map_err(|_| Error::CudaExecution)?;
            self.context
                .kar_ple_decode(&self.cache, &self.slots, &self.books, &mut self.output)
                .map_err(|_| Error::CudaExecution)?;
            self.output
                .copy_to(&mut output)
                .map_err(|_| Error::CudaExecution)?;
            for word in output.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*word);
                if !v.is_finite() {
                    return Err(Error::NonFinite);
                }
                values.push(v);
            }
            Ok(())
        })();
        if let Err(error) = completed {
            self.failed = true;
            return Err(error);
        }
        for m in misses {
            if let Some(victim) = m.victim {
                self.entries.remove(&victim);
            }
            self.entries.insert(
                m.row,
                Entry {
                    slot: m.slot,
                    age: 0,
                },
            );
        }
        for (i, row) in rows.iter().enumerate() {
            self.entries
                .get_mut(row)
                .expect("completed batch mapping")
                .age = self.age + i as u64 + 1;
        }
        self.next_slot = next_slot;
        self.age = final_age;
        Ok(values.into_boxed_slice())
    }
}

/// Row-level parity probe against the Original's `strata_next_kar_ple_probe`
/// (gpu/kar/src/kar_ple_cpu_probe.cpp). Test-only: it admits a plain file path
/// through the same `VerifiedKarPleArtifact::verify` + pinned profile as
/// production, but does not touch the sealed-fd admission.
#[cfg(all(test, target_os = "linux"))]
mod row_parity_probe {
    use super::*;
    use crate::model_binding::qwen4exp_kar_ple::pinned_profile;
    use leleka_cuda_driver::Driver;
    use leleka_model_format::kar::{KarInspection, VerifiedKarPleArtifact};
    use std::io::Write;

    fn fnv(values: &[f32]) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        for v in values {
            for b in v.to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        hash
    }

    #[test]
    #[ignore = "reads the real 55 GB KAR archive and uses the GPU; set LELEKA_PLE_PROBE_ARCHIVE and LELEKA_PLE_PROBE_ROWS"]
    fn dump_decoded_rows_for_original_comparison() {
        let archive = std::env::var("LELEKA_PLE_PROBE_ARCHIVE").expect("archive path");
        let rows_path = std::env::var("LELEKA_PLE_PROBE_ROWS").expect("rows file");
        let mut rows: Vec<u64> = std::fs::read_to_string(rows_path)
            .expect("rows file readable")
            .split_whitespace()
            .map(|t| t.parse().expect("row number"))
            .collect();
        let wanted = rows.len();
        while rows.len() % 16 != 0 {
            rows.push(*rows.last().unwrap());
        }
        let file = std::fs::File::open(archive).expect("archive opens");
        let inspection = KarInspection::inspect(file).expect("inspect");
        let artifact =
            VerifiedKarPleArtifact::verify(inspection.into_owner_controlled(), pinned_profile().unwrap())
                .expect("pinned verify");
        let identity = BindingIdentity::test_identity();
        let binding = KarPleBinding::new(&identity, artifact).expect("binding");
        let driver = Driver::load().expect("driver");
        let device = driver.device(0).expect("device0");
        let context = device.create_context(2usize << 30).expect("context");
        let mut cache = KarPleCache::new(&context, &binding).expect("cache");
        let mut dump = std::env::var("LELEKA_PLE_PROBE_DUMP")
            .ok()
            .map(|p| std::fs::File::create(p).expect("dump file"));
        let mut done = 0;
        for chunk in rows.chunks_exact(16) {
            let batch: [u64; 16] = chunk.try_into().unwrap();
            let values = cache.gather(&binding, &batch).expect("gather");
            for (i, row) in batch.iter().enumerate() {
                if done + i < wanted {
                    println!("row={} fnv1a64={:016x}", row, fnv(&values[i * 160..(i + 1) * 160]));
                }
            }
            if let Some(dump) = dump.as_mut() {
                for v in values.iter() {
                    dump.write_all(&v.to_le_bytes()).unwrap();
                }
            }
            done += 16;
        }
    }
}
