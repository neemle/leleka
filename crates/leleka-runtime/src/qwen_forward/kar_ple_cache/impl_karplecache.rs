//! Moved out of the parent module by STRA-338: impl KarPleCache.

#[allow(unused_imports)]
use super::*;

impl<'ctx> KarPleCache<'ctx> {
    pub(crate) fn new(context: &'ctx Context<'ctx>, binding: &KarPleBinding) -> Result<Self> {
        let book_bytes = binding
            .books()
            .len()
            .checked_mul(8)
            .ok_or(Error::Overflow)?;
        let needed = CACHE_BYTES
            .checked_add(book_bytes)
            .and_then(|n| n.checked_add(64 + OUTPUT_BYTES + scratch_bytes()))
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
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(MAX_MISSES)
            .map_err(|_| Error::InputAllocation)?;
        for misses in 1..=MAX_MISSES {
            scratch.push(
                context
                    .allocate(misses * UPDATE_RECORD_BYTES)
                    .map_err(|_| Error::CudaExecution)?,
            );
        }
        Ok(Self {
            ahead: Ahead::default(),
            context,
            cache,
            books,
            slots,
            output,
            scratch,
            binding: binding.identity(),
            archive: *binding.archive_digest(),
            profile: *binding.profile_digest(),
            entries: Residents::default(),
            next_slot: 0,
            age: 0,
            failed: false,
        })
    }
    pub(in super::super) fn context_matches(&self, context: &Context<'_>) -> bool {
        std::ptr::eq(self.context, context)
    }
    /// The device cache and the partition books, for `OriginalPromptDevice::initialize_staged`.
    pub(in super::super) fn device_parts(&mut self) -> (&mut DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>) {
        (&mut self.cache, &self.books)
    }
    /// A device failure after `stage_batch` may have scattered into the cache: no mapping is trusted again.
    pub(in super::super) fn invalidate(&mut self) {
        self.failed = true;
    }
    /// `gather` for every PLE row of a chunk at once, on the device. Nothing is gathered here: this resolves each of
    /// the `rows.len() * 16` rows to a cache slot (reading the archive packets of the rows the cache lacks, in
    /// parallel), assigns slots to the misses (free slots first, then the least recently used rows the chunk does
    /// not use) and returns the update records and slot table the driver scatters and decodes with. The decoded
    /// value of a row depends only on its packet, so the placement never changes a value. The mapping changes
    /// (`commit`) happen only after the device accepted the chunk.
    pub(in super::super) fn stage_batch(
        &mut self,
        binding: &KarPleBinding,
        rows: &[[u64; 16]],
    ) -> Result<KarPleStaged> {
        if self.failed {
            return Err(Error::CudaExecution);
        }
        if !binding.matches(&self.binding)
            || &self.archive != binding.archive_digest()
            || &self.profile != binding.profile_digest()
        {
            return Err(Error::IdentityMismatch);
        }
        if rows.is_empty() || rows.iter().flatten().any(|r| *r >= PLE_ROWS) {
            return Err(Error::InvalidDimension);
        }
        let stamp = self.age.checked_add(1).ok_or(Error::Overflow)?;
        let Lookup {
            mut slots,
            miss_rows,
            pending,
        } = lookup_rows(&mut self.entries, rows, stamp)?;
        let packets = if miss_rows.is_empty() {
            Vec::new()
        } else {
            self.ahead.collect();
            // the rows the read-ahead already holds come from it; the others are read now, as before
            let mut packets = Vec::<Option<KarRowPacket>>::new();
            packets
                .try_reserve_exact(miss_rows.len())
                .map_err(|_| Error::InputAllocation)?;
            let mut rest_at = Vec::<usize>::new();
            let mut rest_rows = Vec::<u64>::new();
            let mut from_ahead = Vec::<(usize, u64)>::new();
            for (at, row) in miss_rows.iter().enumerate() {
                match self.ahead.ready.remove(row) {
                    Some(packet) => {
                        from_ahead.push((at, *row));
                        packets.push(Some(packet));
                    }
                    None => {
                        packets.push(None);
                        rest_at.push(at);
                        rest_rows.push(*row);
                    }
                }
            }
            if !rest_rows.is_empty() {
                let read = binding
                    .read_rows_batch(&rest_rows)
                    .map_err(super::super::input::binding_error)?;
                if read.len() != rest_rows.len() {
                    return Err(Error::InvalidDimension);
                }
                for (at, packet) in rest_at.into_iter().zip(read) {
                    packets[at] = Some(packet);
                }
            }
            // LELEKA_PLE_AHEAD_VERIFY=1: every packet taken from the read-ahead is compared with a direct read of its row
            if !from_ahead.is_empty() && std::env::var("LELEKA_PLE_AHEAD_VERIFY").is_ok_and(|v| v == "1") {
                let rows: Vec<u64> = from_ahead.iter().map(|(_, row)| *row).collect();
                let direct = binding
                    .read_rows_batch(&rows)
                    .map_err(super::super::input::binding_error)?;
                for ((at, row), direct) in from_ahead.iter().zip(&direct) {
                    let held = packets[*at].as_ref().ok_or(Error::InvalidDimension)?;
                    if held.payload() != direct.payload() || held.partition() != direct.partition() {
                        eprintln!("leleka-ple-ahead: MISMATCH row {row}");
                        return Err(Error::IdentityMismatch);
                    }
                }
                eprintln!("leleka-ple-ahead: {} of {} missed rows came from the read-ahead, all equal to a direct read", from_ahead.len(), miss_rows.len());
            }
            packets
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or(Error::InvalidDimension)?
        };
        let misses = miss_rows.len();
        let (miss_slot, victims, next_slot) =
            assign_slots(&self.entries, self.next_slot, SLOTS, stamp, misses)?;
        for (at, miss) in pending {
            slots[at as usize] = miss_slot[miss as usize];
        }
        let mut updates = Vec::new();
        updates
            .try_reserve_exact(misses * 56)
            .map_err(|_| Error::InputAllocation)?;
        let mut inserts = Vec::new();
        inserts
            .try_reserve_exact(misses)
            .map_err(|_| Error::InputAllocation)?;
        for (i, packet) in packets.iter().enumerate() {
            updates.extend_from_slice(&miss_slot[i].to_le_bytes());
            updates.extend_from_slice(packet.payload());
            updates.extend_from_slice(&packet.partition().to_le_bytes());
            inserts.push((miss_rows[i], miss_slot[i], victims[i]));
        }
        Ok(KarPleStaged {
            updates,
            slots,
            inserts,
            next_slot,
            stamp,
        })
    }
    /// Start reading, on a thread of its own, the packets of the PLE `rows` (the sixteen rows of each token of the
    /// chunk after the one being computed) that neither the device cache nor an earlier read-ahead holds. Call it
    /// after `commit` of the current chunk. The result is used by the next `stage_batch`; nothing here can fail a request.
    pub(in super::super) fn read_ahead(&mut self, binding: &KarPleBinding, rows: &[u64]) {
        if self.failed || rows.is_empty() || !ahead_enabled() {
            return;
        }
        self.ahead.collect();
        if self.ahead.ready.len() > AHEAD_KEEP {
            self.ahead.ready.clear();
        }
        if self.ahead.reader.is_none() && !self.ahead.reader_failed {
            match binding.row_reader() {
                Ok(reader) => self.ahead.reader = Some(Arc::new(reader)),
                Err(_) => self.ahead.reader_failed = true,
            }
        }
        let Some(reader) = self.ahead.reader.clone() else { return };
        let mut seen = RowMap::<()>::default();
        let mut wanted = Vec::<u64>::new();
        for &row in rows {
            if row >= PLE_ROWS || self.entries.contains_key(&row) || self.ahead.ready.contains_key(&row) {
                continue;
            }
            if seen.insert(row, ()).is_none() {
                wanted.push(row);
            }
        }
        if wanted.is_empty() {
            return;
        }
        let spawned = std::thread::Builder::new().name("ple-ahead".into()).spawn(move || {
            match reader.read_rows(&wanted, AHEAD_THREADS) {
                Ok(packets) if packets.len() == wanted.len() => wanted.into_iter().zip(packets).collect(),
                _ => Vec::new(),
            }
        });
        if let Ok(handle) = spawned {
            self.ahead.pending = Some(handle);
        }
    }
    /// Publish the mapping of a chunk the device decoded and found finite.
    pub(in super::super) fn commit(&mut self, staged: KarPleStaged) {
        for (_, _, victim) in &staged.inserts {
            if let Some(victim) = victim {
                self.entries.remove(victim);
            }
        }
        for (row, slot, _) in staged.inserts {
            self.entries.insert(row, slot, staged.stamp);
        }
        self.next_slot = staged.next_slot;
        self.age = staged.stamp;
    }
    pub(in super::super) fn gather(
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
            let _p = super::super::original_serve_profile::span("ple.read_rows");
            Some(
                binding
                    .read_rows(rows)
                    .map_err(super::super::input::binding_error)?,
            )
        } else {
            None
        };
        let GatherPlan {
            misses: planned,
            selected,
            next_slot,
        } = plan_gather(&self.entries, self.next_slot, SLOTS, rows)?;
        let mut misses = Vec::<Miss>::new();
        misses
            .try_reserve_exact(planned.len())
            .map_err(|_| Error::InputAllocation)?;
        for p in &planned {
            let packet = &packets.as_ref().expect("missing rows require packets")[p.at];
            misses.push(Miss {
                row: p.row,
                slot: p.slot,
                victim: p.victim,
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
        let _device_span = super::super::original_serve_profile::span("ple.device");
        let completed = (|| {
            if !updates.is_empty() {
                let device = self
                    .scratch
                    .get_mut(misses.len() - 1)
                    .filter(|b| b.len() == updates.len())
                    .ok_or(Error::CudaExecution)?;
                device
                    .copy_from(&updates)
                    .map_err(|_| Error::CudaExecution)?;
                self.context
                    .kar_ple_scatter(&mut self.cache, device, misses.len() as u32)
                    .map_err(|_| Error::CudaExecution)?;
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
        publish_gather(&mut self.entries, &planned, rows, self.age);
        self.next_slot = next_slot;
        self.age = final_age;
        Ok(values.into_boxed_slice())
    }
}
