//! The lifecycle of `KarPleCache`: admission of the budget and binding, the staging scratch, staging a chunk of PLE
//! rows (hits, misses, packets from the read-ahead or the archive), commit after the device accepted the scatter,
//! and the direct 16-row gather with scatter, decode and finite readback. The cache map changes only in `commit`.

use super::{
    AHEAD_KEEP, AHEAD_THREADS, Ahead, Arc, CACHE_BYTES, Context, DeviceBuffer, Error, GatherPlan, KarPleBinding,
    KarPleCache, KarPleStaged, KarRowPacket, KarRowReader, Lookup, MAX_MISSES, Miss, OUTPUT_BYTES, PLE_ROWS,
    PlannedMiss, Residents, Result, RowMap, SLOTS, UPDATE_RECORD_BYTES, assign_slots, lookup_rows, plan_gather,
    publish_gather, scratch_bytes,
};

impl<'ctx> KarPleCache<'ctx> {
    pub(crate) fn new(context: &'ctx Context<'ctx>, binding: &KarPleBinding) -> Result<Self> {
        let book_bytes = Self::admit_budget(context, binding)?;
        let data = serialize_books(binding, book_bytes)?;
        let cache = context.allocate(CACHE_BYTES).map_err(|_| Error::CudaExecution)?;
        let mut books = context.allocate(book_bytes).map_err(|_| Error::CudaExecution)?;
        books.copy_from(&data).map_err(|_| Error::CudaExecution)?;
        let slots = context.allocate(64).map_err(|_| Error::CudaExecution)?;
        let output = context.allocate(OUTPUT_BYTES).map_err(|_| Error::CudaExecution)?;
        let scratch = Self::allocate_scratch(context)?;
        Ok(Self {
            ahead: Ahead::default(),
            ahead_rows: Vec::new(),
            verified: 0,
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
    // The bytes of the partition books once the whole device footprint fits the budget.
    fn admit_budget(context: &'ctx Context<'ctx>, binding: &KarPleBinding) -> Result<usize> {
        let book_bytes = binding.books().len().checked_mul(8).ok_or(Error::Overflow)?;
        let needed = CACHE_BYTES
            .checked_add(book_bytes)
            .and_then(|n| n.checked_add(64 + OUTPUT_BYTES + scratch_bytes()))
            .ok_or(Error::Overflow)?;
        if context.allocated_bytes().checked_add(needed).is_none_or(|n| n > context.budget_bytes()) {
            return Err(Error::InputAllocation);
        }
        Ok(book_bytes)
    }
    fn allocate_scratch(context: &'ctx Context<'ctx>) -> Result<Vec<DeviceBuffer<'ctx>>> {
        let mut scratch = Vec::new();
        scratch.try_reserve_exact(MAX_MISSES).map_err(|_| Error::InputAllocation)?;
        for misses in 1..=MAX_MISSES {
            scratch.push(context.allocate(misses * UPDATE_RECORD_BYTES).map_err(|_| Error::CudaExecution)?);
        }
        Ok(scratch)
    }
    // The failed flag and the binding/archive/profile identity every staging or gather starts with.
    pub(super) fn admit_binding(&self, binding: &KarPleBinding) -> Result<()> {
        if self.failed {
            return Err(Error::CudaExecution);
        }
        if !binding.matches(&self.binding)
            || &self.archive != binding.archive_digest()
            || &self.profile != binding.profile_digest()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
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
        self.admit_binding(binding)?;
        check_stage_rows(rows)?;
        let stamp = self.age.checked_add(1).ok_or(Error::Overflow)?;
        let Lookup { mut slots, miss_rows, pending } = lookup_rows(&mut self.entries, rows, stamp)?;
        let packets = self.fetch_miss_packets(binding, &miss_rows)?;
        let misses = miss_rows.len();
        let (miss_slot, victims, next_slot) = assign_slots(&self.entries, self.next_slot, SLOTS, stamp, misses)?;
        for (at, miss) in pending {
            slots[at as usize] = miss_slot[miss as usize];
        }
        let (updates, inserts) = encode_staged(&packets, &miss_rows, (&miss_slot, &victims))?;
        Ok(KarPleStaged { updates, slots, inserts, next_slot, stamp })
    }
    // The packet of every missing row: from the read-ahead when it holds the row, else read now.
    fn fetch_miss_packets(&mut self, binding: &KarPleBinding, miss_rows: &[u64]) -> Result<Vec<KarRowPacket>> {
        if miss_rows.is_empty() {
            return Ok(Vec::new());
        }
        self.ahead.collect();
        let mut split = self.take_from_ahead(miss_rows)?;
        if !split.rest_rows.is_empty() {
            let read = binding.read_rows_batch(&split.rest_rows).map_err(super::super::input::binding_error)?;
            if read.len() != split.rest_rows.len() {
                return Err(Error::InvalidDimension);
            }
            for (at, packet) in std::mem::take(&mut split.rest_at).into_iter().zip(read) {
                split.packets[at] = Some(packet);
            }
        }
        verify_ahead_packets(binding, &split, miss_rows.len())?;
        split.packets.into_iter().collect::<Option<Vec<_>>>().ok_or(Error::InvalidDimension)
    }
    // The rows the read-ahead already holds come from it; the others are read now, as before.
    fn take_from_ahead(&mut self, miss_rows: &[u64]) -> Result<AheadSplit> {
        let mut split = AheadSplit::default();
        split.packets.try_reserve_exact(miss_rows.len()).map_err(|_| Error::InputAllocation)?;
        for (at, row) in miss_rows.iter().enumerate() {
            match self.ahead.ready.remove(row) {
                Some(packet) => {
                    split.from_ahead.push((at, *row));
                    split.packets.push(Some(packet));
                }
                None => {
                    split.packets.push(None);
                    split.rest_at.push(at);
                    split.rest_rows.push(*row);
                }
            }
        }
        Ok(split)
    }
    /// Start reading, on a thread of its own, the packets of the PLE `rows` (the sixteen rows of each token of the
    /// chunk after the one being computed) that neither the device cache nor an earlier read-ahead holds. Call it
    /// after `commit` of the current chunk. The result is used by the next `stage_batch`; nothing here can fail a
    /// request.
    pub(in super::super) fn read_ahead(&mut self, binding: &KarPleBinding, rows: &[u64]) {
        if self.failed || rows.is_empty() || !binding.settings().kv.ple_ahead {
            return;
        }
        self.ahead.collect();
        if self.ahead.ready.len() > AHEAD_KEEP {
            self.ahead.ready.clear();
        }
        self.ensure_reader(binding);
        let Some(reader) = self.ahead.reader.clone() else { return };
        let wanted = self.wanted_rows(rows);
        if wanted.is_empty() {
            return;
        }
        self.spawn_ahead(reader, wanted);
    }
    // The archive reader is opened once; a failed open is remembered and not retried.
    fn ensure_reader(&mut self, binding: &KarPleBinding) {
        if self.ahead.reader.is_none() && !self.ahead.reader_failed {
            match binding.row_reader() {
                Ok(reader) => self.ahead.reader = Some(Arc::new(reader)),
                Err(_) => self.ahead.reader_failed = true,
            }
        }
    }
    // The wanted rows are read on a thread of their own; a failed read or spawn leaves the cache as it was.
    fn spawn_ahead(&mut self, reader: Arc<KarRowReader>, wanted: Vec<u64>) {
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
    // The distinct rows neither the device cache nor an earlier read-ahead holds.
    fn wanted_rows(&self, rows: &[u64]) -> Vec<u64> {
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
        wanted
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
    pub(super) fn gather_direct(&mut self, binding: &KarPleBinding, rows: &[u64; 16]) -> Result<Box<[f32]>> {
        self.admit_binding(binding)?;
        let final_age = self.age.checked_add(16).ok_or(Error::Overflow)?;
        // Read/validate every packet before any cache/device mutation. The FD stays in model_binding.
        if rows.iter().any(|r| *r >= PLE_ROWS) {
            return Err(Error::InvalidDimension);
        }
        let packets = self.read_missing_rows(binding, rows)?;
        let GatherPlan { misses: planned, selected, next_slot } =
            plan_gather(&self.entries, self.next_slot, SLOTS, rows)?;
        let (misses, updates) = self.reserve_and_encode(&planned, packets.as_ref().map(|p| &p[..]))?;
        let slot_bytes = slot_table(&selected);
        let (mut output, mut values) = readback_buffers()?;
        // From the first mutating operation onward, any failure permanently invalidates
        // this cache, including a partial scatter; no stale success mapping is reusable.
        let _device_span = super::super::original_serve_profile::span("ple.device");
        if let Err(error) = self.scatter_and_decode(&updates, misses.len(), &slot_bytes, (&mut output, &mut values)) {
            self.failed = true;
            return Err(error);
        }
        publish_gather(&mut self.entries, &planned, rows, self.age);
        self.next_slot = next_slot;
        self.age = final_age;
        Ok(values.into_boxed_slice())
    }
    // The misses of a gather with their packets, room for them in the map and their encoded update records.
    fn reserve_and_encode(
        &mut self,
        planned: &[PlannedMiss],
        packets: Option<&[KarRowPacket]>,
    ) -> Result<(Vec<Miss>, Vec<u8>)> {
        let misses = collect_misses(planned, packets)?;
        let growth = misses.iter().filter(|m| m.victim.is_none()).count();
        self.entries.try_reserve(growth).map_err(|_| Error::InputAllocation)?;
        let updates = encode_updates(&misses)?;
        Ok((misses, updates))
    }
    // The packets of the sixteen rows, read only when the cache lacks one of them.
    fn read_missing_rows(&self, binding: &KarPleBinding, rows: &[u64; 16]) -> Result<Option<[KarRowPacket; 16]>> {
        if rows.iter().all(|r| self.entries.contains_key(r)) {
            return Ok(None);
        }
        let _p = super::super::original_serve_profile::span("ple.read_rows");
        Ok(Some(binding.read_rows(rows).map_err(super::super::input::binding_error)?))
    }
    // Upload the updates, scatter them into the cache, decode the selected slots and read the finite values back.
    fn scatter_and_decode(
        &mut self,
        updates: &[u8],
        misses: usize,
        slot_bytes: &[u8; 64],
        (output, values): (&mut Vec<u8>, &mut Vec<f32>),
    ) -> Result<()> {
        if !updates.is_empty() {
            let device =
                self.scratch.get_mut(misses - 1).filter(|b| b.len() == updates.len()).ok_or(Error::CudaExecution)?;
            device.copy_from(updates).map_err(|_| Error::CudaExecution)?;
            self.context.kar_ple_scatter(&mut self.cache, device, misses as u32).map_err(|_| Error::CudaExecution)?;
        }
        self.slots.copy_from(slot_bytes).map_err(|_| Error::CudaExecution)?;
        self.context
            .kar_ple_decode(&self.cache, &self.slots, &self.books, &mut self.output)
            .map_err(|_| Error::CudaExecution)?;
        self.output.copy_to(output).map_err(|_| Error::CudaExecution)?;
        for word in output.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*word);
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
            values.push(v);
        }
        Ok(())
    }
}
// A chunk names at least one row and every row is inside the archive.
fn check_stage_rows(rows: &[[u64; 16]]) -> Result<()> {
    if rows.is_empty() || rows.iter().flatten().any(|r| *r >= PLE_ROWS) {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}
// The encoded update records and the (row, slot, evicted row) inserts `commit` applies to the mapping.
type StagedUpdate = (Vec<u8>, Vec<(u64, u32, Option<u64>)>);

// The update records of the missed packets and the inserts `commit` applies to the mapping.
fn encode_staged(
    packets: &[KarRowPacket],
    miss_rows: &[u64],
    (miss_slot, victims): (&[u32], &[Option<u64>]),
) -> Result<StagedUpdate> {
    let misses = miss_rows.len();
    let mut updates = Vec::new();
    updates.try_reserve_exact(misses * 56).map_err(|_| Error::InputAllocation)?;
    let mut inserts = Vec::new();
    inserts.try_reserve_exact(misses).map_err(|_| Error::InputAllocation)?;
    for (i, packet) in packets.iter().enumerate() {
        updates.extend_from_slice(&miss_slot[i].to_le_bytes());
        updates.extend_from_slice(packet.payload());
        updates.extend_from_slice(&packet.partition().to_le_bytes());
        inserts.push((miss_rows[i], miss_slot[i], victims[i]));
    }
    Ok((updates, inserts))
}
// The packets of a chunk's missing rows: held[i] is filled from the read-ahead or, later, from a direct read.
#[derive(Default)]
struct AheadSplit {
    packets: Vec<Option<KarRowPacket>>,
    rest_at: Vec<usize>,
    rest_rows: Vec<u64>,
    from_ahead: Vec<(usize, u64)>,
}
// LELEKA_PLE_AHEAD_VERIFY=1: every packet taken from the read-ahead is compared with a direct read of its row
fn verify_ahead_packets(binding: &KarPleBinding, split: &AheadSplit, missed: usize) -> Result<()> {
    if split.from_ahead.is_empty() || !binding.settings().kv.ple_ahead_verify {
        return Ok(());
    }
    let rows: Vec<u64> = split.from_ahead.iter().map(|(_, row)| *row).collect();
    let direct = binding.read_rows_batch(&rows).map_err(super::super::input::binding_error)?;
    for ((at, row), direct) in split.from_ahead.iter().zip(&direct) {
        let held = split.packets[*at].as_ref().ok_or(Error::InvalidDimension)?;
        if held.payload() != direct.payload() || held.partition() != direct.partition() {
            eprintln!("leleka-ple-ahead: MISMATCH row {row}");
            return Err(Error::IdentityMismatch);
        }
    }
    eprintln!(
        "leleka-ple-ahead: {} of {} missed rows came from the read-ahead, all equal to a direct read",
        split.from_ahead.len(),
        missed
    );
    Ok(())
}
fn serialize_books(binding: &KarPleBinding, book_bytes: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(book_bytes).map_err(|_| Error::InputAllocation)?;
    for book in binding.books() {
        for value in book {
            data.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(data)
}
fn slot_table(selected: &[u32; 16]) -> [u8; 64] {
    let mut slot_bytes = [0u8; 64];
    for (i, slot) in selected.iter().enumerate() {
        slot_bytes[i * 4..i * 4 + 4].copy_from_slice(&slot.to_le_bytes());
    }
    slot_bytes
}
fn readback_buffers() -> Result<(Vec<u8>, Vec<f32>)> {
    let mut output = Vec::new();
    output.try_reserve_exact(OUTPUT_BYTES).map_err(|_| Error::InputAllocation)?;
    output.resize(OUTPUT_BYTES, 0);
    let mut values = Vec::new();
    values.try_reserve_exact(2560).map_err(|_| Error::InputAllocation)?;
    Ok((output, values))
}
fn collect_misses(planned: &[PlannedMiss], packets: Option<&[KarRowPacket]>) -> Result<Vec<Miss>> {
    let mut misses = Vec::<Miss>::new();
    misses.try_reserve_exact(planned.len()).map_err(|_| Error::InputAllocation)?;
    for p in planned {
        let packet = &packets.expect("missing rows require packets")[p.at];
        misses.push(Miss {
            row: p.row,
            slot: p.slot,
            victim: p.victim,
            payload: *packet.payload(),
            part: packet.partition(),
        });
    }
    Ok(misses)
}
fn encode_updates(misses: &[Miss]) -> Result<Vec<u8>> {
    let mut updates = Vec::new();
    updates.try_reserve_exact(misses.len() * 56).map_err(|_| Error::InputAllocation)?;
    for m in misses {
        updates.extend_from_slice(&m.slot.to_le_bytes());
        updates.extend_from_slice(&m.payload);
        updates.extend_from_slice(&m.part.to_le_bytes());
    }
    Ok(updates)
}
