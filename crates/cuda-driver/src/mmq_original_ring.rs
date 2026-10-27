//! Literal Original ordinary-walk copy ring, prefill.cpp1693–1830. The actual
//! arena row loan, registered source bank and all stable ABI owners outlive work.
use super::*;
use crate::ffi::original_enqueue::{Api, Command};
use crate::original_gpu_schedule::{
    OriginalEventKind, OriginalGpuEvent, OriginalGpuStream, OriginalStreamKind,
};
use leleka_model_format::qwen4exp::{ResidentExpertBankSpan, TensorRole};
use std::rc::Rc;
#[path = "mmq_original_host_stage.rs"]
mod host_stage;
/// `LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA=1` (EXPERIMENTAL, diagnostic, wrong outputs): the copy ring issues no
/// expert copies, so a profile shows the ring's compute alone. Never set in serving.
fn skip_expert_dma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA").is_some_and(|v| v == "1"))
}
use host_stage::{HostStage, Job};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "mmq_original_chunk_stream.rs"]
mod chunk_stream;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use chunk_stream::{ChunkStream, Entry as StreamEntry};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use chunk_stream::prefetch_point;
#[cfg(not(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
pub(crate) fn prefetch_point() {}
#[cfg(not(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
struct ChunkStream;
#[cfg(not(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
impl ChunkStream {
    fn entry(&self, _: u8, _: u32) -> Option<usize> {
        None
    }
    fn next_layer_is(&self, _: u8) -> bool {
        false
    }
    fn entry_matches(&self, _: usize, _: [&[u8]; 3]) -> bool {
        false
    }
    fn acquire(&mut self, _: usize, _: usize) -> Result<(ffi::BufferHandle, usize)> {
        Err(Error::UnsupportedPlatform)
    }
    fn consumed(&mut self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    fn finish_layer(&mut self, _: u8, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    fn stop(&mut self) -> Result<()> {
        Ok(())
    }
}
const COMMAND_CAP: usize = 2048;
trait RingArena: GroupArena {
    fn stage_slots(&self) -> Result<usize>;
    fn stage_span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)>;
    fn cache_span(&self, layer: usize, expert: usize)
    -> Result<Option<(ffi::BufferHandle, usize)>>;
    fn matches_context(&self, c: &Context<'_>) -> bool;
}
impl RingArena for crate::OriginalDeviceGrRead<'_, '_, '_> {
    fn stage_slots(&self) -> Result<usize> {
        self.lease().copy_ring_slots()
    }
    fn stage_span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)> {
        self.lease().copy_ring_span(index)
    }
    fn cache_span(&self, l: usize, e: usize) -> Result<Option<(ffi::BufferHandle, usize)>> {
        self.lease().cache_expert_span(l, e)
    }
    fn matches_context(&self, c: &Context<'_>) -> bool {
        self.context_matches(c) && !self.lease().is_failed()
    }
}
struct Slot {
    span: ffi::BufferHandle,
    bytes: usize,
    live: bool,
    gathered: bool,
}
struct Events<'ctx> {
    copied: Option<OriginalGpuEvent<'ctx>>,
    used: Option<OriginalGpuEvent<'ctx>>,
}
/// EXPERIMENTAL diagnostic (STRA-235): drain the copy stream after every expert DMA (`Copies`) and / or the compute stream after
/// every queued MMQ command (`Commands`) of the prompt copy ring: less overlap between copies, kernels and the host's lookahead.
/// `LELEKA_RING_SERIALIZE=1` switches both on; so does the existence of the file named by `LELEKA_RING_SERIALIZE_FILE`; the files
/// named by `LELEKA_RING_SERIALIZE_COPY_FILE` / `LELEKA_RING_SERIALIZE_CMD_FILE` switch one side each. The files are looked at
/// most every 250 ms, so an A/B can switch arms inside one engine. Same work, same order; slower. Off by default.
#[derive(Clone, Copy)]
enum Drain {
    Copies,
    Commands,
}
fn serialize_ring(which: Drain) -> bool {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static PATHS: std::sync::OnceLock<[Option<std::path::PathBuf>; 3]> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(u64::MAX);
    static PRESENT: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];
    if *FIXED.get_or_init(|| std::env::var_os("LELEKA_RING_SERIALIZE").is_some_and(|v| v != "0")) {
        return true;
    }
    let paths = PATHS.get_or_init(|| {
        ["LELEKA_RING_SERIALIZE_FILE", "LELEKA_RING_SERIALIZE_COPY_FILE", "LELEKA_RING_SERIALIZE_CMD_FILE"]
            .map(|name| std::env::var_os(name).map(std::path::PathBuf::from))
    });
    if paths.iter().all(Option::is_none) {
        return false;
    }
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST_MS.load(Relaxed);
    if last == u64::MAX || now.saturating_sub(last) >= 250 {
        LAST_MS.store(now, Relaxed);
        for (path, present) in paths.iter().zip(&PRESENT) {
            present.store(path.as_ref().is_some_and(|p| p.exists()), Relaxed);
        }
    }
    let both = PRESENT[0].load(Relaxed);
    both || PRESENT[match which {
        Drain::Copies => 1,
        Drain::Commands => 2,
    }]
    .load(Relaxed)
}

/// Persistent Original Prefill copy/compute streams and copied/used event arrays.
/// The caller supplies the actual physical arena's ring count, not a guessed
/// device/queue capacity. Its exclusive borrow spans every whole layer drain.
pub struct OriginalMmqCopySchedule<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Option<Rc<Api>>,
    copy: Option<OriginalGpuStream<'ctx>>,
    compute: Option<OriginalGpuStream<'ctx>>,
    events: Vec<Events<'ctx>>,
    failed: bool,
    closed: bool,
    host_metadata_outside: usize,
    /// prefill.cpp's `Stager` for experts that are not page-locked (a pageable, file-mapped bank): created on
    /// first use, with one completion event per page-locked buffer.
    host: Option<HostStage>,
    host_events: Vec<OriginalGpuEvent<'ctx>>,
    /// prefill.cpp's `stream_all` issuer for the current prompt chunk (`begin_prompt_stream`), its bank and
    /// raw per-slot events.
    stream: Option<ChunkStream>,
    stream_bank: Option<Rc<crate::MappedExpertBank<'ctx>>>,
    stream_events: Vec<usize>,
    stream_started: Option<std::time::Instant>,
    /// The per-layer status words, kept between layers: a cuMemFree per layer would synchronize the whole device
    /// (the copy stream included) and wait for every queued expert copy. `(bytes, buffer)`.
    status_pool: Option<(usize, DeviceBuffer<'ctx>)>,
}
impl Context<'_> {
    pub fn original_mmq_copy_schedule(&self, slots: usize) -> Result<OriginalMmqCopySchedule<'_>> {
        if !(8..=512).contains(&slots) {
            return Err(Error::InvalidProjectionShape);
        }
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let mut owner = OriginalMmqCopySchedule {
            context: self,
            api: None,
            copy: None,
            compute: None,
            events: Vec::new(),
            failed: false,
            closed: false,
            host_metadata_outside: 0,
            host: None,
            host_events: Vec::new(),
            stream: None,
            stream_bank: None,
            stream_events: Vec::new(),
            stream_started: None,
            status_pool: None,
        };
        let result = (|| {
            owner
                .events
                .try_reserve_exact(slots)
                .map_err(|_| Error::HostAllocation)?;
            if owner.metadata_bytes()? > 16 * 1024 * 1024 {
                return Err(Error::BudgetExceeded);
            }
            owner.api = Some(Rc::new(Api::load()?));
            owner.copy = Some(self.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
            owner.compute = Some(self.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
            for _ in 0..slots {
                owner.events.push(Events {
                    copied: None,
                    used: None,
                });
                let e = owner.events.last_mut().ok_or(Error::ContextPoisoned)?;
                e.copied = Some(self.original_gpu_event(OriginalEventKind::Completion)?);
                e.used = Some(self.original_gpu_event(OriginalEventKind::Completion)?);
            }
            // Opaque driver stream/event residency is not called zero bytes;
            // physical headroom is queried after creation before profile fills.
            if self
                .allocated_bytes()
                .checked_add(128 * 1024 * 1024)
                .is_none_or(|n| n > self.budget)
                || self.memory_info()?.0 < 128 * 1024 * 1024
            {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(primary) = result {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
}
impl<'ctx> OriginalMmqCopySchedule<'ctx> {
    /// Byte accounting only: the real caller computes retained bank, source
    /// vector and current router-layer capacities before this exclusive loan.
    pub fn retain_host_metadata_charge(&mut self, bytes: usize) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if self
            .metadata_bytes()?
            .checked_add(bytes)
            .is_none_or(|n| n > 16 << 20)
        {
            return Err(Error::BudgetExceeded);
        }
        self.host_metadata_outside = bytes;
        Ok(())
    }
    pub fn ring_slots(&self) -> usize {
        self.events.len()
    }
    /// Whether a prompt-chunk expert stream is active.
    pub fn prompt_stream_active(&self) -> bool {
        self.stream.is_some()
    }
    /// prefill.cpp `stream_all` for the rest of this prompt chunk, from `first` (a layer about to run its
    /// MoE) to the last layer: an issuer thread copies every expert the arena cache does not hold, layer by
    /// layer in id order, from the page-locked `bank` into this arena's copy ring, at most `inflight` copies
    /// queued at a time. Only for a registered bank (a pageable one is staged by the ring's `HostStage`).
    /// The caller ends the stream (`end_prompt_stream`) before the row lease or the bank go, on every path.
    pub fn begin_prompt_stream(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        first: u8,
        bytes_per_second: f64,
    ) -> Result<()> {
        self.begin_stream_inner(read, bank, first, bytes_per_second)
    }
    #[cfg(not(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
    fn begin_stream_inner(
        &mut self,
        _: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        _: &Rc<crate::MappedExpertBank<'ctx>>,
        _: u8,
        _: f64,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    #[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
    fn begin_stream_inner(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        first: u8,
        bytes_per_second: f64,
    ) -> Result<()> {
        use crate::ffi::original_stager::Api as StagerApi;
        self.validate_context(self.context)?;
        if self.stream.is_some() || bank.pageable() || !bank.cache_context_matches(self.context) || first >= 48
            || !read.context_matches(self.context)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let lease = read.lease();
        let ring = lease.copy_ring_slots()?;
        let mut targets = Vec::new();
        targets.try_reserve_exact(ring).map_err(|_| Error::HostAllocation)?;
        for index in 0..ring {
            targets.push(lease.copy_ring_span(index)?);
        }
        let aligned_copy = crate::mapped_expert_bank::aligned_copy_enabled();
        let mut entries = Vec::new();
        entries
            .try_reserve_exact((48 - usize::from(first)) * 512)
            .map_err(|_| Error::HostAllocation)?;
        for layer in first..48 {
            for expert in 0..512u32 {
                if lease.cache_expert_span(usize::from(layer), expert as usize)?.is_some() {
                    continue;
                }
                let exact = bank.expert_pieces(layer, expert)?;
                let slot_bytes = targets.iter().map(|t| t.1).min().unwrap_or(0);
                // page-aligned supersets side by side at page offsets when they fit the slot (claude/ledger), else the
                // exact pieces back to back
                let mut entry = None;
                if aligned_copy {
                    let sup = bank.expert_pieces_aligned(layer, expert)?;
                    let mut dest = [0usize; 3];
                    let mut at = [0usize; 3];
                    let mut off = 0usize;
                    for i in 0..3 {
                        dest[i] = off;
                        at[i] = off + sup[i].2;
                        off += sup[i].1.div_ceil(4096) * 4096;
                    }
                    if off <= slot_bytes {
                        entry = Some(StreamEntry {
                            layer, expert, pieces: [(sup[0].0, sup[0].1), (sup[1].0, sup[1].1), (sup[2].0, sup[2].1)],
                            exact, dest, at,
                        });
                    }
                }
                let entry = match entry {
                    Some(e) => e,
                    None => {
                        let bytes: usize = exact.iter().map(|p| p.1).sum();
                        if bytes > slot_bytes {
                            return Err(Error::InvalidSize);
                        }
                        let dest = [0, exact[0].1, exact[0].1 + exact[1].1];
                        StreamEntry { layer, expert, pieces: exact, exact, dest, at: dest }
                    }
                };
                entries.push(entry);
            }
        }
        let api = StagerApi::load()?;
        let guard = self.context.enter()?;
        let mut events = Vec::new();
        let stats = std::env::var_os("LELEKA_PREFILL_COPY_STATS").is_some_and(|v| v == "1");
        let per_slot = if stats { 3 } else { 2 };
        let created = (|| -> Result<()> {
            events.try_reserve_exact(per_slot * ring).map_err(|_| Error::HostAllocation)?;
            for i in 0..per_slot * ring {
                // with the statistics on, `copied` (first block) and `start` (third block) carry timestamps
                events.push(if stats && (i < ring || i >= 2 * ring) { api.event_create_timing()? } else { api.event_create()? });
            }
            Ok(())
        })();
        let pop = guard.finish();
        if let Err(primary) = combine(created, pop) {
            let guard = self.context.enter()?;
            for e in &events {
                let _ = api.event_destroy(*e);
            }
            let _ = guard.finish();
            return Err(primary);
        }
        let (copied, used) = (events[..ring].to_vec(), events[ring..2 * ring].to_vec());
        let starts = events[2 * ring..].to_vec();
        let topup = std::env::var("LELEKA_PREFILL_TOPUP").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(48);
        let _ = bytes_per_second;
        let copy = self.copy.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(Ok)?;
        // the copies must follow everything the compute path queued so far on its own streams
        self.context.synchronize()?;
        let context_token = StagerApi::context_token(self.context.handle.ok_or(Error::ContextPoisoned)?);
        match ChunkStream::start(api, copy, first, entries, targets, copied, used, starts, topup, context_token) {
            Ok(stream) => {
                // from here the compute path's drains stop waiting for the copy stream (end_prompt_stream restores them)
                crate::compute_drain::set_background(copy);
                self.stream_started = Some(std::time::Instant::now());
                self.stream = Some(stream);
                self.stream_bank = Some(Rc::clone(bank));
                self.stream_events = events;
                Ok(())
            }
            Err(primary) => {
                let guard = self.context.enter()?;
                let loaded = StagerApi::load();
                if let Ok(api) = loaded {
                    for e in &events {
                        let _ = api.event_destroy(*e);
                    }
                }
                let _ = guard.finish();
                Err(primary)
            }
        }
    }
    /// End the chunk's expert stream: stop and join the issuer, drain the copy and compute streams, release the
    /// raw events. Idempotent; a failure poisons the schedule.
    pub fn end_prompt_stream(&mut self) -> Result<()> {
        let Some(mut stream) = self.stream.take() else { return Ok(()) };
        let stopped = stream.stop();
        let copy = self.copy.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize);
        let compute = self.compute.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize);
        let stream_ms = self.stream_started.take().map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        // drains are context-wide again (the copy stream is idle or the schedule is failed)
        crate::compute_drain::set_background(0);
        let flushed = self.context.flush_deferred_frees();
        let compute = combine(compute, flushed);
        if copy.is_ok() && compute.is_ok() {
            stream.report(stream_ms);
        }
        drop(stream);
        let drained = combine(copy, compute);
        let mut result = combine(stopped, drained);
        let events = std::mem::take(&mut self.stream_events);
        if result.is_ok() {
            result = self.destroy_stream_events(&events);
        } else {
            self.failed = true;
            std::mem::forget(events);
        }
        self.stream_bank.take();
        result
    }
    #[cfg(not(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
    fn destroy_stream_events(&self, _: &[usize]) -> Result<()> {
        Ok(())
    }
    #[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
    fn destroy_stream_events(&self, events: &[usize]) -> Result<()> {
        let api = crate::ffi::original_stager::Api::load()?;
        let guard = self.context.enter()?;
        let mut result = Ok(());
        for e in events {
            result = combine(result, api.event_destroy(*e));
        }
        combine(result, guard.finish())
    }
    /// Bounded Rust metadata includes conservative actual private event/API/Rc
    /// storage. CUDA's opaque residency remains actual physical room, not zero.
    pub fn metadata_bytes(&self) -> Result<usize> {
        self.events
            .capacity()
            .checked_mul(std::mem::size_of::<Events<'_>>() + 1024)
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>() + 1024))
            .ok_or(Error::BudgetExceeded)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed || self.closed || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.copy
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)?;
        self.compute
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.closed || self.context.is_poisoned()
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let ended = self.end_prompt_stream();
        self.closed = true;
        let copy = self
            .copy
            .as_ref()
            .map_or(Ok(()), OriginalGpuStream::synchronize);
        let compute = self
            .compute
            .as_ref()
            .map_or(Ok(()), OriginalGpuStream::synchronize);
        let mut result = combine(ended, combine(copy, compute));
        if let Some(mut host) = self.host.take() {
            if result.is_ok() {
                result = combine(result, host.close());
            } else {
                // a DMA may still read a buffer: keep the allocation and the helpers' state
                std::mem::forget(host);
            }
        }
        for event in self.host_events.drain(..) {
            result = combine(result, event.close());
        }
        for events in &mut self.events {
            if let Some(e) = events.copied.take() {
                result = combine(result, e.close());
            }
            if let Some(e) = events.used.take() {
                result = combine(result, e.close());
            }
        }
        if let Some(s) = self.copy.take() {
            result = combine(result, s.close());
        }
        if let Some(s) = self.compute.take() {
            result = combine(result, s.close());
        }
        if let Some((_, status)) = self.status_pool.take() {
            result = combine(result, status.release());
        }
        if result.is_err() {
            self.failed = true;
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
        }
        result
    }
}
impl Drop for OriginalMmqCopySchedule<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
struct Source<'read> {
    spans: &'read [ResidentExpertBankSpan; 3],
    resident: Option<[ffi::BufferHandle; 3]>,
    slot: Option<usize>,
    /// the host staging job of an expert copied through `HostStage`
    job: Option<usize>,
    /// the chunk stream entry of an expert the issuer copies (`begin_prompt_stream`)
    entry: Option<usize>,
    /// slot offsets of gate, up and down after a page-aligned copy (claude/ledger); `None`: the literal blob layout 0, gu, 2*gu
    dest: Option<[usize; 3]>,
}
/// Private owner: no external pointer/ready event can manufacture a stage.
/// The actual source Rc prevents unregister/free during H2D or gathered use.
pub(super) struct Ring<'read, 'ctx> {
    context: &'ctx Context<'ctx>,
    read: &'read dyn RingArena,
    bank: Option<Rc<crate::MappedExpertBank<'ctx>>>,
    schedule: &'read mut OriginalMmqCopySchedule<'ctx>,
    slots: Vec<Slot>,
    sources: Vec<Source<'read>>,
    commands: Vec<Command>,
    status: Option<DeviceBuffer<'ctx>>,
    flags: Vec<u8>,
    stage_next: usize,
    /// host staging started for this layer; DMAs of staged jobs known complete (in order)
    staging: bool,
    /// this layer's experts come from the chunk stream
    streamed: bool,
    layer: u8,
    stage_done: usize,
    submitted: bool,
    drained: bool,
    closed: bool,
}
impl<'read, 'ctx> Ring<'read, 'ctx> {
    pub(super) fn new(
        context: &'ctx Context<'ctx>,
        read: &'read crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        layer: usize,
        schedule: &'read mut OriginalMmqCopySchedule<'ctx>,
        bank: Rc<crate::MappedExpertBank<'ctx>>,
        formats: [MmqFormat; 3],
        spans: &'read [[ResidentExpertBankSpan; 3]],
        groups: usize,
    ) -> Result<Self> {
        if !read.context_matches(context)
            || !bank.cache_context_matches(context)
            || layer >= 48
            || spans.is_empty()
            || spans.len() > 512
            || groups != spans.len().div_ceil(16)
            || formats[0] != formats[1]
            || !FORMATS[..5].contains(&formats[0])
            || !FORMATS[5..].contains(&formats[2])
        {
            return Err(Error::InvalidProjectionShape);
        }
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let blob = gu
            .checked_mul(2)
            .and_then(|n| n.checked_add(down))
            .ok_or(Error::InvalidSize)?;
        let admitted: &dyn RingArena = read;
        let count = admitted.stage_slots()?;
        schedule.validate_context(context)?;
        if schedule.ring_slots() != count {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owner = Self {
            context,
            read,
            bank: Some(bank),
            schedule,
            slots: Vec::new(),
            sources: Vec::new(),
            commands: Vec::new(),
            status: None,
            flags: Vec::new(),
            stage_next: 0,
            staging: false,
            streamed: false,
            layer: layer as u8,
            stage_done: 0,
            submitted: false,
            drained: false,
            closed: false,
        };
        let result = (|| {
            owner
                .slots
                .try_reserve_exact(count)
                .map_err(|_| Error::HostAllocation)?;
            owner
                .sources
                .try_reserve_exact(spans.len())
                .map_err(|_| Error::HostAllocation)?;
            owner
                .commands
                .try_reserve_exact(COMMAND_CAP)
                .map_err(|_| Error::HostAllocation)?;
            owner
                .flags
                .try_reserve_exact(groups * 16)
                .map_err(|_| Error::HostAllocation)?;
            owner.flags.resize(groups * 16, 0);
            // Includes actual fixed ABI storage conservatively (<=512B each),
            // plus actual vector capacities; no second unbounded launch list.
            if owner
                .metadata_bytes()?
                .checked_add(owner.schedule.metadata_bytes()?)
                .and_then(|n| n.checked_add(owner.schedule.host_metadata_outside))
                .is_none_or(|n| n > 16 * 1024 * 1024)
            {
                return Err(Error::BudgetExceeded);
            }
            for index in 0..count {
                let (h, n) = admitted.stage_span(index)?;
                if n < blob {
                    return Err(Error::InvalidSize);
                }
                h.validate_projection_extent(n, 256)?;
                for slot in &owner.slots {
                    if h.overlaps(n, slot.span, slot.bytes) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                for role in 0..TMP {
                    let (a, n) = GroupArena::span(read, role)?;
                    if h.overlaps(blob, a, n) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                owner.slots.push(Slot {
                    span: h,
                    bytes: n,
                    live: false,
                    gathered: false,
                });
            }
            let bank = owner.bank.as_ref().ok_or(Error::ContextPoisoned)?;
            for (i, spans) in spans.iter().enumerate() {
                if !bank.eligible(spans)
                    || !matches!(spans[0].role(),TensorRole::Layer{layer:l,..} if usize::from(l)==layer)
                    || i > 0 && spans[0].expert() <= owner.sources[i - 1].spans[0].expert()
                {
                    return Err(Error::InvalidProjectionShape);
                }
                for (role, span) in spans.iter().enumerate() {
                    let actual = bank.cache_source(span)?;
                    if span.raw_kind() != kind(formats[role])
                        || actual.len() != if role < 2 { gu } else { down }
                    {
                        return Err(Error::InvalidProjectionShape);
                    }
                }
                let resident = admitted
                    .cache_span(layer, spans[0].expert() as usize)?
                    .map(|(h, n)| {
                        if n < blob {
                            return Err(Error::InvalidSize);
                        }
                        Ok([
                            h.checked_subspan(n, 0, gu)?,
                            h.checked_subspan(n, gu, gu)?,
                            h.checked_subspan(n, gu * 2, down)?,
                        ])
                    })
                    .transpose()?;
                owner.sources.push(Source {
                    spans,
                    resident,
                    slot: None,
                    job: None,
                    entry: None,
                    dest: None,
                });
            }
            // With an active chunk stream for this layer, every non-resident expert is the stream's entry.
            if let Some(stream) = owner.schedule.stream.as_ref() {
                if stream.next_layer_is(layer as u8) {
                    for source in &mut owner.sources {
                        if source.resident.is_some() {
                            continue;
                        }
                        let entry = stream
                            .entry(layer as u8, source.spans[0].expert())
                            .ok_or(Error::InvalidProjectionShape)?;
                        // the stream copies exactly the bytes this span names
                        if !stream.entry_matches(entry, [
                            bank.cache_source(&source.spans[0])?,
                            bank.cache_source(&source.spans[1])?,
                            bank.cache_source(&source.spans[2])?,
                        ]) {
                            return Err(Error::InvalidProjectionShape);
                        }
                        source.entry = Some(entry);
                    }
                    owner.streamed = true;
                } else {
                    return Err(Error::InvalidProjectionShape);
                }
            }
            // Experts not page-locked (a pageable bank) are copied by the host stager's helpers into page-locked
            // buffers, in launch order, ahead of their DMAs.
            let mut jobs = Vec::new();
            for source in &mut owner.sources {
                if source.resident.is_none() && source.entry.is_none() && bank.host_staged(source.spans) {
                    let mut pieces = [(0usize, 0usize, 0u32); 3];
                    for (role, span) in source.spans.iter().enumerate() {
                        let bytes = bank.cache_source(span)?;
                        pieces[role] = (bytes.as_ptr() as usize, bytes.len(), span.raw_kind());
                    }
                    source.job = Some(jobs.len());
                    jobs.push(Job { pieces, priority: 0 });
                }
            }
            if !jobs.is_empty() {
                let priority = host_stage::layer_priority(layer, jobs.len().saturating_mul(blob));
                for job in &mut jobs {
                    job.priority = priority;
                }
            }
            let charge = groups * 16;
            let required = charge
                .checked_add(128 * 1024 * 1024)
                .ok_or(Error::BudgetExceeded)?;
            if context
                .allocated_bytes()
                .checked_add(required)
                .is_none_or(|n| n > context.budget)
                || context.memory_info()?.0 < required
            {
                return Err(Error::BudgetExceeded);
            }
            owner.status = match owner.schedule.status_pool.take() {
                Some((bytes, buffer)) if bytes >= charge => Some(buffer),
                Some((_, other)) => {
                    other.release()?;
                    Some(context.allocate(charge.max(512))?)
                }
                None => Some(context.allocate(charge.max(512))?),
            };
            // The old input quantization/metadata upload used default stream.
            // Admit that dependency once before starting nonblocking producers.
            context.synchronize()?;
            if !jobs.is_empty() {
                let pageable = owner.bank.as_ref().ok_or(Error::ContextPoisoned)?.pageable();
                let schedule = &mut *owner.schedule;
                if schedule.host.as_ref().is_some_and(|h| h.buffer_bytes() < blob) {
                    // a larger blob than the buffers: every earlier DMA from them was drained with its layer
                    let mut old = schedule.host.take().ok_or(Error::ContextPoisoned)?;
                    old.close()?;
                    for event in schedule.host_events.drain(..) {
                        event.close()?;
                    }
                }
                if schedule.host.is_none() {
                    let guard = context.enter()?;
                    let created = HostStage::new(blob, pageable);
                    let pop = guard.finish();
                    let host = match (created, pop) {
                        (Ok(host), Ok(())) => host,
                        (Err(e), _) | (Ok(_), Err(e)) => return Err(e),
                    };
                    for _ in 0..host.ring() {
                        schedule.host_events.push(context.original_gpu_event(OriginalEventKind::Completion)?);
                    }
                    schedule.host = Some(host);
                }
                schedule.host.as_mut().ok_or(Error::ContextPoisoned)?.start(jobs)?;
                owner.staging = true;
            }
            Ok(())
        })();
        if let Err(primary) = result {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
    pub(super) fn metadata_bytes(&self) -> Result<usize> {
        self.slots
            .capacity()
            .checked_mul(std::mem::size_of::<Slot>())
            .and_then(|n| n.checked_add(self.sources.capacity() * std::mem::size_of::<Source>()))
            .and_then(|n| {
                n.checked_add(self.commands.capacity() * (std::mem::size_of::<Command>() + 512))
            })
            .and_then(|n| n.checked_add(self.flags.capacity() + std::mem::size_of::<Self>()))
            .ok_or(Error::BudgetExceeded)
    }
    pub(super) fn enqueue(&mut self, command: Command) -> Result<()> {
        if self.closed
            || self.commands.len() == COMMAND_CAP
            || !self.read.matches_context(self.context)
        {
            return Err(Error::InvalidProjectionShape);
        }
        self.commands.push(command);
        self.submitted = true;
        self.drained = false;
        let api = self.schedule.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let command = self.commands.last_mut().ok_or(Error::ContextPoisoned)?;
        let queued = self
            .schedule
            .compute
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .with_enqueue(|stream| api.enqueue(command, stream));
        if queued.is_ok() && serialize_ring(Drain::Commands) {
            return self.schedule.compute.as_ref().ok_or(Error::ContextPoisoned)?.synchronize();
        }
        queued
    }
    pub(super) fn flag(&self, group: usize, stage: usize) -> Result<ffi::BufferHandle> {
        if stage >= 4 {
            return Err(Error::InvalidProjectionShape);
        }
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            b.bytes,
            group
                .checked_mul(16)
                .and_then(|n| n.checked_add(stage * 4))
                .ok_or(Error::InvalidSize)?,
            4,
        )
    }
    pub(super) fn stage_one(&mut self, index: usize, formats: [MmqFormat; 3]) -> Result<()> {
        let source = self
            .sources
            .get(index)
            .ok_or(Error::InvalidProjectionShape)?;
        if source.resident.is_some() || source.entry.is_some() {
            return Ok(());
        }
        if source.slot.is_some() {
            return Err(Error::InvalidProjectionShape);
        }
        let sl = self.stage_next;
        let next = (sl + 1) % self.slots.len();
        let slot = &mut self.slots[sl];
        let events = &mut self.schedule.events[sl];
        let copy = self.schedule.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        if slot.live {
            if !slot.gathered {
                return Err(Error::InvalidProjectionShape);
            }
            // Re-recorded copied and used events have the same real source
            // streams; the copy stream waits the previous gather before reuse.
            events
                .used
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .wait_on(copy)?;
        }
        let bank = self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        let api = self.schedule.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let mut new_dest: Option<[usize; 3]> = None;
        if skip_expert_dma() {
            // EXPERIMENTAL diagnostic only (wrong outputs): no expert bytes move; the slot keeps whatever blob it
            // held, so the ring's compute runs alone. Measures the grouped MMQ cost without the PCIe stream.
        } else if let Some(j) = source.job {
            // prefill.cpp stage_one, unpinned: the stager's page-locked copy (waits only if it is behind), then DMA
            let blob = gu * 2 + down;
            let host = self.schedule.host.as_mut().ok_or(Error::ContextPoisoned)?;
            let host_events = &mut self.schedule.host_events;
            let ring = host.ring();
            let issued = host.issued_count();
            let done = &mut self.stage_done;
            let staged = host.wait(j, blob, || {
                while *done < issued && host_events[*done % ring].query()? {
                    *done += 1;
                }
                Ok(*done)
            })?;
            let destination = slot.span.checked_subspan(slot.bytes, 0, blob)?;
            self.submitted = true;
            self.drained = false;
            copy.with_enqueue(|stream| api.copy_registered(destination, staged, stream))?;
            host_events[j % ring].record(copy)?;
            host.issued(j);
        } else {
        // page-aligned supersets, side by side in the slot at page offsets (registered banks; falls back when they do not fit)
        let aligned = if !bank.pageable() && crate::mapped_expert_bank::aligned_copy_enabled() {
            let mut parts: [(&[u8], usize, usize); 3] = [(&[], 0, 0); 3];
            let mut off = 0usize;
            for (i, part) in parts.iter_mut().enumerate() {
                let (superset, lead) = bank.cache_source_aligned(&source.spans[i])?;
                *part = (superset, lead, off);
                off += superset.len().div_ceil(4096) * 4096;
            }
            (off <= slot.bytes).then_some(parts)
        } else {
            None
        };
        if let Some(parts) = aligned {
            self.submitted = true;
            self.drained = false;
            copy.with_enqueue(|stream| {
                for (superset, _, off) in parts {
                    api.copy_registered(slot.span.checked_subspan(slot.bytes, off, superset.len())?, superset, stream)?;
                }
                Ok(())
            })?;
            new_dest = Some([parts[0].2 + parts[0].1, parts[1].2 + parts[1].1, parts[2].2 + parts[2].1]);
        } else {
        let sources = [
            bank.cache_source(&source.spans[0])?,
            bank.cache_source(&source.spans[1])?,
            bank.cache_source(&source.spans[2])?,
        ];
        let destinations = [
            slot.span.checked_subspan(slot.bytes, 0, gu)?,
            slot.span.checked_subspan(slot.bytes, gu, gu)?,
            slot.span.checked_subspan(slot.bytes, gu * 2, down)?,
        ];
        self.submitted = true;
        self.drained = false;
        copy.with_enqueue(|stream| {
            // Physical role-major bank layout requires three H2Ds. Same source
            // bytes and literal blob G/U/D layout; no decode/conversion/copy tmp.
            for (destination, source) in destinations.into_iter().zip(sources) {
                // one copy per registered/unregistered piece (`MappedExpertBank::copy_pieces`)
                for (offset, bytes) in bank.copy_pieces(source) {
                    api.copy_registered(
                        destination.checked_subspan(source.len(), offset, bytes)?,
                        &source[offset..offset + bytes],
                        stream,
                    )?;
                }
            }
            Ok(())
        })?;
        }
        }
        events
            .copied
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .record(copy)?;
        if serialize_ring(Drain::Copies) {
            copy.synchronize()?;
        }
        slot.live = true;
        slot.gathered = false;
        self.sources[index].slot = Some(sl);
        self.sources[index].dest = new_dest;
        self.stage_next = next;
        Ok(())
    }
    pub(super) fn gather(
        &mut self,
        index: usize,
        formats: [MmqFormat; 3],
        f: ffi::FunctionHandle,
        gate_up: ffi::BufferHandle,
        down_out: ffi::BufferHandle,
    ) -> Result<()> {
        let source = self
            .sources
            .get(index)
            .ok_or(Error::InvalidProjectionShape)?;
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let sl = source.slot;
        let entry = source.entry;
        let dest = source.dest;
        let raw = if let Some(raw) = source.resident {
            raw
        } else if let Some(k) = entry {
            // the chunk stream's copy of entry k (the compute stream waits for it)
            let schedule = &mut *self.schedule;
            let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
            let at = stream.entry_at(k)?;
            let (span, bytes) = schedule
                .compute
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .with_enqueue(|s| stream.acquire(k, s))?;
            [
                span.checked_subspan(bytes, at[0], gu)?,
                span.checked_subspan(bytes, at[1], gu)?,
                span.checked_subspan(bytes, at[2], down)?,
            ]
        } else {
            let sl = sl.ok_or(Error::InvalidProjectionShape)?;
            let slot = &mut self.slots[sl];
            let events = &mut self.schedule.events[sl];
            if !slot.live || slot.gathered {
                return Err(Error::InvalidProjectionShape);
            }
            events
                .copied
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .wait_on(
                    self.schedule
                        .compute
                        .as_ref()
                        .ok_or(Error::ContextPoisoned)?,
                )?;
            let at = dest.unwrap_or([0, gu, gu * 2]);
            [
                slot.span.checked_subspan(slot.bytes, at[0], gu)?,
                slot.span.checked_subspan(slot.bytes, at[1], gu)?,
                slot.span.checked_subspan(slot.bytes, at[2], down)?,
            ]
        };
        // Destination checks are closed to actual group-bank ranges. All source
        // buffers/arena slots were pre-admitted, and are held by this owner.
        gate_up.validate_projection_extent(gu * 2, 16)?;
        down_out.validate_projection_extent(down, 16)?;
        if gate_up.overlaps(gu * 2, down_out, down) {
            return Err(Error::OutputAliasesInput);
        }
        for (i, h) in raw.iter().enumerate() {
            let n = if i < 2 { gu } else { down };
            if h.overlaps(n, gate_up, gu * 2) || h.overlaps(n, down_out, down) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.enqueue(Command::Gather(
            f,
            ((gu * 2 + down) / 16) as u32,
            ffi::MmqOriginalGatherArguments::new(raw, gate_up, down_out, gu, down),
        ))?;
        if let Some(k) = entry {
            let schedule = &mut *self.schedule;
            let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
            schedule
                .compute
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .with_enqueue(|s| stream.consumed(k, s))?;
        }
        if let Some(sl) = sl {
            let slot = &mut self.slots[sl];
            let events = &mut self.schedule.events[sl];
            events.used.as_mut().ok_or(Error::ContextPoisoned)?.record(
                self.schedule
                    .compute
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?,
            )?;
            slot.gathered = true;
        }
        Ok(())
    }
    /// Every status is copied only after BOTH real streams drain. Numeric
    /// refusal remains stage/group ordered; later transport failure is primary.
    pub(super) fn finish_statuses(&mut self) -> Result<&[u8]> {
        if self.streamed {
            // release the layer's unrouted stream entries (in order) and hand the stream to the next layer
            let layer = self.layer;
            let schedule = &mut *self.schedule;
            let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
            schedule
                .compute
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .with_enqueue(|s| stream.finish_layer(layer, s))?;
            self.streamed = false;
        }
        self.drain()?;
        let status = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(
            status.handle.ok_or(Error::ContextPoisoned)?,
            &mut self.flags,
        );
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        combine(combine(copy, sync), pop)?;
        Ok(&self.flags)
    }
    fn drain(&mut self) -> Result<()> {
        if self.drained {
            return Ok(());
        }
        // Do not short-circuit the second producer on a first drain failure.
        // With the chunk's expert stream active the copy stream carries the NEXT layers' copies: this layer's own
        // were waited for on the compute stream (the `copied` events) and its gathers are drained below.
        let copy = if self.schedule.stream.is_some() {
            Ok(())
        } else {
            self.schedule.copy.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize)
        };
        let compute = self
            .schedule
            .compute
            .as_ref()
            .map_or(Ok(()), OriginalGpuStream::synchronize);
        let result = combine(copy, compute);
        self.drained = result.is_ok();
        if result.is_err() {
            self.schedule.failed = true;
        }
        result
    }
    pub(super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        if self.streamed {
            // a layer that did not finish leaves the stream unusable: stop its issuer now (the owner ends it)
            if let Some(stream) = self.schedule.stream.as_mut() {
                let _ = stream.stop();
            }
            self.streamed = false;
        }
        // no stager helper reads the bank after this
        if self.staging {
            if let Some(host) = self.schedule.host.as_mut() {
                host.finish();
            }
            self.staging = false;
        }
        let mut result = if self.submitted { self.drain() } else { Ok(()) };
        if self.context.is_poisoned() || result.is_err() {
            self.context.poison();
            self.context.retain_driver();
            // Retain actual registered-bank lease and all actual command ABI,
            // not merely a charge/ready bit. Context retains arena VRAM itself.
            if let Some(bank) = self.bank.take() {
                std::mem::forget(bank);
            }
            self.schedule.failed = true;
            if let Some(api) = self.schedule.api.take() {
                std::mem::forget(api);
            }
            std::mem::forget(std::mem::take(&mut self.sources));
            std::mem::forget(std::mem::take(&mut self.commands));
            std::mem::forget(std::mem::take(&mut self.flags));
        } else {
            self.commands.clear();
            self.sources.clear();
            self.bank.take();
        }
        if let Some(status) = self.status.take() {
            if result.is_ok() && self.drained && !self.context.is_poisoned() && !self.schedule.closed {
                // kept for the next layer (the words are zeroed on the device before each group's use)
                let charge = status.bytes;
                if let Some((_, old)) = self.schedule.status_pool.replace((charge, status)) {
                    result = combine(result, old.release());
                }
            } else {
                result = combine(result, status.release());
            }
        }
        result
    }
}
impl Drop for Ring<'_, '_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
