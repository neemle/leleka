//! Moved out of the parent module by STRA-338: fn skip_expert_dma, fn prefetch_point, impl ChunkStream, impl
//! RingArena_for_crate, fn serialize_ring, impl Context.

#[allow(unused_imports)]
use super::*;

/// `LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA=1` (EXPERIMENTAL, diagnostic, wrong outputs): the copy ring issues no
/// expert copies, so a profile shows the ring's compute alone. `=N` with N > 1 skips only after the first N real
/// copies, so the ring slots hold real expert blobs by then (a cold boot's slots are uninitialised and the finite
/// guards refuse them). Never set in serving.
pub(super) fn skip_expert_dma() -> bool {
    static AFTER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let after = *AFTER.get_or_init(|| {
        let value = std::env::var("LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA").ok()?;
        value.parse::<u64>().ok().filter(|&n| n >= 1)
    });
    after.is_some_and(|n| n == 1 || COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= n)
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) fn prefetch_point() {}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl ChunkStream {
    pub(super) fn entry(&self, _: u8, _: u32) -> Option<usize> {
        None
    }
    pub(super) fn next_layer_is(&self, _: u8) -> bool {
        false
    }
    pub(super) fn entry_matches(&self, _: usize, _: [&[u8]; 3]) -> bool {
        false
    }
    pub(super) fn acquire(&mut self, _: usize, _: usize) -> Result<(ffi::BufferHandle, usize)> {
        Err(Error::UnsupportedPlatform)
    }
    pub(super) fn consumed(&mut self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(super) fn finish_layer(&mut self, _: u8, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(super) fn stop(&mut self) -> Result<()> {
        Ok(())
    }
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
pub(super) fn serialize_ring(which: Drain) -> bool {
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
    both || PRESENT[which.index()].load(Relaxed)
}
impl Drain {
    fn index(self) -> usize {
        match self {
            Drain::Copies => 1,
            Drain::Commands => 2,
        }
    }
}
impl Context<'_> {
    pub fn original_mmq_copy_schedule(&self, slots: usize) -> Result<OriginalMmqCopySchedule<'_>> {
        if !(8..=512).contains(&slots) {
            return Err(Error::InvalidProjectionShape);
        }
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let mut owner = OriginalMmqCopySchedule::unopened(self);
        if let Err(primary) = owner.open(self, slots) {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
}
impl<'ctx> OriginalMmqCopySchedule<'ctx> {
    fn unopened(context: &'ctx Context<'ctx>) -> Self {
        Self {
            context,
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
            prefetch: RingPrefetch::default(),
        }
    }
    /// Create the copy and compute streams and the copied/used events of `slots` ring slots.
    fn open(&mut self, context: &'ctx Context<'ctx>, slots: usize) -> Result<()> {
        self.events.try_reserve_exact(slots).map_err(|_| Error::HostAllocation)?;
        if self.metadata_bytes()? > 16 * 1024 * 1024 {
            return Err(Error::BudgetExceeded);
        }
        self.api = Some(Rc::new(Api::load()?));
        self.copy = Some(context.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
        self.compute = Some(context.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
        self.open_events(context, slots)?;
        // Opaque driver stream/event residency is not called zero bytes;
        // physical headroom is queried after creation before profile fills.
        Self::check_headroom(context)
    }
    fn open_events(&mut self, context: &'ctx Context<'ctx>, slots: usize) -> Result<()> {
        for _ in 0..slots {
            self.events.push(Events { copied: None, used: None });
            let e = self.events.last_mut().ok_or(Error::ContextPoisoned)?;
            e.copied = Some(context.original_gpu_event(OriginalEventKind::Completion)?);
            e.used = Some(context.original_gpu_event(OriginalEventKind::Completion)?);
        }
        Ok(())
    }
    fn check_headroom(context: &Context<'_>) -> Result<()> {
        if context.allocated_bytes().checked_add(128 * 1024 * 1024).is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < 128 * 1024 * 1024
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
}
