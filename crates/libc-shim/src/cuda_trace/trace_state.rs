//! The shared state of the CUDA launch trace and the Windows driver lookups its interposers use: the `LELEKA_BRINGUP_TRACE`
//! switch, the event ring (`state`, `lock`), the host-callback completion tracking (`queue_callback`, `set_sync`) and the
//! `nvcuda.dll` entry lookup with error text.

use super::{
    CALLBACKS, CStr, DONE, Entry, GRAPH_LAUNCHES, GetModuleHandleA, GetProcAddress,
    HashMap, LAUNCHES, Mutex, OnceLock, Ordering, REAL, REPORTED, RING, STREAM_SLOTS, SYNC, State, c_char,
    c_int, c_void,
};

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LELEKA_BRINGUP_TRACE").is_some())
}

pub(super) fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| {
        Mutex::new(State {
            ring: vec![None; RING],
            next: 1,
            names: HashMap::new(),
            stream_ok: HashMap::new(),
            ctx_ok: 0,
            capturing: HashMap::new(),
            failures: 0,
            streams: Vec::new(),
        })
    })
}

pub(super) fn lock() -> std::sync::MutexGuard<'static, State> {
    state().lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) unsafe extern "C" fn done_callback(argument: *mut c_void) {
    let value = argument as usize as u64;
    DONE[(value >> 56) as usize % STREAM_SLOTS].fetch_max(value & ((1 << 56) - 1), Ordering::Relaxed);
}

/// Queue the completion callback of operation `seq` on `stream`.
pub(super) fn queue_callback(stream: usize, seq: u64) {
    if !CALLBACKS.load(Ordering::Relaxed) {
        return;
    }
    type HostFunc = unsafe extern "C" fn(usize, usize, usize) -> c_int;
    static F: OnceLock<usize> = OnceLock::new();
    let address = *F.get_or_init(|| {
        // SAFETY: valid module handle and NUL-terminated symbol name.
        unsafe { GetProcAddress(nvcuda() as _, c"cuLaunchHostFunc".as_ptr().cast()).map_or(0, |f| f as usize) }
    });
    if address == 0 {
        return;
    }
    let index = {
        let mut s = lock();
        match s.streams.iter().position(|&x| x == stream) {
            Some(i) => i,
            None if s.streams.len() < STREAM_SLOTS => {
                s.streams.push(stream);
                s.streams.len() - 1
            }
            None => return,
        }
    };
    // SAFETY: the address is the driver's cuLaunchHostFunc; the callback only stores to an atomic.
    let real: HostFunc = unsafe { std::mem::transmute(address) };
    let _ = unsafe { real(stream, done_callback as *const () as usize, ((index as u64) << 56 | seq) as usize) };
}

/// Switch the per-launch synchronization on or off. It is only ever on when `LELEKA_BRINGUP_TRACE` and
/// `LELEKA_CUDA_TRACE_SYNC` are both set, and the runtime turns it on only around the prompt (prefill) forward: the
/// decode windows launch polling kernels that a per-launch synchronization would deadlock, exactly like
/// `CUDA_LAUNCH_BLOCKING`. Returns whether it is now on.
pub fn set_sync(on: bool) -> bool {
    let allowed = sync_allowed();
    let callbacks = callbacks_allowed();
    SYNC.store(on && allowed, Ordering::Relaxed);
    CALLBACKS.store(on && callbacks, Ordering::Relaxed);
    on && (allowed || callbacks)
}

fn sync_allowed() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| env_set("LELEKA_CUDA_TRACE_SYNC"))
}

fn callbacks_allowed() -> bool {
    static CALLBACK_ALLOWED: OnceLock<bool> = OnceLock::new();
    *CALLBACK_ALLOWED.get_or_init(|| env_set("LELEKA_CUDA_TRACE_CALLBACKS"))
}

/// Whether the tracing is on and `variable` is set.
fn env_set(variable: &str) -> bool {
    enabled() && std::env::var_os(variable).is_some()
}

pub(super) fn real_stream_synchronize() -> Option<unsafe extern "C" fn(usize) -> c_int> {
    static F: OnceLock<usize> = OnceLock::new();
    let address = *F.get_or_init(|| {
        let slot = REAL[1].load(Ordering::Relaxed);
        if slot != 0 {
            return slot;
        }
        // SAFETY: valid module handle and NUL-terminated symbol name.
        unsafe { GetProcAddress(nvcuda() as _, c"cuStreamSynchronize".as_ptr().cast()).map_or(0, |f| f as usize) }
    });
    // SAFETY: the address is the driver's cuStreamSynchronize.
    (address != 0).then(|| unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(usize) -> c_int>(address) })
}

pub(super) fn nvcuda() -> *mut c_void {
    // SAFETY: NUL-terminated literal; GetModuleHandleA does not take a reference.
    unsafe { GetModuleHandleA(c"nvcuda.dll".as_ptr().cast()) as *mut c_void }
}

pub(super) fn error_text(code: c_int) -> String {
    type Get = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;
    let module = nvcuda();
    let lookup = |name: &CStr| -> Option<Get> {
        // SAFETY: valid module handle and symbol name; the symbol has this exact signature in the driver.
        unsafe { GetProcAddress(module as _, name.as_ptr().cast()).map(|f| std::mem::transmute::<_, Get>(f)) }
    };
    let text = |f: Option<Get>| -> String {
        let Some(f) = f else { return "?".into() };
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: out pointer is valid; on success the driver returns a static NUL-terminated string.
        if unsafe { f(code, &mut p) } == 0 && !p.is_null() {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        } else {
            "?".into()
        }
    };
    format!("{} ({})", text(lookup(c"cuGetErrorName")), text(lookup(c"cuGetErrorString")))
}

pub(super) fn describe(state: &State, e: &Entry) -> String {
    let c = if e.captured { " [capture]" } else { "" };
    match e.kind {
        "kernel" => format!(
            "#{} kernel {} grid {}x{}x{} block {}x{}x{} smem {} stream {:#x}{}",
            e.seq,
            state.names.get(&e.a).map(String::as_str).unwrap_or("?"),
            e.grid[0], e.grid[1], e.grid[2], e.block[0], e.block[1], e.block[2], e.smem, e.stream, c
        ),
        "graph" => format!("#{} graph-launch exec {:#x} stream {:#x}", e.seq, e.a, e.stream),
        "batch-async" => format!(
            "#{} batch-async copies {} dsts {:#x} srcs {:#x} stream {:#x}{}",
            e.seq, e.n, e.a, e.b, e.stream, c
        ),
        "set" => format!(
            "#{} memset dst {:#x} value {:#x} bytes {} stream {:#x}{}",
            e.seq, e.a, e.b & 0xff, e.n, e.stream, c
        ),
        k => format!(
            "#{} {} dst {:#x} src {:#x} bytes {} stream {:#x}{}",
            e.seq, k, e.a, e.b, e.n, e.stream, c
        ),
    }
}

pub(super) fn push(e: Entry) -> u64 {
    let mut s = lock();
    let seq = s.next;
    s.next += 1;
    let captured = s.capturing.get(&e.stream).copied().unwrap_or(false);
    s.ring[(seq as usize) % RING] = Some(Entry { seq, captured, ..e });
    seq
}

pub(super) fn blank(kind: &'static str) -> Entry {
    Entry { seq: 0, kind, a: 0, b: 0, n: 0, grid: [0; 3], block: [0; 3], smem: 0, stream: 0, captured: false }
}

/// A non-zero return (`stream` is the stream the failing call synchronizes or was issued on, 0 if unknown).
pub(super) fn failed(op: &str, code: c_int, stream: Option<usize>) {
    let text = error_text(code);
    let mut s = lock();
    s.failures += 1;
    if s.failures > 40 {
        return;
    }
    eprintln!("CUDA-TRACE failure: {op} returned {code} {text}");
    if REPORTED.swap(true, Ordering::Relaxed) {
        return;
    }
    if CALLBACKS.load(Ordering::Relaxed) || DONE.iter().any(|d| d.load(Ordering::Relaxed) != 0) {
        report_streams(&s);
    }
    report_queued(&s, stream);
}

/// Per stream seen by the completion callbacks: the last completed operation and the one queued behind it.
fn report_streams(s: &State) {
    for (index, st) in s.streams.iter().copied().enumerate() {
        let done = DONE[index].load(Ordering::Relaxed);
        let on_stream = |q: u64| s.ring[(q as usize) % RING].filter(|e| e.seq == q && e.stream == st);
        let next = (done + 1..s.next).find_map(on_stream);
        eprintln!(
            "CUDA-TRACE stream {st:#x}: last completed operation #{done}, \
             the next one queued on it (the fault is at or after it): {}",
            next.map_or_else(|| "none".to_string(), |e| describe(s, &e))
        );
    }
}

/// The operations queued since the last successful synchronization of `stream`: the count, the head and the tail.
fn report_queued(s: &State, stream: Option<usize>) {
    let newest = s.next.saturating_sub(1);
    let from = match stream {
        Some(st) => s.stream_ok.get(&st).copied().unwrap_or(0).max(s.ctx_ok),
        None => s.ctx_ok,
    };
    let oldest = newest.saturating_sub(RING as u64 - 1).max(1);
    let begin = (from + 1).max(oldest);
    let pending = newest.saturating_sub(from);
    eprintln!(
        "CUDA-TRACE launches so far {} (graph launches {}), \
         operations queued since the last successful synchronization of this stream: {}{}",
        LAUNCHES.load(Ordering::Relaxed),
        GRAPH_LAUNCHES.load(Ordering::Relaxed),
        pending,
        if begin > from + 1 { " (older ones fell out of the ring)" } else { "" }
    );
    print_ring(s, begin, newest);
}

/// The ring entries `begin..=newest`: the first 40, a gap line, the last 40.
fn print_ring(s: &State, begin: u64, newest: u64) {
    let at = |q: u64| s.ring[(q as usize) % RING].filter(|e| e.seq == q);
    let list: Vec<Entry> = (begin..=newest).filter_map(at).collect();
    let head = 40usize;
    let tail = 40usize;
    for (i, e) in list.iter().enumerate() {
        if i < head || i + tail >= list.len() {
            eprintln!("CUDA-TRACE   {}", describe(s, e));
        } else if i == head {
            eprintln!("CUDA-TRACE   ... {} more ...", list.len() - head - tail);
        }
    }
}

pub(super) fn synced(stream: Option<usize>) {
    let mut s = lock();
    let newest = s.next.saturating_sub(1);
    match stream {
        Some(st) => {
            s.stream_ok.insert(st, newest);
        }
        None => s.ctx_ok = newest,
    }
}

pub(super) fn nothing(_: Option<usize>) {}

pub(super) unsafe extern "C" fn w_graph_launch(a0: usize, a1: usize) -> c_int {
    // SAFETY: slot 16 holds cuGraphLaunch.
    let real: unsafe extern "C" fn(usize, usize) -> c_int =
        unsafe { std::mem::transmute(REAL[16].load(Ordering::Relaxed)) };
    GRAPH_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    push(Entry { a: a0, stream: a1, ..blank("graph") });
    let code = unsafe { real(a0, a1) };
    if code != 0 {
        failed("cuGraphLaunch", code, Some(a1));
    }
    code
}
