//! Rendering and sampling side of telemetry: turns the recorded state and one measurement into the JSON document
//! and runs the Sampler thread that measures the host once a period and publishes it; stops on drop.

use super::power_cap::watched;
use super::{
    Arc, AtomicBool, Cache, Clock, Context, Cpu, CpuReading, Document, Duration, GpuProbe, Instant, LiveRequest,
    Measured, NanGuard, Ordering, PUBLISHED, Phase, ProcSource, Ram, Rates, SETTINGS, STATE, Sampler, Spec, State,
    SystemClock, SystemTime, Tier, UNIX_EPOCH, cpu_usage, lifetime_rate, lock, procfs, ratio, read_cpu, round1,
};

fn ram_of(measured: &Measured) -> Option<Ram> {
    let mib = |bytes: Option<u64>| bytes.map_or(0, |b| b >> 20);
    measured.meminfo.mem_total.map(|total| Ram {
        total_mib: total >> 20,
        available_mib: mib(measured.meminfo.mem_available),
        process_rss_mib: mib(measured.status.vm_rss),
        process_pinned_mib: mib(measured.status.vm_pin),
        swap_used_mib: measured.meminfo.swap_total.unwrap_or(0).saturating_sub(measured.meminfo.swap_free.unwrap_or(0))
            >> 20,
    })
}

/// The decode rate of the request in flight, once it has produced more than a token over more than 50 ms.
fn live_rate_of(state: &State, measured: &Measured) -> Option<f64> {
    match (state.phase, state.first_token) {
        (Phase::Decode, Some(first)) if state.produced_now > 1 => {
            let secs = measured.at.saturating_duration_since(first).as_secs_f64();
            (secs > 0.05).then(|| round1(state.produced_now as f64 / secs))
        }
        _ => None,
    }
}

fn live_request_of(state: &State, measured: &Measured) -> Option<LiveRequest> {
    state.started.filter(|_| state.phase != Phase::Idle).map(|started| LiveRequest {
        prompt_tokens: state.prompt_now,
        generated_tokens: state.produced_now,
        elapsed_s: (measured.at.saturating_duration_since(started).as_secs_f64() * 10.0).round() / 10.0,
    })
}

fn rates_of(state: &State, live_rate: Option<f64>) -> Rates {
    Rates {
        prefill_tok_s_last: state.last_prefill_tok_s.map(round1),
        prefill_tok_s_avg: state.prefill_ema.map(round1),
        prefill_tok_s_lifetime: lifetime_rate(state.prefill_tokens, state.prefill_ms),
        decode_tok_s_last: state.last_decode_tok_s.map(round1),
        decode_tok_s_avg: state.decode_ema.map(round1),
        decode_tok_s_lifetime: lifetime_rate(state.decode_tokens, state.decode_ms),
        decode_tok_s_live: live_rate,
    }
}

fn cache_of(state: &State) -> Cache {
    Cache {
        requests: state.requests,
        hit_requests: state.cache_hit_requests,
        hit_ratio: ratio(state.cache_hit_requests, state.requests),
        prompt_tokens: state.prompt_tokens,
        reused_tokens: state.reused_tokens,
        token_hit_ratio: ratio(state.reused_tokens, state.prompt_tokens),
        last_prompt_tokens: state.last_prompt_tokens,
        last_reused_tokens: state.last_reused_tokens,
    }
}

fn spec_of(state: &State) -> Spec {
    Spec {
        rounds: state.spec_rounds,
        tokens: state.spec_tokens,
        tokens_per_round: (state.spec_rounds > 0)
            .then(|| (state.spec_tokens as f64 / state.spec_rounds as f64 * 100.0).round() / 100.0),
    }
}

fn tier_of(state: &State) -> Option<Tier> {
    state.expert_tier.map(|counters| Tier {
        counters,
        vram_ratio: ratio(counters.vram_entries, counters.vram_entries + counters.pcie_entries + counters.cpu_entries),
    })
}

fn cpu_of(measured: &Measured) -> Option<Cpu> {
    measured.cpu.map(|(process, system)| Cpu {
        cores: measured.cores,
        process_busy_cores: round1(process),
        system_busy_pct: round1(system),
    })
}

fn context_of(state: &State) -> Context {
    Context {
        live_tokens: state.context_live,
        max_tokens: state.context_max,
        used_pct: ratio(state.context_live, state.context_max).map(|r| (r * 1e4).round() / 1e2),
    }
}

fn nan_guard_of(state: &State) -> NanGuard {
    NanGuard { healed_windows: state.nan_healed, unhealed_windows: state.nan_unhealed, last: state.nan_last.clone() }
}

pub(super) fn render(state: &State, measured: &Measured) -> String {
    let document = Document {
        version: 1,
        ts_ms: measured.now_ms,
        uptime_s: measured.uptime_s,
        phase: state.phase,
        request: live_request_of(state, measured),
        gpu: measured.gpu.clone(),
        ram: ram_of(measured),
        cpu: cpu_of(measured),
        throughput: rates_of(state, live_rate_of(state, measured)),
        cache: cache_of(state),
        context: context_of(state),
        nan_guard: nan_guard_of(state),
        spec: spec_of(state),
        expert_tier: tier_of(state),
        last_request: state.last_request.clone(),
        settings: lock(&SETTINGS).clone(),
    };
    serde_json::to_string(&document).unwrap_or_default()
}

/// Render the current document from the recorded state and one measurement (public for tests and for a one-shot read).
pub fn render_now(measured: &Measured) -> String {
    let guard = lock(&STATE);
    match guard.as_ref() {
        Some(state) => render(state, measured),
        None => render(&State::default(), measured),
    }
}

impl Sampler {
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Start the once-a-second sampler over `host` (the real `/proc`, or the Win32 renderings on Windows). `gpu_probe`
/// reads the device (NVML); `None` reports no GPU block.
pub fn start(gpu_probe: Option<GpuProbe>, period: Duration, host: impl ProcSource + Send + 'static) -> Sampler {
    start_with_clock(gpu_probe, period, SystemClock, host)
}

/// [`start`] with the monotonic readings of every tick taken from `clock`.
pub fn start_with_clock(
    gpu_probe: Option<GpuProbe>,
    period: Duration,
    clock: impl Clock + Send + 'static,
    host: impl ProcSource + Send + 'static,
) -> Sampler {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let spawned = std::thread::Builder::new()
        .name("leleka-telemetry".into())
        .spawn(move || sample_until_stopped(&flag, gpu_probe, period, (&clock, &host)));
    if spawned.is_err() {
        stop.store(true, Ordering::Release);
    }
    Sampler { stop }
}

/// Cores worth of CPU and system busy percentage since the previous reading; the new reading replaces it.
fn cpu_since_previous(
    previous: &mut Option<(CpuReading, Instant)>,
    reading: Option<CpuReading>,
    now: Instant,
) -> Option<(f64, f64)> {
    let usage = match (&*previous, &reading) {
        (Some((before, at)), Some(after)) => Some(cpu_usage(before, after, now.duration_since(*at))),
        _ => None,
    };
    if let Some(reading) = reading {
        *previous = Some((reading, now));
    }
    usage
}

fn sample_until_stopped(
    flag: &AtomicBool,
    gpu_probe: Option<GpuProbe>,
    period: Duration,
    (clock, src): (&impl Clock, &impl ProcSource),
) {
    let began = clock.now();
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get() as u32);
    let mut previous = read_cpu(src).map(|reading| (reading, clock.now()));
    while !flag.load(Ordering::Acquire) {
        std::thread::sleep(period);
        let now = clock.now();
        let cpu = cpu_since_previous(&mut previous, read_cpu(src), now);
        let measured = Measured {
            at: now,
            now_ms: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64),
            uptime_s: now.saturating_duration_since(began).as_secs(),
            gpu: gpu_probe.as_ref().and_then(|probe| probe()).map(watched),
            meminfo: procfs::parse_meminfo(&src.read("/proc/meminfo").unwrap_or_default()),
            status: procfs::parse_status(&src.read("/proc/self/status").unwrap_or_default()),
            cores,
            cpu,
        };
        *lock(&PUBLISHED) = Some(render_now(&measured));
    }
}
