//! The half of a snapshot that comes out of the engine's own reports: its telemetry document and its
//! prefix cache summary, read field by field into the typed sample of `snapshot.rs`.
//!
//! Every figure is read through `as_u64`/`as_f64`/`as_bool`, so a member that is not a number reads as
//! unknown instead of passing through as text, and a figure the engine did not publish stays `None`. The
//! page draws that as a gap and says "not reported": nothing here is estimated or filled with a zero.
use serde_json::Value;

use super::snapshot::{EngineFlags, Label, Phase, Sample, System};
use crate::app::AppState;

/// Bytes in a mebibyte: the unit the page shows memory in.
const MIB: u64 = 1_048_576;

pub(super) fn num(object: &Value, at: &str) -> Option<u64> {
    object.get(at).and_then(Value::as_u64)
}

fn float(object: &Value, at: &str) -> Option<f64> {
    object.get(at).and_then(Value::as_f64).filter(|value| value.is_finite())
}

/// MiB from a figure the engine reports in MiB: it stays `None` when the engine did not report it, so a missing
/// figure never becomes zero.
fn mib(object: &Value, at: &str) -> Option<u64> {
    num(object, at)
}

fn mib_of(bytes: Option<u64>) -> Option<u64> {
    bytes.map(|value| value / MIB)
}

/// The GPU half of the sample: the device's memory, power, clocks, utilisation and PCIe traffic.
fn read_gpu(out: &mut Sample, document: &Value) {
    let gpu = &document["gpu"];
    out.vram_total_mib = mib(gpu, "vram_total_mib");
    out.vram_used_mib = mib(gpu, "vram_used_mib");
    out.vram_free_mib = match (out.vram_total_mib, out.vram_used_mib) {
        (Some(total), Some(used)) => Some(total.saturating_sub(used)),
        _ => None,
    };
    out.gpu_power_w = float(gpu, "power_w");
    out.gpu_temp_c = float(gpu, "temp_c");
    out.gpu_clock_mhz = float(gpu, "sm_clock_mhz");
    out.gpu_util_pct = float(gpu, "util_pct");
    out.gpu_mem_util_pct = float(gpu, "mem_util_pct");
    out.pcie_tx_kib_s = float(gpu, "pcie_tx_kb_s");
    out.pcie_rx_kib_s = float(gpu, "pcie_rx_kb_s");
}

/// The host half of the sample: RAM and swap, whole and held by the engine process.
fn read_ram(out: &mut Sample, document: &Value) {
    let ram = &document["ram"];
    out.ram_total_mib = mib(ram, "total_mib");
    out.ram_free_mib = mib(ram, "available_mib");
    out.ram_used_mib = match (out.ram_total_mib, out.ram_free_mib) {
        (Some(total), Some(available)) => Some(total.saturating_sub(available)),
        _ => None,
    };
    out.process_rss_mib = mib(ram, "process_rss_mib");
    out.ram_other_mib = match (out.ram_used_mib, out.process_rss_mib) {
        (Some(used), Some(rss)) => Some(used.saturating_sub(rss)),
        _ => None,
    };
    out.process_pinned_mib = mib(ram, "process_pinned_mib");
    out.swap_total_mib = mib(ram, "swap_total_mib");
    out.swap_used_mib = mib(ram, "swap_used_mib");
}

/// The CPU half of the sample, as the engine measured it for its own process and for the machine.
fn read_cpu(out: &mut Sample, document: &Value) {
    let cpu = &document["cpu"];
    out.cpu_system_pct = float(cpu, "system_busy_pct");
    out.cpu_process_cores = float(cpu, "process_busy_cores");
}

/// The request in flight: the engine's own phase and how far that request has come.
fn read_live(out: &mut Sample, document: &Value) {
    out.phase = Phase::of(document["phase"].as_str());
    out.engine_uptime_s = num(document, "uptime_s");
    out.live_prompt_tokens = num(&document["request"], "prompt_tokens");
    out.live_generated_tokens = num(&document["request"], "generated_tokens");
    out.live_elapsed_s = float(&document["request"], "elapsed_s");
    out.context_tokens = num(&document["context"], "live_tokens");
    out.context_max = num(&document["context"], "max_tokens");
}

/// The engine's lifetime cache figures: the share of prompt tokens it has served from a checkpoint.
fn read_cache(out: &mut Sample, document: &Value) {
    let cache = &document["cache"];
    out.cache_requests = num(cache, "requests");
    out.cache_hit_requests = num(cache, "hit_requests");
    out.cache_token_hit_ratio = float(cache, "token_hit_ratio");
    out.reused_tokens_total = num(cache, "reused_tokens");
    out.prompt_tokens_total = num(cache, "prompt_tokens");
    out.requests_total = out.cache_requests;
}

/// The ranked expert tier: where the entries were served from, and the share that came from VRAM.
fn read_tier(out: &mut Sample, document: &Value) {
    let tier = &document["expert_tier"];
    out.expert_vram_entries = num(tier, "vram_entries");
    out.expert_pcie_entries = num(tier, "pcie_entries");
    out.expert_cpu_entries = num(tier, "cpu_entries");
    out.expert_vram_ratio = float(tier, "vram_ratio");
}

/// The prefix cache summary the engine publishes: what it holds and what it answered. The chain heads it also
/// carries are block hashes and are never shown.
fn read_prefix(out: &mut Sample, prefix: &Value) {
    out.cache_nodes = num(prefix, "nodes");
    out.cache_blocks = num(prefix, "blocks");
    out.cache_used_mib = mib_of(num(prefix, "used_bytes"));
    out.cache_budget_mib = mib_of(num(prefix, "budget_bytes"));
    let stats = &prefix["stats"];
    out.cache_hits = num(stats, "hits").or(out.cache_hits);
    out.cache_shared_hits = num(stats, "shared_hits");
    out.cache_misses = num(stats, "misses").or(out.cache_misses);
    out.cache_evicted = num(stats, "evicted");
}

/// The generation that finished last, as the gateway saw it.
pub(super) fn read_last(out: &mut Sample, last: Option<crate::metrics::GenerationSummary>) {
    let Some(done) = last else {
        return;
    };
    out.prompt_tokens = Some(done.prompt_tokens);
    out.reused_tokens = done.reused_tokens;
    out.reuse_rate = reuse_rate(Some(done.prompt_tokens), done.reused_tokens);
    out.last_prefill_tps = crate::metrics::token_rate(done.prompt_tokens, done.prefill_ms);
    out.last_decode_tps = done.decode_tokens_per_second;
}

/// Reuse of one generation's prompt by the prefix cache, as a percentage of it.
fn reuse_rate(prompt: Option<u64>, reused: Option<u64>) -> Option<f64> {
    match (prompt, reused) {
        (Some(prompt), Some(reused)) if prompt > 0 => {
            Some((reused.min(prompt) as f64 / prompt as f64 * 100.0).round() / 10.0)
        }
        _ => None,
    }
}

/// The seconds a generation has been running, or 0 while none is.
pub(super) fn elapsed_ms(since: Option<std::time::Instant>) -> u64 {
    since.map_or(0, |start| start.elapsed().as_millis().min(u64::MAX as u128) as u64)
}

/// Every half of the sample that comes from the engine's own reports: the device, the host, the request in
/// flight, the cache, the expert tier, and the prefix cache summary.
pub(super) fn read_engine(out: &mut Sample, document: &Value, prefix: &Value) {
    read_gpu(out, document);
    read_ram(out, document);
    read_cpu(out, document);
    read_live(out, document);
    read_cache(out, document);
    read_tier(out, document);
    read_prefix(out, prefix);
}

/// The engine mode flags, read out of the settings the engine reports for itself.
pub(super) fn flags_of(document: &Value) -> EngineFlags {
    let settings = &document["settings"];
    let prefix = &settings["prefix_cache"];
    EngineFlags {
        prefill_capacity: num(settings, "prefill_capacity"),
        kv_resident: num(settings, "kv_resident"),
        cpu_workers: num(settings, "cpu_workers"),
        spec_min_p: float(settings, "spec_min_p"),
        prefix_tail: Label::named(prefix["tail"].as_str()),
        prefix_block_tokens: num(prefix, "block_tokens"),
        prefix_retention_min: num(prefix, "retention_min"),
        conversation_cache: settings["conversation_cache"].as_bool(),
    }
}

/// The machine block: what this host reported once, with the GPU figures the engine adds to it.
pub(super) fn system_of(state: &AppState, document: &Value) -> System {
    let mut system = state.services.stats.system();
    let gpu = &document["gpu"];
    if gpu.is_object() {
        system.gpu_name = Label::named(gpu["name"].as_str());
        system.vram_total_mib = system.vram_total_mib.or(mib(gpu, "vram_total_mib"));
        system.power_enforced_w = float(&gpu["power_limits"], "enforced_w");
        system.power_default_w = float(&gpu["power_limits"], "default_w");
        system.power_max_w = float(&gpu["power_limits"], "max_w");
    }
    system.ram_total_mib = system.ram_total_mib.or(mib(&document["ram"], "total_mib"));
    system.swap_total_mib = system.swap_total_mib.or(mib(&document["ram"], "swap_total_mib"));
    system
}
