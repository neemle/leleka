//! The human view of the engine telemetry (`machine` of `/v1/status`).

use super::{Value, render_settings};

fn gib(mib: &Value) -> String {
    mib.as_f64()
        .map_or("?".to_owned(), |m| format!("{:.1}", m / 1024.0))
}

fn num(value: &Value) -> String {
    value.as_f64().map_or("-".to_owned(), |v| format!("{v:.0}"))
}

fn pct(value: &Value) -> String {
    value
        .as_f64()
        .map_or("-".to_owned(), |v| format!("{:.0}%", v * 100.0))
}

/// The human view of the engine telemetry document (`machine` of `/v1/status`): GPU, CPU, RAM, throughput, cache,
/// context.
pub fn render_machine(machine: &Value) -> String {
    let mut out = format!(
        "engine load ({}):\n",
        machine["phase"].as_str().unwrap_or("?")
    );
    if machine["gpu"].is_object() {
        out.push_str(&gpu_line(&machine["gpu"]));
    }
    let cpu = &machine["cpu"];
    if cpu.is_object() {
        out.push_str(&format!(
            "  cpu      {} of {} cores busy in the engine (whole system {}%)\n",
            cpu["process_busy_cores"], cpu["cores"], cpu["system_busy_pct"]
        ));
    }
    if machine["ram"].is_object() {
        out.push_str(&ram_line(&machine["ram"]));
    }
    out.push_str(&throughput_lines(&machine["throughput"]));
    out.push_str(&cache_line(&machine["cache"]));
    out.push_str(&context_line(&machine["context"]));
    if machine["settings"].is_object() {
        out.push_str("settings in force:\n");
        out.push_str(&render_settings(&machine["settings"]));
    }
    out
}

fn gpu_line(gpu: &Value) -> String {
    format!(
        "  gpu      {}% busy (memory bus {}%), VRAM {} of {} GiB{}{}{}\n",
        gpu["util_pct"],
        gpu["mem_util_pct"],
        gib(&gpu["vram_used_mib"]),
        gib(&gpu["vram_total_mib"]),
        gpu["power_w"]
            .as_f64()
            .map_or(String::new(), |w| format!(", {w:.0} W")),
        gpu["sm_clock_mhz"]
            .as_u64()
            .map_or(String::new(), |m| format!(", {m} MHz")),
        gpu["temp_c"]
            .as_u64()
            .map_or(String::new(), |t| format!(", {t} C")),
    )
}

fn ram_line(ram: &Value) -> String {
    format!(
        "  ram      {} of {} GiB available, engine {} GiB resident ({} GiB pinned), swap in use {} GiB\n",
        gib(&ram["available_mib"]),
        gib(&ram["total_mib"]),
        gib(&ram["process_rss_mib"]),
        gib(&ram["process_pinned_mib"]),
        gib(&ram["swap_used_mib"])
    )
}

fn throughput_lines(rates: &Value) -> String {
    format!(
        "  prefill  {} tok/s last, {} average, {} lifetime\n  decode   {} tok/s last, {} average, {} lifetime{}\n",
        num(&rates["prefill_tok_s_last"]),
        num(&rates["prefill_tok_s_avg"]),
        num(&rates["prefill_tok_s_lifetime"]),
        num(&rates["decode_tok_s_last"]),
        num(&rates["decode_tok_s_avg"]),
        num(&rates["decode_tok_s_lifetime"]),
        rates["decode_tok_s_live"]
            .as_f64()
            .map_or(String::new(), |v| format!(", {v:.0} now"))
    )
}

fn cache_line(cache: &Value) -> String {
    format!(
        "  cache    {} of requests hit, {} of prompt tokens reused (last request {} of {})\n",
        pct(&cache["hit_ratio"]),
        pct(&cache["token_hit_ratio"]),
        cache["last_reused_tokens"],
        cache["last_prompt_tokens"]
    )
}

fn context_line(context: &Value) -> String {
    format!(
        "  context  {} of {} tokens{}\n",
        context["live_tokens"],
        context["max_tokens"],
        context["used_pct"]
            .as_f64()
            .map_or(String::new(), |p| format!(" ({p:.1}%)"))
    )
}
