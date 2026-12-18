//! The figures the page gained for the model, the memory and the prefix cache: they are the same instant
//! `/metrics` describes, the series that are slower than a second are bounded, and what this build does not
//! report stays unreported instead of becoming a zero.
//!
//! The engine side is a synthetic double: one telemetry document and one prefix-cache summary, exactly the JSON
//! the engine publishes, fed into the views the worker copies them into. Every figure of the sample is then
//! checked against that document and against the `/metrics` document built from it at the same instant.
use crate::{
    app::{AppState, metrics_document},
    status_page::{
        SOCKET_PATH, Sample, machine,
        ring::{CORE_STEP_SECS, MAX_CORE_ROWS, MAX_CORES, MAX_SAMPLES},
        snapshot,
    },
};

use super::{FRAMES_TO_WAIT, Raw, joined, sample_at, serve, until};
use crate::request_log::rows::{ErrorClass, Outcome, Row};

/// One engine telemetry document, in the shape `leleka-memory`'s `telemetry.rs` renders it.
const ENGINE: &str = r#"{
  "version": 1, "ts_ms": 1700000000000, "uptime_s": 1234, "phase": "decode",
  "request": {"prompt_tokens": 235000, "generated_tokens": 420, "elapsed_s": 2.4},
  "gpu": {"index": 0, "util_pct": 91, "mem_util_pct": 40, "vram_used_mib": 30000, "vram_total_mib": 32607,
          "power_w": 480.5, "sm_clock_mhz": 2900, "temp_c": 61, "name": "NVIDIA GeForce RTX 5090",
          "mem_clock_mhz": 2800, "pcie_tx_kb_s": 1200, "pcie_rx_kb_s": 3400, "throttle_reasons": 0,
          "power_limits": {"enforced_w": 600.0, "default_w": 600.0, "max_w": 600.0}, "power_capped": false},
  "ram": {"total_mib": 122880, "available_mib": 70000, "process_rss_mib": 55000, "process_pinned_mib": 3000,
          "swap_used_mib": 12},
  "cpu": {"cores": 32, "process_busy_cores": 7.4, "system_busy_pct": 31.0},
  "throughput": {"prefill_tok_s_last": 5100.0, "prefill_tok_s_avg": 5050.0, "prefill_tok_s_lifetime": 5000.0,
                 "decode_tok_s_last": 176.7, "decode_tok_s_avg": 170.0, "decode_tok_s_lifetime": 168.0,
                 "decode_tok_s_live": 175.0},
  "cache": {"requests": 7, "hit_requests": 3, "hit_ratio": 0.4286, "prompt_tokens": 90000, "reused_tokens": 40000,
            "token_hit_ratio": 0.4444, "last_prompt_tokens": 1000, "last_reused_tokens": 400},
  "context": {"live_tokens": 235420, "max_tokens": 262144, "used_pct": 89.8},
  "nan_guard": {"healed_windows": 0, "unhealed_windows": 0, "last": null},
  "spec": {"rounds": 100, "tokens": 250, "tokens_per_round": 2.5},
  "expert_tier": {"groups": 10, "vram_entries": 60, "pcie_entries": 30, "cpu_entries": 10, "adaptations": 1,
                  "swaps": 2, "vram_ratio": 0.6},
  "last_request": {"request_id": "rid-7f3a", "prompt_tokens": 1000, "reused_tokens": 400, "produced_tokens": 20,
                   "rounds": 8, "tokens_per_round": 2.5, "prefill_ms": 200.0, "decode_ms": 120.0},
  "settings": {"context_tokens": 262144, "prefill_capacity": 2048, "kv_resident": 32768, "cpu_workers": 8,
               "spec_min_p": 0.3,
               "prefix_cache": {"budget_mib": 1024, "requested": "auto", "tail": "prompt", "block_tokens": 2048,
                                "retention_min": 60},
               "conversation_cache": true}
}"#;

/// One prefix-cache summary, in the shape the engine publishes it. The chain heads are in it and must never
/// reach the page.
const PREFIX: &str = r#"{
  "version": 1, "chain_version": 1, "namespace": "00000000000000ab", "block_tokens": 2048,
  "budget_bytes": 1073741824, "used_bytes": 1048576, "nodes": 2, "blocks": 6, "truncated": false,
  "heads": [{"h": "00000000000000a1", "tokens": 4096}, {"h": "00000000000000a2", "tokens": 12288}],
  "stats": {"requests": 9, "hits": 4, "shared_hits": 2, "misses": 5, "reused_tokens": 4096,
            "prompt_tokens": 9000, "admitted": 2, "rejected": 0, "evicted": 3}
}"#;

/// A state whose engine views hold that double, and whose model and profile are the ones the operator set.
fn engine_double() -> AppState {
    let state = AppState::default();
    state.model.memory.set_telemetry(Some(ENGINE.to_owned()));
    state.model.prefix_cache.set(Some(PREFIX.to_owned()));
    state
}

/// The memory split of the GPU and of the host, as the engine reported it.
fn assert_memory(sample: &Sample) {
    assert_eq!(
        (sample.vram_total_mib, sample.vram_used_mib, sample.vram_free_mib),
        (Some(32607), Some(30000), Some(2607))
    );
    assert_eq!(
        (sample.ram_total_mib, sample.ram_free_mib, sample.ram_used_mib),
        (Some(122880), Some(70000), Some(52880))
    );
    assert_eq!((sample.process_rss_mib, sample.process_pinned_mib), (Some(55000), Some(3000)));
    assert_eq!(
        sample.ram_other_mib,
        Some(0),
        "the engine holds more than the machine says is used: the rest is zero, never negative"
    );
    assert_eq!(sample.swap_used_mib, Some(12));
    assert_eq!((sample.pcie_tx_kib_s, sample.pcie_rx_kib_s), (Some(1200.0), Some(3400.0)));
}

/// The prefix cache panel and the expert tier, from both of the engine's reports.
fn assert_cache(sample: &Sample) {
    assert_eq!((sample.cache_nodes, sample.cache_blocks), (Some(2), Some(6)));
    assert_eq!((sample.cache_used_mib, sample.cache_budget_mib), (Some(1), Some(1024)));
    assert_eq!(
        (sample.cache_hits, sample.cache_shared_hits, sample.cache_misses, sample.cache_evicted),
        (Some(4), Some(2), Some(5), Some(3))
    );
    assert_eq!((sample.cache_requests, sample.cache_hit_requests), (Some(7), Some(3)));
    assert_eq!(sample.cache_token_hit_ratio, Some(0.4444));
    assert_eq!(
        (sample.expert_vram_entries, sample.expert_pcie_entries, sample.expert_cpu_entries),
        (Some(60), Some(30), Some(10))
    );
    assert_eq!(sample.expert_vram_ratio, Some(0.6));
}

/// The request in flight, which is what makes the speed charts move before the request ends.
fn assert_live(sample: &Sample) {
    assert_eq!(sample.phase, crate::status_page::snapshot::Phase::Decode);
    assert_eq!((sample.live_prompt_tokens, sample.live_generated_tokens), (Some(235000), Some(420)));
    assert_eq!(sample.live_elapsed_s, Some(2.4));
    assert_eq!((sample.context_tokens, sample.context_max), (Some(235420), Some(262144)));
    assert_eq!(sample.engine_uptime_s, Some(1234));
    assert_eq!((sample.cpu_system_pct, sample.cpu_process_cores), (Some(31.0), Some(7.4)));
    assert_eq!((sample.gpu_util_pct, sample.gpu_mem_util_pct), (Some(91.0), Some(40.0)));
}

/// A figure no source reports is `None`, and the page draws it as "not reported".
fn assert_gaps(sample: &Sample) {
    assert_eq!(sample.cache_oldest_age_s, None, "the engine does not report entry ages");
    assert_eq!(sample.cache_newest_age_s, None, "the engine does not report entry ages");
    assert_eq!(sample.swap_total_mib, None, "the engine reports swap used, not swap total");
    assert_eq!(sample.live_cached_tokens, None, "the engine reports reuse for the last request, not this one");
}

#[tokio::test]
async fn the_new_fields_are_the_engine_double_at_the_same_instant() {
    let state = engine_double();
    let (_base, server) = serve(state.clone()).await;
    let sample = snapshot::sample(&state).await;
    let document = metrics_document(&state, false).await;
    assert_memory(&sample);
    assert_cache(&sample);
    assert_live(&sample);
    assert_gaps(&sample);
    // The same figures `/metrics` publishes under its Prometheus names, read at the same instant.
    let mib = 1_048_576u64;
    assert_eq!(document["hardware"]["gpu_mem_used"].as_u64(), Some(sample.vram_used_mib.unwrap() * mib));
    assert_eq!(document["hardware"]["ram_total"].as_u64(), Some(sample.ram_total_mib.unwrap() * mib));
    assert_eq!(document["hardware"]["ram_process_rss"].as_u64(), Some(sample.process_rss_mib.unwrap() * mib));
    assert_eq!(document["hardware"]["cpu"], document["telemetry"]["cpu"]["system_busy_pct"]);
    assert_eq!(document["telemetry"]["cache"]["token_hit_ratio"].as_f64(), sample.cache_token_hit_ratio);
    assert_eq!(document["telemetry"]["expert_tier"]["vram_ratio"].as_f64(), sample.expert_vram_ratio);
    server.abort();
}

/// The model and profile block the page is told once: what is loaded, in what mode, and what is not reported.
#[tokio::test]
async fn the_header_names_the_model_and_its_profile() {
    let header = snapshot::header(&engine_double()).await;
    assert_eq!(header.model, snapshot::Label::configured(None), "this server was configured without a model");
    assert_eq!(header.concurrency_serving, Some(1));
    assert_eq!(header.context_native, header.context_max);
    assert_eq!(header.engine_uptime_s, Some(1234));
    assert_eq!(header.quantisation, snapshot::Label::absent(), "no source names the quantisation");
    assert_eq!(header.load_time_s, None, "the load phases are in the logs, not in a figure");
    assert_eq!(header.flags.prefill_capacity, Some(2048));
    assert_eq!(header.flags.kv_resident, Some(32768));
    assert_eq!(header.flags.cpu_workers, Some(8));
    assert_eq!(header.flags.prefix_block_tokens, Some(2048));
    assert_eq!(header.flags.prefix_retention_min, Some(60));
    assert_eq!(header.flags.conversation_cache, Some(true));
    assert_eq!(header.flags.prefix_tail, snapshot::Label::named(Some("prompt")));
    assert!(!header.gaps.is_empty(), "the page is told what this build cannot report");
}

/// The machine block: the GPU half from the engine, the rest from what this host says about itself. A figure
/// neither reports stays unreported; a figure the host can read on either operating system is never zero.
#[tokio::test]
async fn the_header_names_the_machine() {
    let header = snapshot::header(&engine_double()).await;
    let machine = &header.system;
    assert_eq!(machine.gpu_name, snapshot::Label::named(Some("NVIDIA GeForce RTX 5090")));
    assert_eq!(machine.vram_total_mib, Some(32607));
    assert_eq!(machine.power_enforced_w, Some(600.0));
    assert_eq!(machine.pcie_gen, None, "no source reports the PCIe generation");
    assert_ne!(machine.os, snapshot::Label::absent(), "the block always says what the operating system is");
    assert!(machine.cores_logical.is_some_and(|cores| cores > 0), "the host says how many cores it has");
    assert!(
        machine.cores_allowed.is_none_or(|cores| cores > 0),
        "which cores this process may run on, where the host says"
    );
    assert!(
        machine.ram_total_mib.is_some_and(|mib| mib > 0),
        "the host's own RAM, or the engine's where the host has none"
    );
}

/// A label is a fixed alphabet: a name that arrives as a path or as free text never keeps the shape it came in,
/// and a name that is only punctuation is the word for "not reported" rather than an empty string.
#[test]
fn a_label_cannot_carry_a_path() {
    let shown =
        serde_json::to_string(&snapshot::Label::named(Some("C:\\Users\\operator\\secrets\\api-key-file"))).unwrap();
    for forbidden in ['\\', '/', ':'] {
        assert!(!shown.contains(forbidden), "a label kept {forbidden}: {shown}");
    }
    assert_eq!(
        snapshot::Label::named(Some("/home/operator/.leleka/api-key")),
        snapshot::Label::named(Some("homeoperator.lelekaapi-key"))
    );
    assert_eq!(snapshot::Label::named(Some("   ")), snapshot::Label::absent());
    assert_eq!(
        snapshot::Label::named(Some("NVIDIA GeForce   RTX 5090")),
        snapshot::Label::named(Some("NVIDIA GeForce RTX 5090"))
    );
}

/// Every series a joining socket is given is bounded, including the ones the new panels read: the samples of the
/// ring, the rows of the heat strip, the busy periods, and the disk, which is one newest walk and not a history.
#[tokio::test]
async fn the_history_a_socket_gets_is_bounded_in_every_series() {
    let state = AppState::default();
    let stats = state.services.stats.clone();
    for at in 0..(MAX_SAMPLES as u64 + 50) {
        stats.publish(&sample_at(at * 1_000));
    }
    for at in 0..(MAX_CORE_ROWS as u64 + 60) {
        stats.publish_cores(at * CORE_STEP_SECS * 1_000, &[9u8; 128]);
    }
    for at in 0..60u64 {
        stats.note_generating(true, at * 1_000);
        stats.note_generating(false, at * 1_000 + 500);
    }
    stats.publish_disk(&machine::Disk { at_ms: 1, state_mib: Some(7), ..machine::Disk::default() });
    let (base, server) = serve(state.clone()).await;
    let (mut socket, head) = Raw::upgrade(&base, SOCKET_PATH).await;
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    socket.text().await;
    let history = socket.text().await;
    assert_eq!(history["samples"].as_array().unwrap().len(), MAX_SAMPLES);
    let rows = history["cores"].as_array().unwrap();
    assert_eq!(rows.len(), MAX_CORE_ROWS, "the heat strip kept its bound");
    assert_eq!(rows[0]["load"].as_array().unwrap().len(), MAX_CORES, "a row is bounded by the core count");
    assert_eq!(history["disk"]["state_mib"].as_u64(), Some(7), "a joining socket is shown the last disk walk");
    server.abort();
}

/// One finished request, as the request log saw it.
fn finished(at_ms: u64, prompt: u64, cached: u64) -> Row {
    Row {
        at_ms,
        outcome: Outcome::Stop,
        error_class: ErrorClass::None,
        prompt_tokens: Some(prompt),
        cached_tokens: Some(cached),
        output_tokens: Some(9),
        queue_ms: Some(4),
        ttft_ms: Some(900),
        prefill_tps: Some(5_000.0),
        decode_tps: Some(170.0),
        total_ms: 4_000,
        restart: false,
    }
}

/// The reuse tile's "last minute" and the per-minute chart read figures the sampler computes from the request
/// rows. They arrive in the same sample as the engine's own figures, so the page never mixes a minute of rows
/// with an instant of the device.
#[tokio::test]
async fn the_minute_the_page_charts_is_the_minute_of_the_request_rows() {
    let state = engine_double();
    let (base, server) = serve(state.clone()).await;
    let sampler = tokio::spawn(crate::status_page::sampler_run(state.clone()));
    let mut socket = joined(&base).await;
    let at = leleka_obs::now_ms();
    state.services.request_metrics.rows().push(finished(at, 1_000, 250));
    state.services.request_metrics.rows().push(finished(at, 3_000, 1_500));
    let mut found: Option<serde_json::Value> = None;
    for _ in 0..FRAMES_TO_WAIT {
        let frame = until(&mut socket, "sample").await;
        if frame["s"]["requests_min"].as_u64() == Some(2) {
            found = Some(frame);
            break;
        }
    }
    let frame = found.expect("the sampler pushed a sample carrying the last minute of requests");
    assert_eq!(frame["s"]["reuse_rate_min"].as_f64(), Some(43.8), "1750 of the 4000 prompt tokens");
    assert_eq!(frame["s"]["vram_used_mib"].as_u64(), Some(30_000), "the same sample carries the engine's figures");
    sampler.abort();
    server.abort();
}
