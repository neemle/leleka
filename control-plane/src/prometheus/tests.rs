//! Unit tests of the Prometheus exposition: the text format of counters, gauges and labels, the engine figures with
//! their fixed labels, unmeasured figures left out, and the choice of format by query or `Accept` header.

use super::*;
use serde_json::json;

fn document() -> Value {
    json!({
        "model": "qwen \"3.8\"", "up": true, "queue_used": 1, "queue_capacity": 64,
        "generation": {"started": 5, "completed": 3, "cancelled": 1, "failed_or_interrupted": 1},
        "totals": {
            "prompt_tokens": 1000, "reused": 400, "output_tokens": 250, "prompt_ms": 2500.0, "decode_ms": 1250.0,
            "drafts_offered": 90, "drafts_accepted": 60
        },
        "memory": {"gate_rejections": 2},
        "live": {"active": true, "elapsed_s": 3.5, "queued": 0},
        "engine": {"max_context": 262144},
        "hardware": {
            "gpu_util": 91, "gpu_mem_used": 31457280000u64, "gpu_temp": 61, "gpu_power": 480.5, "cpu": 31.0,
            "tok_s": 128.4, "tok_s_mean": 120.0, "prefill_tok_s_mean": 5050.0, "ram_used": 5.0e10
        },
        "telemetry": {"phase": "decode", "context": {"live_tokens": 101200, "used_pct": 38.6},
                       "throughput": {"decode_tok_s_last": 100.0, "decode_tok_s_lifetime": null},
                       "cache": {"requests": 2, "hit_ratio": 0.5}},
    })
}

#[test]
fn counters_gauges_and_labels_render_in_the_text_format() {
    let text = render(&document());
    assert!(text.contains(
        "# TYPE leleka_generations_started_total counter\nleleka_generations_started_total 5\n"
    ));
    assert!(text.contains("leleka_prefill_seconds_total 2.5\n"));
    assert!(text.contains("leleka_decode_seconds_total 1.25\n"));
    assert!(text.contains("leleka_up 1\n") && text.contains("leleka_generation_active 1\n"));
    assert!(text.contains(
        "# TYPE leleka_gpu_memory_used_bytes gauge\nleleka_gpu_memory_used_bytes 31457280000\n"
    ));
    assert!(text.contains("leleka_gpu_power_watts 480.5\n"));
    assert!(text.contains("leleka_context_live_tokens 101200\n"));
    // one HELP/TYPE per metric, a series per label value
    assert_eq!(
        text.matches("# TYPE leleka_decode_tokens_per_second")
            .count(),
        1
    );
    assert!(text.contains("leleka_decode_tokens_per_second{window=\"live\"} 128.4\n"));
    assert!(text.contains("leleka_decode_tokens_per_second{window=\"last\"} 100\n"));
    assert!(text.contains("leleka_decode_tokens_per_second{window=\"average\"} 120\n"));
    assert!(
        text.contains("leleka_engine_phase{phase=\"decode\"} 1\n")
            && text.contains("leleka_engine_phase{phase=\"idle\"} 0\n")
    );
    assert!(text.contains("leleka_info{model=\"qwen \\\"3.8\\\"\"} 1\n"));
}

/// The document of a running engine with the supervisor, GPU, speculation and expert-tier figures filled in.
fn engine_document() -> Value {
    let mut doc = document();
    doc["api_uptime_s"] = json!(120);
    doc["supervisor"] = json!({"uptime_s": 86400, "restarts_total": 3});
    doc["telemetry"]["uptime_s"] = json!(3600);
    doc["telemetry"]["gpu"] = json!({
        "mem_clock_mhz": 14001, "pcie_rx_kb_s": 2048, "pcie_tx_kb_s": 1024, "throttle_reasons": 0x44
    });
    doc["telemetry"]["spec"] = json!({"rounds": 100, "tokens": 320, "tokens_per_round": 3.2});
    doc["telemetry"]["expert_tier"] = json!({
        "vram_entries": 900, "pcie_entries": 60, "cpu_entries": 40, "swaps": 7, "vram_ratio": 0.9
    });
    doc
}

/// What the engine document must expose.
const ENGINE_LINES: [&str; 16] = [
    "leleka_gpu_pcie_receive_bytes_per_second 2097152\n",
    "leleka_gpu_pcie_transmit_bytes_per_second 1048576\n",
    "leleka_gpu_memory_clock_megahertz 14001\n",
    "# TYPE leleka_engine_restarts_total counter\nleleka_engine_restarts_total 3\n",
    "leleka_service_uptime_seconds 86400\n",
    "leleka_api_uptime_seconds 120\n",
    "leleka_engine_uptime_seconds 3600\n",
    "leleka_spec_tokens_per_round 3.2\n",
    "leleka_expert_tier_entries_total{tier=\"vram\"} 900\n",
    "leleka_expert_tier_entries_total{tier=\"pcie\"} 60\n",
    "leleka_expert_tier_vram_ratio 0.9\n",
    "leleka_gpu_throttled{reason=\"hw_thermal\"} 1\n",
    "leleka_gpu_throttled{reason=\"sw_power_cap\"} 1\n",
    "leleka_gpu_throttled{reason=\"hw_slowdown\"} 0\n",
    "leleka_request_ttft_seconds_bucket{le=\"+Inf\"}",
    "leleka_engine_lost_total ",
];

#[test]
fn engine_gauges_counters_and_throttle_reasons_are_exposed_with_fixed_labels() {
    let text = render(&engine_document());
    for expected in ENGINE_LINES {
        assert!(text.contains(expected), "{expected} missing:\n{text}");
    }
    // not eprintln!: tests/log_failure_sse.rs forbids it in this crate (it panics when stderr is unwritable)
    let _ = std::io::Write::write_fmt(
        &mut std::io::stderr(),
        format_args!(
            "PROM-SAMPLE
{text}
"
        ),
    );
    // one TYPE line per metric even with three tier series
    assert_eq!(
        text.matches("# TYPE leleka_expert_tier_entries_total")
            .count(),
        1
    );
    // every label value comes from a fixed list, never from a request
    for line in text
        .lines()
        .filter(|l| l.contains('{') && !l.starts_with('#'))
    {
        assert!(!line.contains("req-") && !line.contains("s-"), "{line}");
    }
}

#[test]
fn unmeasured_figures_are_not_exposed() {
    let text = render(&document());
    // null in the document: no lifetime decode rate, no GPU clock, no swap
    assert!(!text.contains("window=\"lifetime\""));
    assert!(!text.contains("leleka_gpu_sm_clock_megahertz"));
    let bare = render(&json!({"model": "m", "up": false}));
    assert!(bare.contains("leleka_up 0\n"));
    assert!(!bare.contains("leleka_gpu_") && !bare.contains("leleka_engine_phase"));
    // every line is HELP, TYPE or a sample
    for line in text.lines() {
        assert!(
            line.starts_with("# HELP ")
                || line.starts_with("# TYPE ")
                || line.starts_with("leleka_"),
            "{line}"
        );
    }
}

#[test]
fn the_format_is_chosen_by_query_or_accept() {
    assert!(wanted(Some("format=prometheus"), None));
    assert!(wanted(Some("requests=all&format=openmetrics"), None));
    assert!(!wanted(Some("format=json"), Some("text/plain")));
    assert!(!wanted(None, None));
    assert!(!wanted(None, Some("*/*")));
    assert!(!wanted(None, Some("application/json")));
    // what a Prometheus server sends
    assert!(wanted(
        None,
        Some("application/openmetrics-text;version=1.0.0,text/plain;version=0.0.4;q=0.5,*/*;q=0.1")
    ));
    assert!(wanted(None, Some("text/plain")));
    // a browser or SDK that prefers JSON keeps the JSON document
    assert!(!wanted(None, Some("application/json, text/plain, */*")));
}
