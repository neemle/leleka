//! Unit tests of the machine view of `leleka status`: it names every figure the operator asked for (GPU, CPU, RAM,
//! throughput, cache, context), lists every settings member and the prefix cache on one line, and leaves out a block
//! that is missing instead of inventing it.

use super::render_machine;
use serde_json::json;

fn operator_figures() -> serde_json::Value {
    json!({
        "phase": "decode",
        "gpu": {
            "util_pct": 91, "mem_util_pct": 40, "vram_used_mib": 30000, "vram_total_mib": 32607,
            "power_w": 480.0, "sm_clock_mhz": 2900
        },
        "cpu": {"cores": 32, "process_busy_cores": 7.4, "system_busy_pct": 31.0},
        "ram": {
            "total_mib": 122880, "available_mib": 70000, "process_rss_mib": 55000,
            "process_pinned_mib": 3000, "swap_used_mib": 0
        },
        "throughput": {
            "prefill_tok_s_last": 5050.0, "prefill_tok_s_avg": 5010.0, "prefill_tok_s_lifetime": 5030.0,
            "decode_tok_s_last": 131.0, "decode_tok_s_avg": 129.0, "decode_tok_s_lifetime": 128.5,
            "decode_tok_s_live": 135.2
        },
        "cache": {
            "hit_ratio": 0.87, "token_hit_ratio": 0.91, "last_reused_tokens": 175104,
            "last_prompt_tokens": 179968
        },
        "context": {"live_tokens": 179968, "max_tokens": 262144, "used_pct": 68.65}
    })
}

#[test]
fn the_machine_view_names_every_figure_the_operator_asked_for() {
    let text = render_machine(&operator_figures());
    for needle in [
        "engine load (decode)",
        "91% busy",
        "VRAM 29.3 of 31.8 GiB",
        "480 W",
        "7.4 of 32 cores",
        "prefill  5050 tok/s",
        "decode   131 tok/s",
        "135 now",
        "87% of requests",
        "91% of prompt",
        "179968 of 262144 tokens (68.7%)",
    ] {
        assert!(
            text.contains(needle),
            "{needle}\
{text}"
        );
    }
}

#[test]
fn the_settings_block_lists_every_member_and_the_prefix_cache_on_one_line() {
    let text = super::render_settings(&json!({
        "context_tokens": 65536, "prefill_capacity": 8192, "cpu_workers": 8,
        "prefix_cache": {
            "budget_mib": 20480, "requested": 20480, "tail": "reply", "block_tokens": 8192,
            "retention_min": 60
        }
    }));
    for needle in [
        "context_tokens",
        "65536",
        "prefill_capacity",
        "cpu_workers",
        "prefix cache  20480 MiB requested 20480, tail reply, block 8192 tokens, kept 60 min",
    ] {
        assert!(
            text.contains(needle),
            "{needle}
{text}"
        );
    }
    assert!(super::render_settings(&json!({"prefix_cache": null})).contains("prefix cache  off"));
}

#[test]
fn missing_blocks_are_left_out_not_invented() {
    let text = render_machine(
        &json!({"phase": "idle", "gpu": null, "cpu": null, "ram": null,
        "throughput": {}, "cache": {}, "context": {"live_tokens": 0, "max_tokens": 8192}}),
    );
    assert!(
        !text.contains("  gpu ") && !text.contains("  cpu ") && !text.contains("  ram "),
        "{text}"
    );
    assert!(text.contains("prefill  - tok/s"));
}
