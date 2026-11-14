//! Tests of telemetry: /proc parsing, the NaN guard counters, the per-request engine line, tier shares, folding
//! of requests into rates, cache and context, in-flight progress, and nulls for unmeasured rates.

use super::*;

static SERIAL: Mutex<()> = Mutex::new(());

fn measured() -> Measured {
    Measured {
        at: Instant::now(),
        now_ms: 1,
        uptime_s: 5,
        gpu: Some(GpuSample {
            index: 0,
            util_pct: 91,
            mem_util_pct: 40,
            vram_used_mib: 30000,
            vram_total_mib: 32607,
            power_w: Some(480.0),
            sm_clock_mhz: Some(2900),
            temp_c: Some(61),
            name: Some("NVIDIA GeForce RTX 5090".into()),
            ..Default::default()
        }),
        meminfo: procfs::parse_meminfo(
            "MemTotal: 125829120 kB\nMemAvailable: 70000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        ),
        status: procfs::parse_status("VmRSS:\t55000000 kB\nVmPin:\t3000000 kB\n"),
        cores: 32,
        cpu: Some((7.4, 31.0)),
    }
}

#[test]
fn self_stat_survives_a_command_name_with_spaces_and_parentheses() {
    let line = "123 (a b) c) S 1 2 3 4 5 6 7 8 9 10 250 50 0 0 20 0 1 0";
    assert_eq!(parse_self_stat_ticks(line), Some(300));
    assert_eq!(parse_self_stat_ticks("garbage"), None);
}

#[test]
fn system_cpu_counts_idle_and_iowait_as_not_busy() {
    let (busy, total) = parse_stat_cpu("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4\n").unwrap();
    assert_eq!((busy, total), (150, 1000));
    let before = CpuReading { process_ticks: 1000, system_busy: 0, system_total: 0 };
    let after = CpuReading { process_ticks: 1740, system_busy: 150, system_total: 1000 };
    let (process, system) = cpu_usage(&before, &after, Duration::from_secs(1));
    assert!((process - 7.4).abs() < 1e-9 && (system - 15.0).abs() < 1e-9, "{process} {system}");
}

#[test]
fn the_nan_guard_reports_each_healed_and_unhealed_window() {
    let _serial = lock(&SERIAL);
    *lock(&STATE) = None;
    let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
    assert_eq!(
        (doc["nan_guard"]["healed_windows"].as_u64(), doc["nan_guard"]["unhealed_windows"].as_u64()),
        (Some(0), Some(0))
    );
    assert!(doc["nan_guard"]["last"].is_null());
    nan_guard_healed("position 4096, 4 rows, retry 1 of 2: NonFinite");
    nan_guard_healed("position 4100, 2 rows, retry 1 of 2: NonFinite");
    nan_guard_unhealed("position 8000, 4 rows, retry 2 of 2: NonFinite");
    let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
    assert_eq!(
        (doc["nan_guard"]["healed_windows"].as_u64(), doc["nan_guard"]["unhealed_windows"].as_u64()),
        (Some(2), Some(1))
    );
    assert_eq!(doc["nan_guard"]["last"], "unhealed: position 8000, 4 rows, retry 2 of 2: NonFinite");
    *lock(&STATE) = None;
}

fn engine_line(r: &RequestLine<'_>) -> String {
    use leleka_obs::{Format, Level, Settings};
    let json = Settings { min_level: Level::Info, format: Format::Json, debug: false, legacy: false };
    leleka_obs::format_line(
        &json,
        leleka_obs::EventHead { ts_ms: 1_793_613_072_345, level: Level::Info, comp: "engine", ev: "request" },
        &request_line_fields(r),
        0,
    )
}

fn assert_the_full_engine_line_carries_the_figures() {
    let full = RequestLine {
        request_id: "0b1c2d3e-4f50-4a6b-8c7d-9e0f1a2b3c4d",
        input_tokens: 182_341,
        reused_tokens: 181_900,
        output_tokens: 412,
        prefill_ms: 912.34,
        decode_ms: 5_760.0,
        produced: 412,
        rounds: 131,
        shares: Some((91.4, 5.1, 3.5)),
    };
    let text = engine_line(&full);
    for expected in [
        "\"comp\":\"engine\"",
        "\"rid\":\"0b1c2d3e",
        "\"rounds\":131",
        "\"tok_per_round\":3.15",
        "\"dec_tps\":71.5",
        "\"tier_vram_pct\":91.4",
    ] {
        assert!(text.contains(expected), "{expected} missing: {text}");
    }
    assert!(text.len() < 512, "{} bytes: {text}", text.len());
    eprintln!("ENGINE-LINE-BYTES {} {text}", text.len());
}

#[test]
fn the_engine_line_carries_the_figures_of_one_request_and_stays_small() {
    assert_the_full_engine_line_carries_the_figures();
    // without the expert tier the three shares are left out; an idle request has no rates
    let idle = engine_line(&RequestLine {
        request_id: "r",
        input_tokens: 0,
        reused_tokens: 0,
        output_tokens: 0,
        prefill_ms: 0.0,
        decode_ms: 0.0,
        produced: 0,
        rounds: 0,
        shares: None,
    });
    assert!(!idle.contains("tier_") && idle.contains("\"tok_per_round\":null"), "{idle}");
}

#[test]
fn the_tier_share_of_a_request_is_the_difference_to_the_previous_one() {
    let first = TierCounters { vram_entries: 900, pcie_entries: 60, cpu_entries: 40, ..Default::default() };
    assert_eq!(tier_shares(None, &first), (90.0, 6.0, 4.0));
    let second = TierCounters { vram_entries: 1_500, pcie_entries: 160, cpu_entries: 40, ..Default::default() };
    // 600 / 100 / 0 more entries
    let (v, p, c) = tier_shares(Some(&first), &second);
    assert!((v - 85.7).abs() < 1e-9 && (p - 14.3).abs() < 1e-9 && c == 0.0, "{v} {p} {c}");
    // counters that went back (the stack was reopened) are taken as they are
    assert_eq!(tier_shares(Some(&second), &first), (90.0, 6.0, 4.0));
}

fn report_two_requests_the_second_without_tier_counters() {
    request_started(1000);
    tokens_delivered(300);
    request_finished(1000, 400, 300, 600.0, 3000.0);
    request_detail(
        "req-1",
        100,
        Some(TierCounters {
            groups: 40,
            vram_entries: 900,
            pcie_entries: 60,
            cpu_entries: 40,
            adaptations: 2,
            swaps: 7,
        }),
    );
    request_started(1000);
    request_finished(1000, 0, 100, 1200.0, 1000.0);
    request_detail("req-2", 50, None);
}

#[test]
fn the_engine_reports_the_speculative_loop_and_the_expert_tier_per_request() {
    let _serial = lock(&SERIAL);
    *lock(&STATE) = None;
    let first: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
    assert!(first["last_request"].is_null() && first["expert_tier"].is_null());
    assert_eq!(first["spec"]["rounds"], 0);
    assert!(first["spec"]["tokens_per_round"].is_null());
    report_two_requests_the_second_without_tier_counters();
    let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
    assert_eq!(doc["spec"]["rounds"], 150);
    assert_eq!(doc["spec"]["tokens"], 400);
    assert_eq!(doc["spec"]["tokens_per_round"], 2.67);
    assert_eq!(doc["last_request"]["request_id"], "req-2");
    assert_eq!(doc["last_request"]["tokens_per_round"], 2.0);
    assert_eq!(doc["last_request"]["rounds"], 50);
    // a request without tier counters keeps the last known ones
    assert_eq!(doc["expert_tier"]["vram_entries"], 900);
    assert_eq!(doc["expert_tier"]["vram_ratio"], 0.9);
    *lock(&STATE) = None;
}

#[test]
fn requests_fold_into_rates_cache_and_context() {
    let _serial = lock(&SERIAL);
    *lock(&STATE) = None;
    set_context_max(262_144);
    request_started(100_000);
    tokens_delivered(4);
    request_finished(100_000, 80_000, 400, 4_000.0, 4_000.0);
    request_started(101_000);
    request_finished(101_000, 0, 200, 20_000.0, 2_000.0);
    let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
    assert_eq!(doc["phase"], "idle");
    assert_eq!(doc["cache"]["requests"], 2);
    assert_eq!(doc["cache"]["hit_requests"], 1);
    assert_eq!(doc["cache"]["hit_ratio"], 0.5);
    // 100000+101000 prompt tokens, 80000 reused
    assert_eq!(doc["cache"]["token_hit_ratio"], 0.398);
    // prefill: 20000 tokens in 4000 ms = 5000/s, then 101000 in 20000 ms = 5050/s
    assert_eq!(doc["throughput"]["prefill_tok_s_last"], 5050.0);
    assert_eq!(doc["throughput"]["decode_tok_s_last"], 100.0);
    assert_eq!(doc["throughput"]["decode_tok_s_lifetime"], 100.0);
    assert_eq!(doc["context"]["live_tokens"], 101_200);
    assert_eq!(doc["context"]["max_tokens"], 262_144);
    assert_eq!(doc["gpu"]["util_pct"], 91);
    assert_eq!(doc["gpu"]["temp_c"], 61);
    assert_eq!(doc["gpu"]["name"], "NVIDIA GeForce RTX 5090");
    assert!(doc["request"].is_null(), "no request in flight after the last one finished");
    assert_eq!(doc["ram"]["total_mib"], 122_880);
    assert_eq!(doc["cpu"]["process_busy_cores"], 7.4);
}

#[test]
fn a_request_in_flight_is_reported_with_its_progress() {
    let _serial = lock(&SERIAL);
    *lock(&STATE) = None;
    request_started(5_000);
    tokens_delivered(3);
    tokens_delivered(4);
    let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
    assert_eq!(doc["phase"], "decode");
    assert_eq!(doc["request"]["prompt_tokens"], 5_000);
    assert_eq!(doc["request"]["generated_tokens"], 7);
    assert!(doc["request"]["elapsed_s"].as_f64().unwrap() >= 0.0);
    request_aborted();
    let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
    assert!(doc["request"].is_null());
}

#[test]
fn an_empty_state_renders_nulls_not_zeros_for_unmeasured_rates() {
    let _serial = lock(&SERIAL);
    *lock(&STATE) = None;
    let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
    assert!(doc["throughput"]["decode_tok_s_last"].is_null());
    assert!(doc["cache"]["hit_ratio"].is_null());
    assert!(doc["context"]["used_pct"].is_null());
}

#[test]
fn the_in_flight_clocks_follow_the_instants_the_caller_read() {
    let _serial = lock(&SERIAL);
    *lock(&STATE) = None;
    let clock = leleka_obs::time::ManualClock::new();
    request_started_at(5_000, clock.now());
    clock.advance_ms(2000);
    tokens_delivered_at(3, clock.now());
    clock.advance_ms(1000);
    tokens_delivered_at(10, clock.now());
    clock.advance_ms(2000);
    let tick = Measured { at: clock.now(), ..measured() };
    let doc: serde_json::Value = serde_json::from_str(&render_now(&tick)).unwrap();
    assert_eq!(doc["request"]["elapsed_s"], 5.0);
    // 13 tokens since the first delivery, 3 s after it
    assert_eq!(doc["throughput"]["decode_tok_s_live"], 4.3);
    *lock(&STATE) = None;
}
