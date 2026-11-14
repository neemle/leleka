//! Unit tests of `leleka logs` and `leleka report`: parsing of old and new log lines, reading rotated generations,
//! the filters, joining the API record and the engine line of a request, the summary, scrubbing of credentials, and
//! the opt-in report that holds no secret, no text and no home directory.

use super::*;

fn api_line(rid: &str, ts: &str, fin: &str, ttft: u64, tps: f64) -> String {
    format!(
        "{{\"ts\":\"{ts}\",\"lvl\":\"info\",\"comp\":\"api\",\"ev\":\"request\",\"rid\":\"{rid}\",\"sid\":\"s-1\",\
        \"ep\":\"responses\",\"fin\":\"{fin}\",\"ptok\":1000,\"ctok\":900,\"otok\":50,\"ttft_ms\":{ttft},\
        \"dec_tps\":{tps},\"ms\":5000,\"restart\":false,\"err\":\"none\"}}"
    )
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("leleka-logview-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn json_lines_old_supervisor_lines_and_free_text_all_parse() {
    let e = parse_line(
        &api_line("req-1", "2026-11-02T10:00:00.250Z", "stop", 800, 70.5),
        "requests",
    );
    assert_eq!(
        (e.comp.as_str(), e.ev.as_str(), e.level),
        ("api", "request", Level::Info)
    );
    assert_eq!(e.fields["rid"], "req-1");
    assert!(e.ts_ms.is_some() && !e.fields.contains_key("ts"));
    let old = parse_line(
        "2026-11-02T10:00:00Z leleka: engine exited (signal 9); the API reports not-ready",
        "leleka",
    );
    assert_eq!((old.level, old.ts_ms.is_some()), (Level::Warn, true));
    assert_eq!(
        old.fields["msg"],
        "engine exited (signal 9); the API reports not-ready"
    );
    let text = parse_line("loading 4096 experts", "engine");
    assert_eq!(
        (text.ts_ms, text.comp.as_str(), text.level),
        (None, "engine", Level::Info)
    );
    assert_eq!(
        parse_line("thread 'main' panicked at x.rs:1", "engine").level,
        Level::Error
    );
}

#[test]
fn rotated_generations_are_read_oldest_first_and_filters_apply() {
    let dir = scratch("gens");
    write_generations(&dir);
    check_requests_come_in_time_order(&dir);
    check_the_minimum_level_filter(&dir);
    check_the_since_filter(&dir);
    check_the_tail_limit(&dir);
    check_the_request_filter(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Three generations of `api.log`, the live one with a warning and a line of free text.
fn write_generations(dir: &Path) {
    let name = |s: &str| dir.join(s);
    std::fs::write(
        name("api.log.2"),
        format!(
            "{}\n",
            api_line("req-a", "2026-11-02T09:00:00.000Z", "stop", 1, 1.0)
        ),
    )
    .unwrap();
    std::fs::write(
        name("api.log.1"),
        format!(
            "{}\n",
            api_line("req-b", "2026-11-02T09:30:00.000Z", "length", 2, 2.0)
        ),
    )
    .unwrap();
    std::fs::write(
        name("api.log"),
        format!(
            "{}\n{{\"ts\":\"2026-11-02T10:05:00.000Z\",\"lvl\":\"warn\",\"comp\":\"api\",\
            \"ev\":\"engine_lost\",\"reason\":\"gone\"}}\nnot json at all\n",
            api_line("req-c", "2026-11-02T10:00:00.000Z", "error", 3, 3.0)
        ),
    )
    .unwrap();
}

fn check_requests_come_in_time_order(dir: &Path) {
    let all = collect(
        dir,
        &Filter {
            tail: 100,
            ..Filter::default()
        },
    );
    let ids: Vec<_> = all
        .iter()
        .filter_map(|e| e.fields.get("rid").and_then(Value::as_str))
        .collect();
    assert_eq!(ids, ["req-a", "req-b", "req-c"]);
    assert_eq!(
        all.len(),
        5,
        "the free-text line is kept, next to its neighbours in time"
    );
}

fn check_the_minimum_level_filter(dir: &Path) {
    let warn = collect(
        dir,
        &Filter {
            min_level: Level::Warn,
            tail: 100,
            ..Filter::default()
        },
    );
    assert!(
        warn.iter().all(|e| e.level >= Level::Warn) && warn.iter().any(|e| e.ev == "engine_lost")
    );
}

fn check_the_since_filter(dir: &Path) {
    let since = parse_utc_ms("2026-11-02T09:45:00Z").unwrap();
    let recent = collect(
        dir,
        &Filter {
            since_ms: Some(since),
            tail: 100,
            ..Filter::default()
        },
    );
    assert!(
        recent.iter().all(|e| e.ts_ms.unwrap() >= since) && recent.len() == 3,
        "{recent:?}"
    );
}

fn check_the_tail_limit(dir: &Path) {
    let tail = collect(
        dir,
        &Filter {
            tail: 2,
            ..Filter::default()
        },
    );
    assert_eq!(tail.len(), 2);
}

fn check_the_request_filter(dir: &Path) {
    let by_id = collect(
        dir,
        &Filter {
            request: Some("REQ-b".into()),
            tail: 100,
            ..Filter::default()
        },
    );
    assert_eq!(by_id.len(), 1);
}

#[test]
fn the_api_record_and_the_engine_line_of_a_request_join_by_id() {
    let engine = "{\"ts\":\"2026-11-02T10:00:00.100Z\",\"lvl\":\"info\",\"comp\":\"engine\",\"ev\":\"request\",\
        \"rid\":\"req-1\",\"rounds\":10,\"tok_per_round\":3.2,\"tier_vram_pct\":91.5}";
    let entries = vec![
        parse_line(
            &api_line("req-1", "2026-11-02T10:00:01.000Z", "stop", 800, 70.0),
            "requests",
        ),
        parse_line(engine, "engine"),
        parse_line(
            &api_line("req-2", "2026-11-02T10:00:02.000Z", "stop", 900, 71.0),
            "requests",
        ),
    ];
    let joined = join_requests(&entries);
    assert_eq!(joined.len(), 2);
    assert_eq!(joined[0]["eng_rounds"], 10);
    assert_eq!(joined[0]["eng_tok_per_round"], 3.2);
    assert!(joined[1].get("eng_rounds").is_none());
    assert_eq!(joined[0]["ts"], "2026-11-02T10:00:01.000Z");
}

#[test]
fn the_summary_has_percentiles_outcomes_and_the_cache_ratio() {
    let records: Vec<Value> = (1..=10)
        .map(|i| {
            json!({
                "fin": if i == 10 { "error" } else { "stop" }, "err": if i == 10 { "stall" } else { "none" },
                "ptok": 1000, "ctok": 900, "ttft_ms": i * 100, "dec_tps": 60.0, "restart": i == 10
            })
        })
        .collect();
    let s = summarize(&records);
    assert_eq!(s["count"], 10);
    assert_eq!(s["outcomes"]["stop"], 9);
    assert_eq!(s["errors"]["stall"], 1);
    assert_eq!(s["during_engine_restart"], 1);
    assert_eq!(s["cache_hit_ratio"], 0.9);
    assert_eq!(s["ttft_ms"]["p50"], 600.0);
    assert_eq!(s["ttft_ms"]["max"], 1000.0);
    assert_eq!(summarize(&[])["count"], 0);
}

#[test]
fn the_display_scrubs_a_credential_that_an_older_writer_left_in_a_line() {
    leleka_obs::register_secret("tok-display-secret-0123456789abcdef");
    let entry = parse_line(
        "{\"ts\":\"2026-11-02T10:00:00.000Z\",\"lvl\":\"warn\",\"comp\":\"engine\",\"ev\":\"msg\",\"msg\":\"reply said \
        tok-display-secret-0123456789abcdef\"}",
        "engine",
    );
    let shown = redact::scrub(&render_entry(&entry)).into_owned();
    assert!(!shown.contains("tok-display-secret"), "{shown}");
    assert!(shown.contains("WARN") && shown.contains("engine"));
}

#[test]
fn since_takes_durations_and_times() {
    let now = parse_utc_ms("2026-11-02T12:00:00Z").unwrap();
    assert_eq!(
        parse_since("30m", now).unwrap(),
        parse_utc_ms("2026-11-02T11:30:00Z").unwrap()
    );
    assert_eq!(
        parse_since("2026-11-02T08:00:00Z", now).unwrap(),
        parse_utc_ms("2026-11-02T08:00:00Z").unwrap()
    );
    assert!(parse_since("yesterday", now).is_err());
    check_filter_refusals(now);
}

fn check_filter_refusals(now: u64) {
    assert!(
        filter_from(
            &LogsArgs {
                request: Some("abc".into()),
                ..Default::default()
            },
            now
        )
        .is_err()
    );
    assert!(
        filter_from(
            &LogsArgs {
                level: Some("loud".into()),
                ..Default::default()
            },
            now
        )
        .is_err()
    );
}

fn inputs_with_secrets() -> ReportInputs {
    let leaked_warning = parse_line(
        "{\"ts\":\"2026-11-02T10:05:00.000Z\",\"lvl\":\"warn\",\"comp\":\"api\",\"ev\":\"msg\",\"msg\":\"upstream said \
        Authorization: Bearer abcdef0123456789abcdef0123456789 and the key sk-report-secret-key-0123456789\"}",
        "api",
    );
    ReportInputs {
        now_ms: parse_utc_ms("2026-11-02T10:10:00Z").unwrap(),
        version: "leleka 0.1.0\ncommit       abc (clean)".into(),
        config: Some(json!({
            "profile": "workstation", "assets_hint": "/home/para/work/leleka/models",
            "prompt": "my private prompt text", "api_key": "sk-report-secret-key-0123456789"
        })),
        expert_tier: Some(json!({"on": true, "sha256": "8f59b4aa", "reason": ""})),
        host: json!({"os": "linux", "gpus": [{"name": "NVIDIA GeForce RTX 5090"}]}),
        service: Some(json!({"phase": "ready", "engine_restarts_total": 2})),
        recent: vec![json!({
            "rid": "req-1", "fin": "stop", "ptok": 10, "ttft_ms": 5,
            "content": "model said hello", "note": "see /home/para/x"
        })],
        warnings: vec![leaked_warning],
        log_files: vec![("api.log".into(), 123)],
    }
}

#[test]
fn the_report_holds_no_secret_no_text_and_no_home_directory() {
    redact::register_secret("sk-report-secret-key-0123456789");
    let report = build_report(&inputs_with_secrets(), Some("/home/para"));
    let text = serde_json::to_string_pretty(&report).unwrap();
    for leaked in [
        "sk-report-secret",
        "abcdef0123456789",
        "private prompt",
        "model said hello",
        "/home/para",
    ] {
        assert!(
            !text.contains(leaked),
            "{leaked} leaked into the report:\n{text}"
        );
    }
    for kept in [
        "workstation",
        "RTX 5090",
        "\"engine_restarts_total\": 2",
        "req-1",
        "8f59b4aa",
        "~/x",
    ] {
        assert!(text.contains(kept), "{kept} missing:\n{text}");
    }
    assert_eq!(report["report_version"], 1);
    assert!(text.len() < 8 * 1024, "{} bytes", text.len());
}

fn report_options_with_one_request(dir: &Path) -> crate::cli::UpOptions {
    let state = dir.join("state");
    std::fs::create_dir_all(state.join("logs")).unwrap();
    std::fs::write(
        state.join("logs").join("requests.log"),
        format!(
            "{}\n",
            api_line("req-9", "2026-11-02T10:00:00.000Z", "stop", 800, 70.0)
        ),
    )
    .unwrap();
    let dirs = crate::layout::Dirs {
        prefix: dir.join("prefix"),
        state,
        assets: dir.join("assets"),
    };
    crate::cli::tests_options(dirs)
}

#[test]
fn the_report_is_written_only_with_the_opt_in_and_never_over_a_network() {
    let dir = scratch("report");
    let opts = report_options_with_one_request(&dir);
    let out = dir.join("out.json");
    let without_opt_in = ReportArgs {
        out: Some(out.display().to_string()),
        last: 10,
        yes: false,
    };
    assert_eq!(run_report(&opts, &without_opt_in), 3);
    assert!(!out.exists(), "no file without --yes");
    let with_opt_in = ReportArgs {
        yes: true,
        ..without_opt_in
    };
    assert_eq!(run_report(&opts, &with_opt_in), 0);
    let written: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(written["requests"]["last"][0]["rid"], "req-9");
    assert_eq!(written["requests"]["summary"]["count"], 1);
    assert!(!dir.join("out.json.tmp").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

fn write_three_recent_requests(dir: &Path, now: u64) {
    let line = |i: u64, fin: &str| {
        api_line(
            &format!("req-{i}"),
            &format_utc_ms(now - 60_000 + i),
            fin,
            1000 + i,
            80.0,
        )
    };
    std::fs::write(
        dir.join("requests.log"),
        format!(
            "{}\n{}\n{}\n",
            line(1, "stop"),
            line(2, "error"),
            line(3, "stop")
        ),
    )
    .unwrap();
}

#[test]
fn the_status_line_summarises_the_last_quarter_hour() {
    let dir = scratch("statusline");
    let now = now_ms();
    write_three_recent_requests(&dir, now);
    let text = recent_requests_line(&dir, now).unwrap();
    assert!(
        text.contains("3 in the last 15 min (1 failed)")
            && text.contains("decode p50 80.0 tok/s")
            && text.contains("cache hit 90%"),
        "{text}"
    );
    assert_eq!(recent_requests_line(&scratch("empty"), now), None);
    let _ = std::fs::remove_dir_all(&dir);
}
