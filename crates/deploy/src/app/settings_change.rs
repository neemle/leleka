//! `leleka reconfigure`: ask the supervisor, persist the settings or restart, and render the effective values.

#[allow(unused_imports)]
use super::*;

/// `leleka reconfigure`.
///
/// Runtime settings go to the running engine through the gateway (`POST /v1/reconfigure`, same API key as every request). A
/// budget or preset change cannot be made that way: it is handed to the supervisor, which restarts only the engine process.
/// `--persist` then writes the result into `leleka.json` (through the supervisor when one runs, directly otherwise).
pub(super) async fn reconfigure(opts: UpOptions, args: ReconfigureArgs) -> i32 {
    let paths = opts.dirs.paths();
    let supervised = crate::plan::service_running(&paths);
    if args.needs_restart() {
        return reconfigure_by_restart(&opts, &args, supervised).await;
    }
    let settings = serde_json::Value::Object(args.settings.clone()).to_string();
    let api = crate::config::RunConfig::read(&paths.run_config())
        .map(|config| config.ports.api)
        .unwrap_or_else(|_| opts.ports.api.clone());
    let Ok(key) = std::fs::read_to_string(paths.api_key()) else {
        eprintln!(
            "leleka: no API key in {} (is the service prepared?)",
            paths.api_key().display()
        );
        return 1;
    };
    let Some(address) = crate::config::probe_address(&api) else {
        eprintln!("leleka: cannot reach the API address {api}");
        return 1;
    };
    let persist = args.persist.then_some(PersistTarget {
        paths: &paths,
        settings: &args.settings,
        supervised,
    });
    send_reconfigure(address, key.trim_end(), &settings, opts.json, persist).await
}

/// POST the settings document to the gateway at `address` (a loopback address) and print the answer. Shared with the WSL bridge.
pub async fn send_reconfigure(
    address: std::net::SocketAddr,
    key: &str,
    settings: &str,
    json: bool,
    persist: Option<PersistTarget<'_>>,
) -> i32 {
    eprintln!(
        "leleka: reconfiguring {settings}; the engine reopens its serve stack (tens of seconds, requests wait meanwhile)"
    );
    let response = crate::http::post_json(
        address,
        "/v1/reconfigure",
        Some(key),
        settings,
        std::time::Duration::from_secs(1900),
    )
    .await;
    match response {
        Ok(response) => {
            let document: Value = serde_json::from_str(&response.body).unwrap_or(Value::Null);
            let mut persisted = None;
            if response.status == 200
                && let Some(target) = &persist
            {
                persisted =
                    Some(persist_settings(target.paths, target.settings, target.supervised).await);
            }
            if json {
                let mut shown = document.clone();
                if let (Some(object), Some(result)) = (shown.as_object_mut(), &persisted) {
                    object.insert("persisted".into(), json!(result.is_ok()));
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&shown).unwrap_or(response.body)
                );
            } else if response.status == 200 {
                println!("reconfigured; the engine runs with:");
                print!("{}", render_settings(&document["settings"]));
                match &persisted {
                    Some(Ok(note)) => println!("persisted: {note}"),
                    Some(Err(why)) => eprintln!(
                        "leleka: the engine runs with the new settings, but they were not persisted: {why}"
                    ),
                    None => {}
                }
            } else {
                let message = document["error"]["message"]
                    .as_str()
                    .unwrap_or(&response.body);
                eprintln!(
                    "leleka: the change was refused (HTTP {}): {message}",
                    response.status
                );
            }
            i32::from(response.status != 200 || persisted.is_some_and(|result| result.is_err()))
        }
        Err(message) => {
            eprintln!("leleka: {message}");
            1
        }
    }
}

/// `--persist` after a runtime change: the supervisor records it in the configuration it holds (so that a restart of the engine
/// keeps it) and writes the file; with no supervisor the file is edited directly.
pub(super) async fn persist_settings(
    paths: &crate::layout::Paths,
    settings: &serde_json::Map<String, Value>,
    supervised: bool,
) -> Result<String, String> {
    if !supervised {
        let changed = crate::reconfigure::persist_offline(paths, settings)?;
        return Ok(format!(
            "leleka.json updated ({} changed; no supervisor was running)",
            changed.len()
        ));
    }
    let request = crate::reconfigure::Request {
        id: crate::reconfigure::new_request_id(),
        settings: settings.clone(),
        persist: true,
        ..Default::default()
    };
    let outcome =
        ask_supervisor(paths, &request, std::time::Duration::from_secs(60), false).await?;
    if outcome.state == crate::reconfigure::State::Done && outcome.persisted {
        Ok(outcome.message)
    } else {
        Err(outcome.message)
    }
}

/// Leave `request` for the supervisor and wait for its answer (`running` answers are progress, not the end).
pub(super) async fn ask_supervisor(
    paths: &crate::layout::Paths,
    request: &crate::reconfigure::Request,
    limit: std::time::Duration,
    show_progress: bool,
) -> Result<crate::reconfigure::Outcome, String> {
    use crate::reconfigure::{State, read_outcome, write_request};
    write_request(paths, request)?;
    let started = std::time::Instant::now();
    let mut last = String::new();
    loop {
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        match read_outcome(paths, &request.id) {
            Some(outcome) if outcome.state != State::Running => return Ok(outcome),
            Some(outcome) if show_progress && outcome.message != last => {
                eprintln!("leleka: {}", outcome.message);
                last = outcome.message;
            }
            _ => {}
        }
        if !crate::plan::service_running(paths) {
            return Err("the supervisor stopped before it answered; see the service log".into());
        }
        if started.elapsed() > limit {
            let _ = std::fs::remove_file(paths.reconfigure_request());
            return Err(format!(
                "the supervisor did not answer within {} s",
                limit.as_secs()
            ));
        }
    }
}

/// A budget or preset change: the supervisor restarts the engine process with the new numbers.
pub(super) async fn reconfigure_by_restart(
    opts: &UpOptions,
    args: &ReconfigureArgs,
    supervised: bool,
) -> i32 {
    let paths = opts.dirs.paths();
    if !supervised {
        eprintln!(
            "leleka: --gpu-budget-gib and --preset restart the engine process under the supervisor, and no supervisor runs for {}; start the service first (`leleka up`), or change the budget there: `leleka up --gpu-budget-gib N --preset P`",
            paths.dirs.state.display()
        );
        return 1;
    }
    let load_timeout = crate::config::RunConfig::read(&paths.run_config())
        .map_or(1800, |config| config.load_timeout_s);
    let request = crate::reconfigure::Request {
        id: crate::reconfigure::new_request_id(),
        gpu_budget_gib: args.gpu_budget_gib,
        preset: args.preset,
        settings: args.settings.clone(),
        persist: args.persist,
    };
    eprintln!(
        "leleka: asking the supervisor to restart the engine with the new settings (the model loads again; the gateway and the API keep their ports)"
    );
    // two engine starts at worst (the new one fails, the previous one is restored), plus the stop and the host checks
    let limit = std::time::Duration::from_secs(2 * load_timeout + 300);
    let outcome = match ask_supervisor(&paths, &request, limit, !opts.json).await {
        Ok(outcome) => outcome,
        Err(why) => {
            eprintln!("leleka: {why}");
            return 1;
        }
    };
    let done = outcome.state == crate::reconfigure::State::Done;
    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&outcome).unwrap_or_default()
        );
    } else if done {
        println!("reconfigured: {}", outcome.message);
        if let Some(effective) = &outcome.effective {
            print!("{}", render_effective(effective));
        }
    } else {
        eprintln!("leleka: the change was not made: {}", outcome.message);
    }
    i32::from(!done)
}

/// The numbers in force after a restart-in-place, one line each.
pub fn render_effective(effective: &Value) -> String {
    let Some(object) = effective.as_object() else {
        return String::new();
    };
    let mut out = String::new();
    for (key, value) in object {
        if !value.is_null() {
            out.push_str(&format!("  {key:20} {value}\n"));
        }
    }
    out
}

/// The settings block of the engine, one line per member.
pub fn render_settings(settings: &Value) -> String {
    let Some(object) = settings.as_object() else {
        return String::new();
    };
    let mut out = String::new();
    for (key, value) in object {
        if key == "prefix_cache" && value.is_object() {
            out.push_str(&format!(
                "  prefix cache  {} MiB requested {}, tail {}, block {} tokens, kept {} min\n",
                value["budget_mib"]
                    .as_u64()
                    .map_or("?".to_owned(), |m| m.to_string()),
                value["requested"],
                value["tail"].as_str().unwrap_or("?"),
                value["block_tokens"],
                value["retention_min"]
            ));
        } else if key == "prefix_cache" {
            out.push_str("  prefix cache  off\n");
        } else {
            out.push_str(&format!("  {key:13} {value}\n"));
        }
    }
    out
}

/// The human view of the engine telemetry document (`machine` of `/v1/status`): GPU, CPU, RAM, throughput, cache, context.
pub fn render_machine(machine: &Value) -> String {
    let gib = |mib: &Value| {
        mib.as_f64()
            .map_or("?".to_owned(), |m| format!("{:.1}", m / 1024.0))
    };
    let num = |value: &Value| value.as_f64().map_or("-".to_owned(), |v| format!("{v:.0}"));
    let pct = |value: &Value| {
        value
            .as_f64()
            .map_or("-".to_owned(), |v| format!("{:.0}%", v * 100.0))
    };
    let mut out = format!(
        "engine load ({}):\n",
        machine["phase"].as_str().unwrap_or("?")
    );
    let gpu = &machine["gpu"];
    if gpu.is_object() {
        out.push_str(&format!(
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
        ));
    }
    let cpu = &machine["cpu"];
    if cpu.is_object() {
        out.push_str(&format!(
            "  cpu      {} of {} cores busy in the engine (whole system {}%)\n",
            cpu["process_busy_cores"], cpu["cores"], cpu["system_busy_pct"]
        ));
    }
    let ram = &machine["ram"];
    if ram.is_object() {
        out.push_str(&format!(
            "  ram      {} of {} GiB available, engine {} GiB resident ({} GiB pinned), swap in use {} GiB\n",
            gib(&ram["available_mib"]), gib(&ram["total_mib"]), gib(&ram["process_rss_mib"]), gib(&ram["process_pinned_mib"]), gib(&ram["swap_used_mib"])
        ));
    }
    let rates = &machine["throughput"];
    out.push_str(&format!(
        "  prefill  {} tok/s last, {} average, {} lifetime\n",
        num(&rates["prefill_tok_s_last"]),
        num(&rates["prefill_tok_s_avg"]),
        num(&rates["prefill_tok_s_lifetime"])
    ));
    out.push_str(&format!(
        "  decode   {} tok/s last, {} average, {} lifetime{}\n",
        num(&rates["decode_tok_s_last"]),
        num(&rates["decode_tok_s_avg"]),
        num(&rates["decode_tok_s_lifetime"]),
        rates["decode_tok_s_live"]
            .as_f64()
            .map_or(String::new(), |v| format!(", {v:.0} now"))
    ));
    let cache = &machine["cache"];
    out.push_str(&format!(
        "  cache    {} of requests hit, {} of prompt tokens reused (last request {} of {})\n",
        pct(&cache["hit_ratio"]),
        pct(&cache["token_hit_ratio"]),
        cache["last_reused_tokens"],
        cache["last_prompt_tokens"]
    ));
    let context = &machine["context"];
    out.push_str(&format!(
        "  context  {} of {} tokens{}\n",
        context["live_tokens"],
        context["max_tokens"],
        context["used_pct"]
            .as_f64()
            .map_or(String::new(), |p| format!(" ({p:.1}%)"))
    ));
    if machine["settings"].is_object() {
        out.push_str("settings in force:\n");
        out.push_str(&render_settings(&machine["settings"]));
    }
    out
}
