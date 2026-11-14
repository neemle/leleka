//! `leleka reconfigure`: ask the supervisor, persist the settings or restart, and render the effective values.

use leleka_obs::time::{Clock as _, SystemClock};
use super::{PersistTarget, ReconfigureArgs, UpOptions, Value, json};

/// `leleka reconfigure`.
///
/// Runtime settings go to the running engine through the gateway (`POST /v1/reconfigure`, same API key as every
/// request). A budget or preset change cannot be made that way: it is handed to the supervisor, which restarts only the
/// engine process. `--persist` then writes the result into `leleka.json` (through the supervisor when one runs,
/// directly otherwise).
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

/// POST the settings document to the gateway at `address` (a loopback address) and print the answer. Shared with the
/// WSL bridge.
pub async fn send_reconfigure(
    address: std::net::SocketAddr,
    key: &str,
    settings: &str,
    json: bool,
    persist: Option<PersistTarget<'_>>,
) -> i32 {
    eprintln!(
        "leleka: reconfiguring {settings}; the engine reopens its serve stack (tens of seconds, requests wait \
        meanwhile)"
    );
    let response = post_settings(address, key, settings).await;
    match response {
        Ok(response) => {
            let persisted = match &persist {
                Some(target) if response.status == 200 => {
                    Some(persist_settings(target.paths, target.settings, target.supervised).await)
                }
                _ => None,
            };
            print_reconfigure_answer(&response, persisted.as_ref(), json);
            i32::from(response.status != 200 || persisted.is_some_and(|result| result.is_err()))
        }
        Err(message) => {
            eprintln!("leleka: {message}");
            1
        }
    }
}

async fn post_settings(
    address: std::net::SocketAddr,
    key: &str,
    settings: &str,
) -> Result<crate::http::Response, String> {
    crate::http::post_json(
        address,
        "/v1/reconfigure",
        Some(key),
        settings,
        std::time::Duration::from_secs(1900),
    )
    .await
}

/// The answer of the gateway: the JSON document with `persisted` added, or the settings in force, or why it was
/// refused.
fn print_reconfigure_answer(
    response: &crate::http::Response,
    persisted: Option<&Result<String, String>>,
    json: bool,
) {
    let document: Value = serde_json::from_str(&response.body).unwrap_or(Value::Null);
    if json {
        let mut shown = document.clone();
        if let (Some(object), Some(result)) = (shown.as_object_mut(), persisted) {
            object.insert("persisted".into(), json!(result.is_ok()));
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&shown).unwrap_or_else(|_| response.body.clone())
        );
    } else if response.status == 200 {
        println!("reconfigured; the engine runs with:");
        print!("{}", render_settings(&document["settings"]));
        print_persisted(persisted);
    } else {
        let message = document["error"]["message"]
            .as_str()
            .unwrap_or(&response.body);
        eprintln!(
            "leleka: the change was refused (HTTP {}): {message}",
            response.status
        );
    }
}

fn print_persisted(persisted: Option<&Result<String, String>>) {
    match persisted {
        Some(Ok(note)) => println!("persisted: {note}"),
        Some(Err(why)) => eprintln!(
            "leleka: the engine runs with the new settings, but they were not persisted: {why}"
        ),
        None => {}
    }
}

/// `--persist` after a runtime change: the supervisor records it in the configuration it holds (so that a restart of
/// the engine keeps it) and writes the file; with no supervisor the file is edited directly.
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
    let started = SystemClock.now();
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
            return Err(give_up_waiting(paths, limit));
        }
    }
}

/// The supervisor did not answer in time: withdraw the request.
fn give_up_waiting(paths: &crate::layout::Paths, limit: std::time::Duration) -> String {
    let _ = std::fs::remove_file(paths.reconfigure_request());
    format!("the supervisor did not answer within {} s", limit.as_secs())
}

fn refuse_without_a_supervisor(paths: &crate::layout::Paths) -> i32 {
    eprintln!(
        "leleka: --gpu-budget-gib and --preset restart the engine process under the supervisor, and no supervisor \
        runs for {}; start the service first (`leleka up`), or change the budget there: `leleka up \
        --gpu-budget-gib N --preset P`",
        paths.dirs.state.display()
    );
    1
}

/// A budget or preset change: the supervisor restarts the engine process with the new numbers.
pub(super) async fn reconfigure_by_restart(
    opts: &UpOptions,
    args: &ReconfigureArgs,
    supervised: bool,
) -> i32 {
    let paths = opts.dirs.paths();
    if !supervised {
        return refuse_without_a_supervisor(&paths);
    }
    let load_timeout = crate::config::RunConfig::read(&paths.run_config())
        .map_or(1800, |config| config.load_timeout_s);
    let request = restart_request(args);
    eprintln!(
        "leleka: asking the supervisor to restart the engine with the new settings (the model loads again; the gateway \
        and the API keep their ports)"
    );
    // two engine starts at worst (the new one fails, the previous one is restored), plus the stop and the host checks
    let limit = std::time::Duration::from_secs(2 * load_timeout + 300);
    match ask_supervisor(&paths, &request, limit, !opts.json).await {
        Ok(outcome) => print_restart_outcome(&outcome, opts.json),
        Err(why) => {
            eprintln!("leleka: {why}");
            1
        }
    }
}

fn restart_request(args: &ReconfigureArgs) -> crate::reconfigure::Request {
    crate::reconfigure::Request {
        id: crate::reconfigure::new_request_id(),
        gpu_budget_gib: args.gpu_budget_gib,
        preset: args.preset,
        settings: args.settings.clone(),
        persist: args.persist,
    }
}

fn print_restart_outcome(outcome: &crate::reconfigure::Outcome, json: bool) -> i32 {
    let done = outcome.state == crate::reconfigure::State::Done;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(outcome).unwrap_or_default()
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
