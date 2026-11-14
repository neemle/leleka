//! The `service-control` command (status, start, stop, drain, resume, enable and disable of an installed unit, with its
//! readiness check) and the `service-install` run that writes the unit and asks the manager to act on it.

use super::{Options, Path, PathBuf, control_options, install_options, ready_control_args};
#[cfg(unix)]
use super::{unit_directory, unix};
#[cfg(unix)]
use crate::wait_ready::Waiter;
#[cfg(unix)]
use serde_json::{Value, json};
#[cfg(unix)]
use std::time::Duration;

pub async fn control(args: &[String]) -> Result<serde_json::Value, String> {
    let (action, options, readiness_args) = control_options(args)?;
    if !cfg!(target_os = "linux") {
        return Err("service-control requires Linux with a running systemd user manager".into());
    }
    let waiter = readiness_args
        .as_ref()
        .map(|args| crate::wait_ready::Waiter::new(args))
        .transpose()?;
    #[cfg(unix)]
    {
        controlled(action, &options, waiter).await
    }
    #[cfg(not(unix))]
    Err("service-control requires Linux".into())
}

/// An installed unit that matches the rendered one, under control of one `service-control` action.
#[cfg(unix)]
struct Managed<'a> {
    action: &'a str,
    options: &'a Options,
    path: PathBuf,
    content: String,
}

#[cfg(unix)]
async fn controlled(
    action: &str,
    options: &Options,
    waiter: Option<Waiter>,
) -> Result<Value, String> {
    let unit = Managed::open(action, options).await?;
    if matches!(action, "enable" | "disable") {
        unix::check_activation_link(&unit.path)?;
    }
    if matches!(action, "drain-stop" | "resume") {
        return unit.drain_or_resume(waiter).await;
    }
    unit.request_action().await?;
    let manager = unix::status(&options.unit).await.map_err(|e| {
        format!("{e}; {action} outcome needs reconciliation; no action was replayed")
    })?;
    let mut result = json!({"unit":options.unit,"action":action,"manager":manager,
        "action_requested":action != "status", "model_readiness":"not_checked"});
    if let Some(waiter) = waiter {
        unit.await_ready(waiter, &manager, &mut result).await?;
    }
    Ok(result)
}

#[cfg(unix)]
impl<'a> Managed<'a> {
    /// Render the unit, and require the installed file to be the same and loaded by the manager.
    async fn open(action: &'a str, options: &'a Options) -> Result<Managed<'a>, String> {
        let content = crate::service_unit::render(
            &std::env::current_exe().map_err(|e| e.to_string())?,
            &options.config,
            &options.working_dir,
            options.env_file.as_deref(),
        )?;
        let directory = unit_directory()?;
        unix::check_directory(&directory)?;
        let path = directory.join(&options.unit);
        unix::same_file(&path, content.as_bytes()).map_err(|e| {
            format!(
                "refusing service control: {e}; use the installed executable and exact unit configuration"
            )
        })?;
        unix::verify_loaded_unit(&options.unit, &path).await?;
        Ok(Managed {
            action,
            options,
            path,
            content,
        })
    }

    /// The unit file, its loaded identity and the managed PID are still what they were.
    async fn recheck(
        &self,
        pid: u32,
        unit_message: &str,
        pid_message: &str,
    ) -> Result<Value, String> {
        unix::same_file(&self.path, self.content.as_bytes())
            .map_err(|_| unit_message.to_owned())?;
        unix::verify_loaded_unit(&self.options.unit, &self.path).await?;
        let current = unix::status(&self.options.unit).await?;
        if active_pid(&current)? != pid {
            return Err(pid_message.into());
        }
        Ok(current)
    }

    async fn drain_or_resume(&self, waiter: Option<Waiter>) -> Result<Value, String> {
        let drain = self.action == "drain-stop";
        let manager = unix::status(&self.options.unit).await?;
        let pid = active_pid(&manager)?;
        let admission = admit(waiter, pid, drain).await?;
        let pid_message =
            "managed process changed; no stop requested, reconcile admission explicitly";
        let current = self
            .recheck(
                pid,
                "unit changed during drain; no stop requested",
                pid_message,
            )
            .await?;
        let manager = if drain {
            self.stop_unit().await?
        } else {
            current
        };
        if drain && (manager["main_pid"] != 0 || manager["active_state"] != "inactive") {
            return Err(
                "stop was requested but service is not inactive; reconcile explicitly".into(),
            );
        }
        Ok(
            json!({"unit":self.options.unit,"action":self.action,"manager":manager,
            "action_requested":true,"model_readiness":"not_checked", "admission":admission}),
        )
    }

    async fn stop_unit(&self) -> Result<Value, String> {
        unix::systemctl("stop", &self.options.unit, Duration::from_secs(60))
            .await
            .map_err(|e| format!("{e}; stop may be pending; inspect status before retrying"))?;
        unix::status(&self.options.unit).await
    }

    /// Ask the manager for the action (status asks for nothing); enable and disable are verified afterwards.
    async fn request_action(&self) -> Result<(), String> {
        let (action, unit) = (self.action, &self.options.unit);
        if action != "status" {
            let manager_action = match action {
                "start-ready" => "start",
                "restart-ready" => "restart",
                other => other,
            };
            unix::systemctl(manager_action, unit, Duration::from_secs(60))
                .await
                .map_err(|e| {
                    format!(
                        "{e}; manager action may be pending; inspect service-control status before retrying"
                    )
                })?;
        }
        if matches!(action, "enable" | "disable") {
            unix::verify_loaded_unit(unit, &self.path)
                .await
                .map_err(|e| {
                    format!(
                        "{e}; {action} was requested; reconcile identity before further control"
                    )
                })?;
        }
        Ok(())
    }

    /// Wait for the model readiness of the managed process and record it in `result`.
    async fn await_ready(
        &self,
        waiter: Waiter,
        manager: &Value,
        result: &mut Value,
    ) -> Result<(), String> {
        let pid = active_pid(manager)?;
        let readiness = waiter.wait(Some(pid)).await.map_err(|error| {
            format!(
                "{error}; {} was requested; service left for explicit reconciliation, no lifecycle action was replayed",
                self.action
            )
        })?;
        let current = self
            .recheck(
                pid,
                "unit changed during readiness wait; reconcile explicitly",
                "managed process changed during readiness wait; reconcile explicitly",
            )
            .await?;
        result["manager"] = current;
        result["model_readiness"] = json!("ready");
        result["readiness"] = readiness;
        Ok(())
    }
}

/// Ask the running process to stop (or resume) admitting requests.
#[cfg(unix)]
async fn admit(waiter: Option<Waiter>, pid: u32, drain: bool) -> Result<Value, String> {
    waiter
        .ok_or("missing lifecycle client")?
        .admission(pid, drain)
        .await
        .map_err(|e| {
            format!(
                "{e}; no manager stop requested; admission may have changed, reconcile explicitly"
            )
        })
}

pub(super) fn active_pid(manager: &serde_json::Value) -> Result<u32, String> {
    if manager["active_state"] != "active" || manager["sub_state"] != "running" {
        return Err("managed service is not running; readiness cannot be confirmed".into());
    }
    manager["main_pid"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| "managed service has no valid active PID".into())
}

pub async fn run(args: &[String]) -> Result<serde_json::Value, String> {
    let (options, readiness) = install_options(args)?;
    // Validate private credentials and client policy before publishing anything.
    if let Some(args) = &readiness {
        let _ = crate::wait_ready::Waiter::new(args)?;
    }
    let content = crate::service_unit::render(
        &std::env::current_exe().map_err(|e| e.to_string())?,
        &options.config,
        &options.working_dir,
        options.env_file.as_deref(),
    )?;
    if !cfg!(target_os = "linux") {
        return Err("service-install requires Linux with a running systemd user manager".into());
    }
    #[cfg(unix)]
    {
        install(&options, readiness, content).await
    }
    #[cfg(not(unix))]
    Err("service-install requires Linux".into())
}

#[cfg(unix)]
async fn install(
    options: &Options,
    readiness: Option<Vec<String>>,
    content: String,
) -> Result<Value, String> {
    let directory = unit_directory()?;
    let path = directory.join(&options.unit);
    let created = unix::publish(&directory, &options.unit, content.as_bytes())?;
    for action in install_actions(options, readiness.is_none()) {
        install_action(options, &path, action).await?;
    }
    let mut result = json!({"unit":options.unit,"path":path,"created":created,"reused":!created,
        "daemon_reloaded":true,"start_requested":options.start,"model_readiness":"not_checked",
        "enable_requested":options.enable});
    if let Some(readiness) = readiness {
        let started = control(&ready_control_args(options, &readiness))
            .await
            .map_err(|error| {
                format!(
                    "{error}; installed unit retained at {}; inspect status before another lifecycle action",
                    path.display()
                )
            })?;
        result["model_readiness"] = started["model_readiness"].clone();
        result["manager"] = started["manager"].clone();
        result["readiness"] = started["readiness"].clone();
    }
    Ok(result)
}

/// The manager actions of an install, in order; `start` is left to the readiness-checked start when one follows.
#[cfg(unix)]
fn install_actions(options: &Options, plain: bool) -> Vec<&'static str> {
    let mut actions = vec!["daemon-reload"];
    if options.enable {
        actions.push("enable");
    }
    if options.start && plain {
        actions.push("start");
    }
    actions
}

#[cfg(unix)]
async fn install_action(options: &Options, path: &Path, action: &str) -> Result<(), String> {
    if matches!(action, "start" | "enable") {
        unix::verify_loaded_unit(&options.unit, path)
            .await
            .map_err(|e| {
                format!(
                    "{e}; unit retained at {}; {action} was not requested",
                    path.display()
                )
            })?;
    }
    if action == "enable" {
        unix::check_activation_link(path)?;
    }
    request_install_action(options, path, action).await?;
    if action == "enable" {
        unix::verify_loaded_unit(&options.unit, path).await?;
    }
    Ok(())
}

#[cfg(unix)]
async fn request_install_action(
    options: &Options,
    path: &Path,
    action: &str,
) -> Result<(), String> {
    unix::systemctl(action, &options.unit, Duration::from_secs(30))
        .await
        .map_err(|e| {
            format!(
                concat!(
                    "{}; unit retained at {} for explicit retry. Activation may be pending; ",
                    "inspect systemctl --user status {}. Model readiness has not been checked"
                ),
                e,
                path.display(),
                options.unit
            )
        })
}
