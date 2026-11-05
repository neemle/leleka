//! Moved out of the parent module by STRA-338: fn control, fn active_pid, fn run.

#[allow(unused_imports)]
use super::*;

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
        let content = crate::service_unit::render(
            &std::env::current_exe().map_err(|e| e.to_string())?,
            &options.config,
            &options.working_dir,
            options.env_file.as_deref(),
        )?;
        let directory = unit_directory()?;
        unix::check_directory(&directory)?;
        let path = directory.join(&options.unit);
        unix::same_file(&path, content.as_bytes())
            .map_err(|e| format!("refusing service control: {e}; use the installed executable and exact unit configuration"))?;
        unix::verify_loaded_unit(&options.unit, &path).await?;
        if matches!(action, "enable" | "disable") {
            unix::check_activation_link(&path)?;
        }
        if matches!(action, "drain-stop" | "resume") {
            let manager = unix::status(&options.unit).await?;
            let pid = active_pid(&manager)?;
            let admission = waiter.ok_or("missing lifecycle client")?.admission(pid, action == "drain-stop").await
                .map_err(|e| format!("{e}; no manager stop requested; admission may have changed, reconcile explicitly"))?;
            unix::same_file(&path, content.as_bytes())
                .map_err(|_| "unit changed during drain; no stop requested")?;
            unix::verify_loaded_unit(&options.unit, &path).await?;
            let current = unix::status(&options.unit).await?;
            if active_pid(&current)? != pid {
                return Err(
                    "managed process changed; no stop requested, reconcile admission explicitly"
                        .into(),
                );
            }
            let manager = if action == "drain-stop" {
                unix::systemctl("stop", &options.unit, std::time::Duration::from_secs(60))
                    .await
                    .map_err(|e| {
                        format!("{e}; stop may be pending; inspect status before retrying")
                    })?;
                unix::status(&options.unit).await?
            } else {
                current
            };
            if action == "drain-stop"
                && (manager["main_pid"] != 0 || manager["active_state"] != "inactive")
            {
                return Err(
                    "stop was requested but service is not inactive; reconcile explicitly".into(),
                );
            }
            return Ok(
                serde_json::json!({"unit":options.unit,"action":action,"manager":manager,
                "action_requested":true,"model_readiness":"not_checked", "admission":admission}),
            );
        }
        if action != "status" {
            let manager_action = match action {
                "start-ready" => "start",
                "restart-ready" => "restart",
                other => other,
            };
            unix::systemctl(manager_action, &options.unit, std::time::Duration::from_secs(60)).await
                .map_err(|e| format!("{e}; manager action may be pending; inspect service-control status before retrying"))?;
        }
        if matches!(action, "enable" | "disable") {
            unix::verify_loaded_unit(&options.unit, &path)
                .await
                .map_err(|e| {
                    format!(
                        "{e}; {action} was requested; reconcile identity before further control"
                    )
                })?;
        }
        let manager = unix::status(&options.unit).await.map_err(|e| {
            format!("{e}; {action} outcome needs reconciliation; no action was replayed")
        })?;
        let mut result = serde_json::json!({"unit":options.unit,"action":action,"manager":manager,
            "action_requested":action != "status", "model_readiness":"not_checked"});
        if let Some(waiter) = waiter {
            let pid = active_pid(&manager)?;
            let readiness = waiter.wait(Some(pid)).await.map_err(|error| format!(
                "{error}; {action} was requested; service left for explicit reconciliation, no lifecycle action was replayed"
            ))?;
            unix::same_file(&path, content.as_bytes())
                .map_err(|_| "unit changed during readiness wait; reconcile explicitly")?;
            unix::verify_loaded_unit(&options.unit, &path).await?;
            let current = unix::status(&options.unit).await?;
            if active_pid(&current)? != pid {
                return Err(
                    "managed process changed during readiness wait; reconcile explicitly".into(),
                );
            }
            result["manager"] = current;
            result["model_readiness"] = serde_json::json!("ready");
            result["readiness"] = readiness;
        }
        Ok(result)
    }
    #[cfg(not(unix))]
    Err("service-control requires Linux".into())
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
        let directory = unit_directory()?;
        let path = directory.join(&options.unit);
        let created = unix::publish(&directory, &options.unit, content.as_bytes())?;
        let mut actions = vec!["daemon-reload"];
        if options.enable {
            actions.push("enable");
        }
        if options.start && readiness.is_none() {
            actions.push("start");
        }
        for action in actions {
            if matches!(action, "start" | "enable") {
                unix::verify_loaded_unit(&options.unit, &path)
                    .await
                    .map_err(|e| {
                        format!(
                            "{e}; unit retained at {}; {action} was not requested",
                            path.display()
                        )
                    })?;
            }
            if action == "enable" {
                unix::check_activation_link(&path)?;
            }
            unix::systemctl(action, &options.unit, std::time::Duration::from_secs(30)).await
                .map_err(|e| format!("{e}; unit retained at {} for explicit retry. Activation may be pending; inspect systemctl --user status {}. Model readiness has not been checked", path.display(), options.unit))?;
            if action == "enable" {
                unix::verify_loaded_unit(&options.unit, &path).await?;
            }
        }
        let mut result = serde_json::json!({"unit":options.unit,"path":path,"created":created,"reused":!created,"daemon_reloaded":true,"start_requested":options.start,"model_readiness":"not_checked","enable_requested":options.enable});
        if let Some(readiness) = readiness {
            let started = control(&ready_control_args(&options, &readiness)).await
                .map_err(|error| format!("{error}; installed unit retained at {}; inspect status before another lifecycle action",path.display()))?;
            result["model_readiness"] = started["model_readiness"].clone();
            result["manager"] = started["manager"].clone();
            result["readiness"] = started["readiness"].clone();
        }
        Ok(result)
    }
    #[cfg(not(unix))]
    Err("service-install requires Linux".into())
}
