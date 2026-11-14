//! Service operation commands: serve, provision, check-config, wait-ready, service-*, doctor, engine info, api-key,
//! the offline `tools` and the version/licence lines.

use std::{env, path::Path};

use leleka_control_plane::{BoxError, config::Config, doctor};

use super::args::{Outcome, flags};

const SERVICE_UNIT_USAGE: &str = concat!(
    "usage: leleka-api service-unit --config ABSOLUTE_FILE --working-dir ABSOLUTE_DIR ",
    "[--env-file ABSOLUTE_FILE]"
);

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let [command, rest @ ..] = args else {
        return crate::serve::serve(None).await.map(|()| true);
    };
    let command = command.as_str();
    if let Some(handled) = tools_commands(command, rest).await {
        return handled.map(|()| true);
    }
    if let Some(handled) = config_commands(command, rest).await {
        return handled.map(|()| true);
    }
    if let Some(handled) = serve_commands(command, rest).await {
        return handled.map(|()| true);
    }
    if let Some(handled) = service_commands(command, rest).await {
        return handled.map(|()| true);
    }
    match info_commands(command, rest).await {
        Some(handled) => handled.map(|()| true),
        None => Ok(false),
    }
}

async fn tools_commands(command: &str, rest: &[String]) -> Outcome {
    match (command, rest) {
        ("tools", [sub, tail @ ..]) if sub == "mtp-fetch" => Some(mtp_fetch(tail).await),
        ("tools", _) => Some(offline_tools(rest)),
        ("api-key", _) => Some(api_key(rest)),
        _ => None,
    }
}

async fn mtp_fetch(args: &[String]) -> Result<(), BoxError> {
    let code = leleka_control_plane::mtp_fetch::cli(args).await?;
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

fn offline_tools(args: &[String]) -> Result<(), BoxError> {
    print!("{}", leleka_offline_tools::cli::run(args)?);
    Ok(())
}

fn api_key(args: &[String]) -> Result<(), BoxError> {
    println!("{}", leleka_control_plane::key_init::run(args)?);
    Ok(())
}

async fn config_commands(command: &str, rest: &[String]) -> Outcome {
    match (command, rest) {
        ("provision", [flag, path, defer])
            if flags(&[(flag, "--config"), (defer, "--defer-memory-check")]) =>
        {
            Some(provision_deferred(path).await)
        }
        ("provision", [flag, path]) if flags(&[(flag, "--config")]) => Some(provision(path).await),
        ("check-config", []) => Some(check_config(None)),
        ("check-config", [flag, config]) if flags(&[(flag, "--config")]) => {
            Some(check_config(Some(Path::new(config))))
        }
        _ => None,
    }
}

async fn provision_deferred(path: &str) -> Result<(), BoxError> {
    let mut config = Config::load_with_path(Some(Path::new(path)))?;
    config.prepare_for_switch().await?;
    println!(
        "{}",
        serde_json::json!({
            "assets_verified": config.assets.len(),
            "native_model_prepared": config.native_model.is_some(),
            "mtp_pack_structurally_validated": config.mtp_pack.is_some(),
            "worker_started": false,
            "memory_admission": "deferred_until_serve",
        })
    );
    Ok(())
}

async fn provision(path: &str) -> Result<(), BoxError> {
    let mut config = Config::load_with_path(Some(Path::new(path)))?;
    config.provision().await?;
    println!(
        "{}",
        serde_json::json!({
            "assets_verified": config.assets.len(),
            "native_model_prepared": config.native_model.is_some(),
            "mtp_pack_structurally_validated": config.mtp_pack.is_some(),
            "worker_started": false,
        })
    );
    Ok(())
}

fn check_config(config: Option<&Path>) -> Result<(), BoxError> {
    println!("{}", leleka_control_plane::preflight::check(config)?);
    Ok(())
}

async fn serve_commands(command: &str, rest: &[String]) -> Outcome {
    match (command, rest) {
        ("serve", []) => Some(crate::serve::serve(None).await),
        ("serve", [flag, config]) if flags(&[(flag, "--config")]) => {
            Some(crate::serve::serve(Some(Path::new(config))).await)
        }
        ("wait-ready", _) => Some(wait_ready(rest).await),
        _ => None,
    }
}

async fn wait_ready(args: &[String]) -> Result<(), BoxError> {
    println!("{}", leleka_control_plane::wait_ready::run(args).await?);
    Ok(())
}

async fn service_commands(command: &str, rest: &[String]) -> Outcome {
    match command {
        "service-switch" => Some(service_switch(rest).await),
        "service-control" => Some(service_control(rest).await),
        "service-install" => Some(service_install(rest).await),
        "service-unit" => Some(service_unit(rest)),
        _ => None,
    }
}

async fn service_switch(args: &[String]) -> Result<(), BoxError> {
    println!("{}", leleka_control_plane::service_switch::run(args).await?);
    Ok(())
}

async fn service_control(args: &[String]) -> Result<(), BoxError> {
    println!("{}", leleka_control_plane::service_install::control(args).await?);
    Ok(())
}

async fn service_install(args: &[String]) -> Result<(), BoxError> {
    println!("{}", leleka_control_plane::service_install::run(args).await?);
    Ok(())
}

/// The `--config`, `--working-dir` and optional `--env-file` values of `service-unit`.
fn service_unit_arguments(rest: &[String]) -> Result<(&String, &String, Option<&Path>), BoxError> {
    match rest {
        [config_flag, config, work_flag, working_dir]
            if flags(&[(config_flag, "--config"), (work_flag, "--working-dir")]) =>
        {
            Ok((config, working_dir, None))
        }
        [
            config_flag,
            config,
            work_flag,
            working_dir,
            env_flag,
            env_file,
        ] if flags(&[
            (config_flag, "--config"),
            (work_flag, "--working-dir"),
            (env_flag, "--env-file"),
        ]) =>
        {
            Ok((config, working_dir, Some(Path::new(env_file))))
        }
        _ => Err(SERVICE_UNIT_USAGE.into()),
    }
}

fn service_unit(rest: &[String]) -> Result<(), BoxError> {
    let (config, working_dir, env_file) = service_unit_arguments(rest)?;
    print!(
        "{}",
        leleka_control_plane::service_unit::render(
            &env::current_exe()?,
            Path::new(config),
            Path::new(working_dir),
            env_file
        )?
    );
    Ok(())
}

async fn info_commands(command: &str, rest: &[String]) -> Outcome {
    match (command, rest) {
        ("engine-info", []) => Some(engine_info()),
        ("engine-help", []) => Some(leleka_control_plane::embedded_engine::help()),
        ("--engine-license", []) => Some(engine_license()),
        ("doctor", []) => Some(doctor::report().await),
        ("--version" | "-V", []) => Some(version()),
        ("--ggml-license", []) => Some(ggml_license()),
        _ => None,
    }
}

fn engine_info() -> Result<(), BoxError> {
    println!("{}", leleka_control_plane::embedded_engine::info());
    Ok(())
}

fn engine_license() -> Result<(), BoxError> {
    print!("{}", include_str!("../../../engine/strata/LICENSE"));
    Ok(())
}

fn version() -> Result<(), BoxError> {
    println!("leleka-api {}", env!("CARGO_PKG_VERSION"));
    Ok(())
}

fn ggml_license() -> Result<(), BoxError> {
    println!("ggml IQ3_S grid table — MIT License\n");
    print!("{}", include_str!("../../third_party/ggml/LICENSE"));
    Ok(())
}
