//! Service operation commands: serve, provision, check-config, wait-ready, service-*, doctor, engine info, api-key,
//! the offline `tools` and the version/licence lines.

use std::{env, path::Path};

use strata_control::{BoxError, config::Config, doctor};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let handled: Result<(), BoxError> = match args {
        [command, sub, rest @ ..] if command == "tools" && sub == "mtp-fetch" => {
            let code = strata_control::mtp_fetch::cli(rest).await?;
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        [command, rest @ ..] if command == "tools" => {
            print!("{}", leleka_offline_tools::cli::run(rest)?);
            Ok(())
        }
        [command, rest @ ..] if command == "api-key" => {
            println!("{}", strata_control::key_init::run(rest)?);
            Ok(())
        }
        [command, flag, path, defer]
            if command == "provision" && flag == "--config" && defer == "--defer-memory-check" =>
        {
            let mut config = Config::load_with_path(Some(Path::new(path)))?;
            config.prepare_for_switch().await?;
            println!(
                "{}",
                serde_json::json!({"assets_verified": config.assets.len(), "native_model_prepared":config.native_model.is_some(), "mtp_pack_structurally_validated":config.mtp_pack.is_some(), "worker_started": false, "memory_admission": "deferred_until_serve"})
            );
            Ok(())
        }
        [command, flag, path] if command == "provision" && flag == "--config" => {
            let mut config = Config::load_with_path(Some(Path::new(path)))?;
            config.provision().await?;
            println!(
                "{}",
                serde_json::json!({"assets_verified": config.assets.len(), "native_model_prepared":config.native_model.is_some(), "mtp_pack_structurally_validated":config.mtp_pack.is_some(), "worker_started": false})
            );
            Ok(())
        }
        [command] if command == "check-config" => {
            println!("{}", strata_control::preflight::check(None)?);
            Ok(())
        }
        [command, flag, config] if command == "check-config" && flag == "--config" => {
            println!(
                "{}",
                strata_control::preflight::check(Some(Path::new(config)))?
            );
            Ok(())
        }
        [command] if command == "engine-info" => {
            println!("{}", strata_control::embedded_engine::info());
            Ok(())
        }
        [command] if command == "engine-help" => strata_control::embedded_engine::help(),
        [command] if command == "--engine-license" => {
            print!("{}", include_str!("../../../engine/strata/LICENSE"));
            Ok(())
        }
        [] => crate::serve::serve(None).await,
        [command] if command == "serve" => crate::serve::serve(None).await,
        [command, flag, config] if command == "serve" && flag == "--config" => {
            crate::serve::serve(Some(Path::new(config))).await
        }
        [command, rest @ ..] if command == "wait-ready" => {
            println!("{}", strata_control::wait_ready::run(rest).await?);
            Ok(())
        }
        [command, rest @ ..] if command == "service-switch" => {
            println!("{}", strata_control::service_switch::run(rest).await?);
            Ok(())
        }
        [command, rest @ ..] if command == "service-control" => {
            println!("{}", strata_control::service_install::control(rest).await?);
            Ok(())
        }
        [command, rest @ ..] if command == "service-install" => {
            println!("{}", strata_control::service_install::run(rest).await?);
            Ok(())
        }
        [command, rest @ ..] if command == "service-unit" => {
            let (config, working_dir, env_file) = match rest {
                [config_flag, config, work_flag, working_dir]
                    if config_flag == "--config" && work_flag == "--working-dir" =>
                    (config, working_dir, None),
                [config_flag, config, work_flag, working_dir, env_flag, env_file]
                    if config_flag == "--config" && work_flag == "--working-dir" && env_flag == "--env-file" =>
                    (config, working_dir, Some(Path::new(env_file))),
                _ => return Err("usage: strata-next service-unit --config ABSOLUTE_FILE --working-dir ABSOLUTE_DIR [--env-file ABSOLUTE_FILE]".into()),
            };
            print!(
                "{}",
                strata_control::service_unit::render(
                    &env::current_exe()?,
                    Path::new(config),
                    Path::new(working_dir),
                    env_file,
                )?
            );
            Ok(())
        }
        [doctor] if doctor == "doctor" => {
            doctor::report().await?;
            Ok(())
        }
        [version] if version == "--version" || version == "-V" => {
            println!("strata-next {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        [license] if license == "--ggml-license" => {
            println!("ggml IQ3_S grid table — MIT License\n");
            print!("{}", include_str!("../../third_party/ggml/LICENSE"));
            Ok(())
        }
        _ => return Ok(false),
    };
    handled.map(|()| true)
}
