//! Moved out of the parent module by STRA-338: fn parse, fn validate_name, fn install_options, fn ready_control_args, fn control_options, fn unit_directory.

#[allow(unused_imports)]
use super::*;

pub(super) fn parse(args: &[String]) -> Result<Options, String> {
    let mut values = std::collections::BTreeMap::new();
    let mut start = false;
    let mut enable = false;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if flag == "--start" && !start {
            start = true;
        } else if flag == "--enable" && !enable {
            enable = true;
        } else if matches!(
            flag.as_str(),
            "--config" | "--working-dir" | "--env-file" | "--unit"
        ) {
            let value = args.next().ok_or(USAGE)?;
            if values.insert(flag.as_str(), value).is_some() {
                return Err(USAGE.into());
            }
        } else {
            return Err(USAGE.into());
        }
    }
    let unit = values
        .get("--unit")
        .map(|s| s.as_str())
        .unwrap_or("strata-next.service");
    validate_name(unit)?;
    options_from(&values, unit, start, enable)
}

/// The install options from the parsed flag values: `--config` and `--working-dir` are required.
fn options_from(
    values: &std::collections::BTreeMap<&str, &String>,
    unit: &str,
    start: bool,
    enable: bool,
) -> Result<Options, String> {
    Ok(Options {
        config: PathBuf::from(values.get("--config").ok_or(USAGE)?),
        working_dir: PathBuf::from(values.get("--working-dir").ok_or(USAGE)?),
        env_file: values.get("--env-file").map(PathBuf::from),
        unit: unit.into(),
        start,
        enable,
    })
}

pub(super) fn validate_name(name: &str) -> Result<(), String> {
    let suffix = name
        .strip_prefix("strata-next")
        .and_then(|s| s.strip_suffix(".service"));
    if name.len() <= 120
        && suffix.is_some_and(|s| {
            s.is_empty()
                || (s.starts_with('-')
                    && s.len() > 1
                    && s[1..]
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'))
        })
    {
        Ok(())
    } else {
        Err("unit must be strata-next.service or strata-next-NAME.service (ASCII letters, digits, dash, underscore)".into())
    }
}

pub(super) fn install_options(args: &[String]) -> Result<(Options, Option<Vec<String>>), String> {
    let mut service = Vec::new();
    let mut readiness = Vec::new();
    let mut start_ready = false;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if flag == "--start-ready" {
            if start_ready {
                return Err(INSTALL_READY_USAGE.into());
            }
            start_ready = true;
        } else if matches!(
            flag.as_str(),
            "--ready-url" | "--ready-model" | "--ready-key-file" | "--ready-timeout-s"
        ) {
            readiness.push(flag.replacen("--ready-", "--", 1));
            readiness.push(args.next().ok_or(INSTALL_READY_USAGE)?.clone());
        } else {
            service.push(flag.clone());
            if matches!(
                flag.as_str(),
                "--config" | "--working-dir" | "--env-file" | "--unit"
            ) {
                service.push(args.next().ok_or(USAGE)?.clone());
            }
        }
    }
    let mut options = parse(&service)?;
    if start_ready {
        if options.start {
            return Err(INSTALL_READY_USAGE.into());
        }
        crate::wait_ready::validate(&readiness)?;
        options.start = true;
    } else if !readiness.is_empty() {
        return Err(INSTALL_READY_USAGE.into());
    }
    Ok((options, start_ready.then_some(readiness)))
}

pub(super) fn ready_control_args(options: &Options, readiness: &[String]) -> Vec<String> {
    let mut args = vec![
        "start-ready".into(),
        "--config".into(),
        options.config.to_string_lossy().into_owned(),
        "--working-dir".into(),
        options.working_dir.to_string_lossy().into_owned(),
        "--unit".into(),
        options.unit.clone(),
    ];
    if let Some(file) = &options.env_file {
        args.extend(["--env-file".into(), file.to_string_lossy().into_owned()]);
    }
    for [flag, value] in readiness.as_chunks::<2>().0 {
        args.extend([flag.replacen("--", "--ready-", 1), value.clone()]);
    }
    args
}

pub(super) fn control_options(
    args: &[String],
) -> Result<(&str, Options, Option<Vec<String>>), String> {
    let (action, args) = args.split_first().ok_or(CONTROL_USAGE)?;
    if !matches!(
        action.as_str(),
        "status"
            | "start"
            | "stop"
            | "restart"
            | "enable"
            | "disable"
            | "start-ready"
            | "restart-ready"
            | "drain-stop"
            | "resume"
    ) {
        return Err(CONTROL_USAGE.into());
    }
    let mut service_args = Vec::new();
    let mut readiness_args = Vec::new();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if matches!(
            flag.as_str(),
            "--ready-url" | "--ready-model" | "--ready-key-file" | "--ready-timeout-s"
        ) {
            readiness_args.push(flag.replacen("--ready-", "--", 1));
            readiness_args.push(args.next().ok_or(CONTROL_USAGE)?.clone());
        } else {
            service_args.push(flag.clone());
            if matches!(
                flag.as_str(),
                "--config" | "--working-dir" | "--env-file" | "--unit"
            ) {
                service_args.push(args.next().ok_or(CONTROL_USAGE)?.clone());
            }
        }
    }
    let ready = matches!(
        action.as_str(),
        "start-ready" | "restart-ready" | "drain-stop" | "resume"
    );
    if ready {
        crate::wait_ready::validate(&readiness_args)?;
    } else if !readiness_args.is_empty() {
        return Err(CONTROL_USAGE.into());
    }
    let options =
        parse(&service_args).map_err(|e| if e == USAGE { CONTROL_USAGE.into() } else { e })?;
    if options.start || options.enable {
        return Err(CONTROL_USAGE.into());
    }
    Ok((action, options, ready.then_some(readiness_args)))
}

#[cfg(unix)]
pub(super) fn unit_directory() -> Result<PathBuf, String> {
    let config = match std::env::var_os("XDG_CONFIG_HOME") {
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => PathBuf::from(std::env::var_os("HOME").ok_or("HOME is missing")?).join(".config"),
    };
    if !config.is_absolute() {
        return Err("user config directory must be absolute".into());
    }
    Ok(config.join("systemd/user"))
}
