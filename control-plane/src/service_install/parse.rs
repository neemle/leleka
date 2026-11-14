//! Methods of `SplitFlags`: `take`. Functions: `parse`, `options_from`, `validate_name`, `install_options` and 5 more.
//! Defines `SplitFlags`.

use super::{CONTROL_USAGE, INSTALL_READY_USAGE, Options, PathBuf, USAGE};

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
        Err(concat!(
            "unit must be strata-next.service or strata-next-NAME.service ",
            "(ASCII letters, digits, dash, underscore)"
        )
        .into())
    }
}

/// The flags of a command line, split into the service flags (with their values) and the `--ready-*` flags
/// renamed to `--*`.
#[derive(Default)]
struct SplitFlags {
    service: Vec<String>,
    readiness: Vec<String>,
}

impl SplitFlags {
    /// Take `flag` and, when it has one, its value from `args`; `ready_usage` and `service_usage` are the errors
    /// for a missing readiness or service value.
    fn take<'a>(
        &mut self,
        flag: &str,
        args: &mut impl Iterator<Item = &'a String>,
        ready_usage: &'static str,
        service_usage: &'static str,
    ) -> Result<(), String> {
        if matches!(
            flag,
            "--ready-url" | "--ready-model" | "--ready-key-file" | "--ready-timeout-s"
        ) {
            self.readiness.push(flag.replacen("--ready-", "--", 1));
            self.readiness.push(args.next().ok_or(ready_usage)?.clone());
        } else {
            self.service.push(flag.to_owned());
            if matches!(flag, "--config" | "--working-dir" | "--env-file" | "--unit") {
                self.service.push(args.next().ok_or(service_usage)?.clone());
            }
        }
        Ok(())
    }
}

pub(super) fn install_options(args: &[String]) -> Result<(Options, Option<Vec<String>>), String> {
    let mut split = SplitFlags::default();
    let mut start_ready = false;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if flag == "--start-ready" {
            if start_ready {
                return Err(INSTALL_READY_USAGE.into());
            }
            start_ready = true;
        } else {
            split.take(flag, &mut args, INSTALL_READY_USAGE, USAGE)?;
        }
    }
    let mut options = parse(&split.service)?;
    if start_ready {
        if options.start {
            return Err(INSTALL_READY_USAGE.into());
        }
        crate::wait_ready::validate(&split.readiness)?;
        options.start = true;
    } else if !split.readiness.is_empty() {
        return Err(INSTALL_READY_USAGE.into());
    }
    Ok((options, start_ready.then_some(split.readiness)))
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

/// The actions `service-control` accepts.
fn is_control_action(action: &str) -> bool {
    matches!(
        action,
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
    )
}

/// Readiness flags are required to be valid for the actions that check readiness and refused for the others.
fn check_control_readiness(ready: bool, readiness: &[String]) -> Result<(), String> {
    if ready {
        crate::wait_ready::validate(readiness)?;
    } else if !readiness.is_empty() {
        return Err(CONTROL_USAGE.into());
    }
    Ok(())
}

pub(super) fn control_options(
    args: &[String],
) -> Result<(&str, Options, Option<Vec<String>>), String> {
    let (action, args) = args.split_first().ok_or(CONTROL_USAGE)?;
    if !is_control_action(action) {
        return Err(CONTROL_USAGE.into());
    }
    let mut split = SplitFlags::default();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        split.take(flag, &mut args, CONTROL_USAGE, CONTROL_USAGE)?;
    }
    let ready = matches!(
        action.as_str(),
        "start-ready" | "restart-ready" | "drain-stop" | "resume"
    );
    check_control_readiness(ready, &split.readiness)?;
    let options =
        parse(&split.service).map_err(|e| if e == USAGE { CONTROL_USAGE.into() } else { e })?;
    if options.start || options.enable {
        return Err(CONTROL_USAGE.into());
    }
    Ok((action, options, ready.then_some(split.readiness)))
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
