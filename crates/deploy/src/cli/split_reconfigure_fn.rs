//! Moved out of the parent module by STRA-338: fn split_reconfigure, fn split_flags, fn logs_command, fn report_command, fn tests_options, fn reconfigure_command.

#[allow(unused_imports)]
use super::*;

/// The settings flags of a `reconfigure` command line: returns the other arguments (they locate the service) and the JSON
/// document the engine validates. Numbers stay numbers; the two cache members stay text.
pub fn split_reconfigure(args: &[String]) -> Result<(Vec<String>, ReconfigureArgs), String> {
    let mut rest: Vec<String> = Vec::new();
    let mut document = serde_json::Map::new();
    let mut extra = ReconfigureArgs::default();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_owned())),
            _ => (arg.as_str(), None),
        };
        if name == "--persist" {
            if inline.is_some() {
                return Err("--persist takes no value".into());
            }
            extra.persist = true;
            index += 1;
            continue;
        }
        if name == "--gpu-budget-gib" || name == "--preset" {
            let value = match inline {
                Some(value) => value,
                None => {
                    index += 1;
                    args.get(index)
                        .ok_or_else(|| format!("{name} needs a value"))?
                        .clone()
                }
            };
            if name == "--preset" {
                if extra
                    .preset
                    .replace(crate::resources::Preset::parse(&value)?)
                    .is_some()
                {
                    return Err(format!("{name} given twice"));
                }
            } else {
                let gib: u64 = value
                    .parse()
                    .map_err(|_| format!("{name} needs a whole number of GiB"))?;
                if !(1..=1024).contains(&gib) {
                    return Err(format!("{name} must be 1..1024"));
                }
                if extra.gpu_budget_gib.replace(gib).is_some() {
                    return Err(format!("{name} given twice"));
                }
            }
            index += 1;
            continue;
        }
        if let Some((_, member)) = RECONFIGURE_FLAGS.iter().find(|(flag, _)| *flag == name) {
            let value = match inline {
                Some(value) => value,
                None => {
                    index += 1;
                    args.get(index)
                        .ok_or_else(|| format!("{name} needs a value"))?
                        .clone()
                }
            };
            let json = match *member {
                "prefix_cache_mib" | "prefix_cache_tail" => serde_json::Value::String(value),
                "spec_min_p" => serde_json::Value::from(
                    value
                        .parse::<f64>()
                        .map_err(|_| format!("{name} needs a number"))?,
                ),
                _ => serde_json::Value::from(
                    value
                        .parse::<i64>()
                        .map_err(|_| format!("{name} needs a whole number"))?,
                ),
            };
            if document.insert((*member).to_owned(), json).is_some() {
                return Err(format!("{name} given twice"));
            }
        } else {
            rest.push(arg.clone());
        }
        index += 1;
    }
    if document.is_empty() && !extra.needs_restart() {
        return Err("leleka reconfigure needs at least one setting; see `leleka --help`".into());
    }
    extra.settings = document;
    Ok((rest, extra))
}

/// Take the flags of `table` out of `args`; the other arguments (they locate the service) are returned for `up_options`.
pub(super) fn split_flags(
    args: &[String],
    table: &[(&str, bool)],
) -> Result<(Vec<String>, Flags), String> {
    let mut rest = Vec::new();
    let mut flags = Flags::new();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_owned())),
            _ => (arg.as_str(), None),
        };
        match table.iter().find(|(flag, _)| *flag == name) {
            Some((_, true)) => {
                let value = match inline {
                    Some(value) => value,
                    None => {
                        index += 1;
                        args.get(index)
                            .ok_or_else(|| format!("{name} needs a value"))?
                            .clone()
                    }
                };
                if flags.insert(name.to_owned(), Some(value)).is_some() {
                    return Err(format!("{name} given twice"));
                }
            }
            Some((_, false)) => {
                if inline.is_some() {
                    return Err(format!("{name} takes no value"));
                }
                flags.insert(name.to_owned(), None);
            }
            None => rest.push(arg.clone()),
        }
        index += 1;
    }
    Ok((rest, flags))
}

pub(super) fn logs_command(args: &[String], env: &Environment) -> Result<Command, String> {
    let (rest, flags) = split_flags(
        args,
        &[
            ("--tail", true),
            ("--since", true),
            ("--level", true),
            ("--component", true),
            ("--source", true),
            ("--request", true),
            ("--follow", false),
            ("-f", false),
        ],
    )?;
    let logs = crate::logview::LogsArgs {
        tail: flags
            .get("--tail")
            .map(|_| number(&flags, "--tail", 50usize))
            .transpose()?,
        since: text(&flags, "--since").map(str::to_owned),
        level: text(&flags, "--level").map(str::to_owned),
        component: text(&flags, "--component").map(str::to_owned),
        source: text(&flags, "--source").map(str::to_owned),
        request: text(&flags, "--request").map(str::to_owned),
        follow: flags.contains_key("--follow") || flags.contains_key("-f"),
    };
    if logs.tail == Some(0) {
        return Err("--tail must be at least 1".into());
    }
    if logs.follow && logs.request.is_some() {
        return Err("--follow and --request do not combine".into());
    }
    Ok(Command::Logs(up_options(&rest, env)?, logs))
}

pub(super) fn report_command(args: &[String], env: &Environment) -> Result<Command, String> {
    let (rest, flags) = split_flags(args, &[("--out", true), ("--last", true), ("--yes", false)])?;
    let last = ranged(&flags, "--last", 0usize..=500)?.unwrap_or(50);
    let report = crate::logview::ReportArgs {
        out: text(&flags, "--out").map(str::to_owned),
        last,
        yes: flags.contains_key("--yes"),
    };
    Ok(Command::Report(up_options(&rest, env)?, report))
}

/// Options for tests of other modules: the three directories given, everything else at its default.
#[cfg(test)]
pub(crate) fn tests_options(dirs: Dirs) -> UpOptions {
    let args: Vec<String> = [
        "--prefix",
        &dirs.prefix.display().to_string(),
        "--state-dir",
        &dirs.state.display().to_string(),
        "--assets",
        &dirs.assets.display().to_string(),
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    let var = |_: &str| None;
    up_options(
        &args,
        &Environment {
            root: false,
            home: Some(dirs.state.clone()),
            var: &var,
        },
    )
    .expect("test options")
}

/// `leleka reconfigure`: pull the settings flags out, let `up_options` read the rest (where the service lives).
pub(super) fn reconfigure_command(args: &[String], env: &Environment) -> Result<Command, String> {
    let (rest, extra) = split_reconfigure(args)?;
    let options = up_options(&rest, env)?;
    Ok(Command::Reconfigure(options, extra))
}
