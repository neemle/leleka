//! The `logs`, `report` and `reconfigure` commands and the splitting of their flags.

use super::flag_parsing::{next_value, split_inline};
use super::{Command, Environment, Flags, RECONFIGURE_FLAGS, ReconfigureArgs, number, ranged, text, up_options};
#[cfg(test)]
use super::{Dirs, UpOptions};

/// The settings flags of a `reconfigure` command line: returns the other arguments (they locate the service) and the
/// JSON document the engine validates. Numbers stay numbers; the two cache members stay text.
pub fn split_reconfigure(args: &[String]) -> Result<(Vec<String>, ReconfigureArgs), String> {
    let mut parse = ReconfigureParse {
        rest: Vec::new(),
        document: serde_json::Map::new(),
        extra: ReconfigureArgs::default(),
    };
    let mut index = 0;
    while index < args.len() {
        parse.take(args, &mut index)?;
        index += 1;
    }
    if parse.document.is_empty() && !parse.extra.needs_restart() {
        return Err("leleka reconfigure needs at least one setting; see `leleka --help`".into());
    }
    parse.extra.settings = parse.document;
    Ok((parse.rest, parse.extra))
}

/// What `split_reconfigure` has collected so far.
struct ReconfigureParse {
    rest: Vec<String>,
    document: serde_json::Map<String, serde_json::Value>,
    extra: ReconfigureArgs,
}

impl ReconfigureParse {
    /// The argument at `index` (and its value, which moves `index` on): a settings flag is kept, anything else is
    /// passed on.
    fn take(&mut self, args: &[String], index: &mut usize) -> Result<(), String> {
        let arg = &args[*index];
        let (name, inline) = split_inline(arg);
        if name == "--persist" {
            if inline.is_some() {
                return Err("--persist takes no value".into());
            }
            self.extra.persist = true;
        } else if name == "--gpu-budget-gib" || name == "--preset" {
            let value = next_value(args, index, name, inline)?;
            self.budget_or_preset(name, value)?;
        } else if let Some((_, member)) = RECONFIGURE_FLAGS.iter().find(|(flag, _)| *flag == name) {
            let value = next_value(args, index, name, inline)?;
            self.setting(name, member, value)?;
        } else {
            self.rest.push(arg.clone());
        }
        Ok(())
    }

    fn budget_or_preset(&mut self, name: &str, value: String) -> Result<(), String> {
        if name == "--preset" {
            let preset = crate::resources::Preset::parse(&value)?;
            if self.extra.preset.replace(preset).is_some() {
                return Err(format!("{name} given twice"));
            }
            return Ok(());
        }
        let gib: u64 = value
            .parse()
            .map_err(|_| format!("{name} needs a whole number of GiB"))?;
        if !(1..=1024).contains(&gib) {
            return Err(format!("{name} must be 1..1024"));
        }
        if self.extra.gpu_budget_gib.replace(gib).is_some() {
            return Err(format!("{name} given twice"));
        }
        Ok(())
    }

    fn setting(&mut self, name: &str, member: &str, value: String) -> Result<(), String> {
        let json = match member {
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
        if self.document.insert(member.to_owned(), json).is_some() {
            return Err(format!("{name} given twice"));
        }
        Ok(())
    }
}

/// Take the flags of `table` out of `args`; the other arguments (they locate the service) are returned for
/// `up_options`.
pub(super) fn split_flags(
    args: &[String],
    table: &[(&str, bool)],
) -> Result<(Vec<String>, Flags), String> {
    let mut rest = Vec::new();
    let mut flags = Flags::new();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let (name, inline) = split_inline(arg);
        match table.iter().find(|(flag, _)| *flag == name) {
            Some((_, true)) => {
                let value = next_value(args, &mut index, name, inline)?;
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

const LOGS_FLAGS: &[(&str, bool)] = &[
    ("--tail", true),
    ("--since", true),
    ("--level", true),
    ("--component", true),
    ("--source", true),
    ("--request", true),
    ("--follow", false),
    ("-f", false),
];

pub(super) fn logs_command(args: &[String], env: &Environment) -> Result<Command, String> {
    let (rest, flags) = split_flags(args, LOGS_FLAGS)?;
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
    up_options(
        &args,
        &Environment {
            root: false,
            home: Some(dirs.state.clone()),
            var: crate::env_settings::nothing,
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
