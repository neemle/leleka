//! Moved out of the parent module by STRA-338: impl ReconfigureArgs, fn parse_flags, fn number, fn api_bind, fn ranged, fn text ....

#[allow(unused_imports)]
use super::*;

impl ReconfigureArgs {
    /// The budget and the preset are fixed when the CUDA context is created.
    pub fn needs_restart(&self) -> bool {
        self.gpu_budget_gib.is_some() || self.preset.is_some()
    }
}

pub(super) fn parse_flags(args: &[String], table: &[(&str, bool)]) -> Result<Flags, String> {
    let mut flags = Flags::new();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_owned())),
            _ => (arg.as_str(), None),
        };
        let Some((_, takes_value)) = table.iter().find(|(flag, _)| *flag == name) else {
            return Err(format!("unknown option {name:?}; see `leleka --help`"));
        };
        let value = if *takes_value {
            match inline {
                Some(value) => Some(value),
                None => {
                    index += 1;
                    Some(
                        args.get(index)
                            .ok_or_else(|| format!("{name} needs a value"))?
                            .clone(),
                    )
                }
            }
        } else if inline.is_some() {
            return Err(format!("{name} takes no value"));
        } else {
            None
        };
        if flags.insert(name.to_owned(), value).is_some() {
            return Err(format!("{name} given twice"));
        }
        index += 1;
    }
    Ok(flags)
}

pub(super) fn number<T: std::str::FromStr>(
    flags: &Flags,
    name: &str,
    default: T,
) -> Result<T, String> {
    match flags.get(name) {
        None => Ok(default),
        Some(value) => value
            .as_deref()
            .unwrap_or("")
            .parse()
            .map_err(|_| format!("{name} needs a number")),
    }
}

/// `--api-bind IP`: where the public API listens. Loopback unless asked; the engine and the gateway always
/// stay on loopback. A non-loopback bind is for containers (publish the port to 127.0.0.1 on the host).
pub(super) fn api_bind(flags: &Flags) -> Result<String, String> {
    match text(flags, "--api-bind") {
        None => Ok("127.0.0.1".into()),
        Some(ip) => match ip.parse::<std::net::IpAddr>() {
            Ok(std::net::IpAddr::V4(v4)) => Ok(v4.to_string()),
            Ok(std::net::IpAddr::V6(_)) => Err("--api-bind takes an IPv4 address".into()),
            Err(_) => Err(format!("--api-bind needs an IP address, not {ip:?}")),
        },
    }
}

pub(super) fn ranged<T: std::str::FromStr + PartialOrd + std::fmt::Display + Copy>(
    flags: &Flags,
    name: &str,
    range: std::ops::RangeInclusive<T>,
) -> Result<Option<T>, String> {
    if !flags.contains_key(name) {
        return Ok(None);
    }
    let value: T = number(flags, name, *range.start())?;
    if !range.contains(&value) {
        return Err(format!("{name} must be {}..{}", range.start(), range.end()));
    }
    Ok(Some(value))
}

pub(super) fn text<'a>(flags: &'a Flags, name: &str) -> Option<&'a str> {
    flags.get(name).and_then(|v| v.as_deref())
}

pub(super) fn port(flags: &Flags, name: &str, default: u16) -> Result<u16, String> {
    let value: u16 = number(flags, name, default)?;
    if value < 1024 {
        return Err(format!("{name} must be 1024..65535"));
    }
    Ok(value)
}

/// An absolute path; on Windows also a rooted one without a drive (`\data` or `/data`, relative to the current drive).
pub(super) fn is_absolute(path: &std::path::Path) -> bool {
    path.is_absolute() || (cfg!(windows) && path.has_root())
}

pub(super) fn up_options(args: &[String], env: &Environment) -> Result<UpOptions, String> {
    let flags = parse_flags(args, UP_FLAGS)?;
    let defaults = Dirs::defaults(env.root, env.home.as_deref(), env.var);
    let abs = |name: &str, fallback: PathBuf| -> Result<PathBuf, String> {
        let path = text(&flags, name).map(PathBuf::from).unwrap_or(fallback);
        if !is_absolute(&path) {
            return Err(format!(
                "{name} must be an absolute path (got {})",
                path.display()
            ));
        }
        Ok(path)
    };
    let dirs = Dirs {
        prefix: abs("--prefix", defaults.prefix)?,
        state: abs("--state-dir", defaults.state)?,
        assets: abs("--assets", defaults.assets)?,
    };
    let mode = if flags.contains_key("--foreground") {
        if flags.contains_key("--mode") {
            return Err("use either --foreground or --mode".into());
        }
        ModeChoice::Foreground
    } else {
        match text(&flags, "--mode").unwrap_or("auto") {
            "auto" => ModeChoice::Auto,
            "system" => ModeChoice::System,
            "user" => ModeChoice::User,
            "foreground" => ModeChoice::Foreground,
            "none" => ModeChoice::None,
            other => {
                return Err(format!(
                    "--mode must be auto, system, user, foreground or none, not {other:?}"
                ));
            }
        }
    };
    let kar_fd = match flags.get("--kar-fd") {
        None => None,
        Some(_) => {
            let fd: u32 = number(&flags, "--kar-fd", 0u32)?;
            if !(3..=1_048_576).contains(&fd) {
                return Err(
                    "--kar-fd must be an inherited descriptor number of 3 or higher".into(),
                );
            }
            if matches!(mode, ModeChoice::System | ModeChoice::User) {
                return Err("--kar-fd belongs to a process that holds the descriptor; use it with --foreground or --mode none, not with a systemd unit".into());
            }
            Some(fd)
        }
    };
    if cfg!(windows) && matches!(mode, ModeChoice::System | ModeChoice::User) {
        return Err("--mode system/user need systemd; on Windows use --foreground (or --mode none to only prepare)".into());
    }
    if mode == ModeChoice::System && !env.root {
        return Err("--mode system needs root (use sudo), or --mode user / --foreground".into());
    }
    let ports = Ports {
        api: format!(
            "{}:{}",
            api_bind(&flags)?,
            port(&flags, "--api-port", 8081)?
        ),
        engine: format!("127.0.0.1:{}", port(&flags, "--engine-port", 18766)?),
        daemon: format!("127.0.0.1:{}", port(&flags, "--daemon-port", 18080)?),
    };
    let distinct = [&ports.api, &ports.engine, &ports.daemon];
    if distinct[0] == distinct[1] || distinct[0] == distinct[2] || distinct[1] == distinct[2] {
        return Err("the API, engine and gateway ports must differ".into());
    }
    let cublas_dir = text(&flags, "--cublas-dir").map(PathBuf::from);
    if let Some(dir) = &cublas_dir
        && !is_absolute(dir)
    {
        return Err("--cublas-dir must be an absolute path".into());
    }
    let expert_profile_file = text(&flags, "--expert-profile-file").map(PathBuf::from);
    if expert_profile_file.is_some() && flags.contains_key("--no-expert-tier") {
        return Err("--expert-profile-file and --no-expert-tier contradict each other".into());
    }
    Ok(UpOptions {
        dry_run: flags.contains_key("--dry-run"),
        json: flags.contains_key("--json"),
        profile: text(&flags, "--profile").map(str::to_owned),
        gpu: number(&flags, "--gpu", 0u32)?,
        dirs,
        bin_src: text(&flags, "--bin-src").map(PathBuf::from),
        mode,
        preset: match text(&flags, "--preset") {
            Some(value) => crate::resources::Preset::parse(value)?,
            None => match (env.var)("LELEKA_PRESET") {
                Some(value) if !value.is_empty() => crate::resources::Preset::parse(&value)?,
                _ => crate::resources::Preset::Dedicated,
            },
        },
        ports,
        gpu_budget_gib: ranged(&flags, "--gpu-budget-gib", 1u64..=1024)?,
        context_tokens: ranged(&flags, "--context-tokens", 1u32..=262_144)?,
        service_user: text(&flags, "--service-user").map(str::to_owned),
        kar_fd,
        fetch: !flags.contains_key("--no-fetch"),
        reverify: flags.contains_key("--reverify"),
        quick: flags.contains_key("--quick"),
        trust_archive: flags.contains_key("--trust-archive"),
        mtp_pack: text(&flags, "--mtp-pack").map(PathBuf::from),
        expert_profile_file,
        no_expert_tier: flags.contains_key("--no-expert-tier"),
        cublas_dir,
        install_cublas: !flags.contains_key("--no-install-cublas"),
        timeout_s: {
            let value: u64 = number(&flags, "--timeout-s", 3600)?;
            if !(1..=86_400).contains(&value) {
                return Err("--timeout-s must be 1..86400".into());
            }
            value
        },
    })
}
