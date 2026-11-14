//! Flag parsing shared by the commands: values, ranges, ports and the `up` options.

use super::{Dirs, Environment, Flags, ModeChoice, PathBuf, Ports, ReconfigureArgs, UP_FLAGS, UpOptions};

impl ReconfigureArgs {
    /// The budget and the preset are fixed when the CUDA context is created.
    pub fn needs_restart(&self) -> bool {
        self.gpu_budget_gib.is_some() || self.preset.is_some()
    }
}

/// `--name=value` split at the first `=` when it follows a long option; otherwise the argument is the name.
pub(super) fn split_inline(arg: &str) -> (&str, Option<String>) {
    match arg.split_once('=') {
        Some((name, value)) if name.starts_with("--") => (name, Some(value.to_owned())),
        _ => (arg, None),
    }
}

/// The value of a flag: inline, or the next argument (which `index` then points at).
pub(super) fn next_value(
    args: &[String],
    index: &mut usize,
    name: &str,
    inline: Option<String>,
) -> Result<String, String> {
    match inline {
        Some(value) => Ok(value),
        None => {
            *index += 1;
            args.get(*index)
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        }
    }
}

/// The value of a flag of the table: `None` for a flag without one, which must not be given one.
fn flag_value(
    args: &[String],
    index: &mut usize,
    name: &str,
    takes_value: bool,
    inline: Option<String>,
) -> Result<Option<String>, String> {
    if takes_value {
        return next_value(args, index, name, inline).map(Some);
    }
    if inline.is_some() {
        return Err(format!("{name} takes no value"));
    }
    Ok(None)
}

pub(super) fn parse_flags(args: &[String], table: &[(&str, bool)]) -> Result<Flags, String> {
    let mut flags = Flags::new();
    let mut index = 0;
    while index < args.len() {
        let (name, inline) = split_inline(&args[index]);
        let Some((_, takes_value)) = table.iter().find(|(flag, _)| *flag == name) else {
            return Err(format!("unknown option {name:?}; see `leleka --help`"));
        };
        let value = flag_value(args, &mut index, name, *takes_value, inline)?;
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
    let dirs = up_dirs(&flags, env)?;
    let mode = up_mode(&flags)?;
    let kar_fd = up_kar_fd(&flags, mode)?;
    check_mode_for_host(mode, env)?;
    let ports = up_ports(&flags)?;
    let (cublas_dir, expert_profile_file) = up_files(&flags)?;
    let numbers = UpNumbers::read(&flags, env)?;
    let chosen = Chosen {
        dirs,
        mode,
        kar_fd,
        ports,
        cublas_dir,
        expert_profile_file,
    };
    Ok(assemble_up_options(&flags, chosen, numbers))
}

/// `--cublas-dir` (absolute) and `--expert-profile-file` (not together with `--no-expert-tier`).
fn up_files(flags: &Flags) -> Result<(Option<PathBuf>, Option<PathBuf>), String> {
    let cublas_dir = text(flags, "--cublas-dir").map(PathBuf::from);
    if let Some(dir) = &cublas_dir
        && !is_absolute(dir)
    {
        return Err("--cublas-dir must be an absolute path".into());
    }
    let expert_profile_file = text(flags, "--expert-profile-file").map(PathBuf::from);
    if expert_profile_file.is_some() && flags.contains_key("--no-expert-tier") {
        return Err("--expert-profile-file and --no-expert-tier contradict each other".into());
    }
    Ok((cublas_dir, expert_profile_file))
}

/// The options of `up` that are checked against the host or each other.
struct Chosen {
    dirs: Dirs,
    mode: ModeChoice,
    kar_fd: Option<u32>,
    ports: Ports,
    cublas_dir: Option<PathBuf>,
    expert_profile_file: Option<PathBuf>,
}

/// The numeric options of `up` and the preset.
struct UpNumbers {
    gpu: u32,
    preset: crate::resources::Preset,
    gpu_budget_gib: Option<u64>,
    context_tokens: Option<u32>,
    timeout_s: u64,
}

impl UpNumbers {
    fn read(flags: &Flags, env: &Environment) -> Result<Self, String> {
        let gpu = number(flags, "--gpu", 0u32)?;
        let preset = up_preset(flags, env)?;
        Ok(Self {
            gpu,
            preset,
            gpu_budget_gib: ranged(flags, "--gpu-budget-gib", 1u64..=1024)?,
            context_tokens: ranged(flags, "--context-tokens", 1u32..=262_144)?,
            timeout_s: up_timeout(flags)?,
        })
    }
}

fn up_dirs(flags: &Flags, env: &Environment) -> Result<Dirs, String> {
    let defaults = Dirs::defaults(env.root, env.home.as_deref(), env.var);
    let abs = |name: &str, fallback: PathBuf| -> Result<PathBuf, String> {
        let path = text(flags, name).map(PathBuf::from).unwrap_or(fallback);
        if !is_absolute(&path) {
            return Err(format!(
                "{name} must be an absolute path (got {})",
                path.display()
            ));
        }
        Ok(path)
    };
    Ok(Dirs {
        prefix: abs("--prefix", defaults.prefix)?,
        state: abs("--state-dir", defaults.state)?,
        assets: abs("--assets", defaults.assets)?,
    })
}

fn up_mode(flags: &Flags) -> Result<ModeChoice, String> {
    if flags.contains_key("--foreground") {
        if flags.contains_key("--mode") {
            return Err("use either --foreground or --mode".into());
        }
        return Ok(ModeChoice::Foreground);
    }
    match text(flags, "--mode").unwrap_or("auto") {
        "auto" => Ok(ModeChoice::Auto),
        "system" => Ok(ModeChoice::System),
        "user" => Ok(ModeChoice::User),
        "foreground" => Ok(ModeChoice::Foreground),
        "none" => Ok(ModeChoice::None),
        other => Err(format!(
            "--mode must be auto, system, user, foreground or none, not {other:?}"
        )),
    }
}

fn up_kar_fd(flags: &Flags, mode: ModeChoice) -> Result<Option<u32>, String> {
    if flags.get("--kar-fd").is_none() {
        return Ok(None);
    }
    let fd: u32 = number(flags, "--kar-fd", 0u32)?;
    if !(3..=1_048_576).contains(&fd) {
        return Err("--kar-fd must be an inherited descriptor number of 3 or higher".into());
    }
    if matches!(mode, ModeChoice::System | ModeChoice::User) {
        return Err(concat!(
            "--kar-fd belongs to a process that holds the descriptor; use it with ",
            "--foreground or --mode none, not with a systemd unit"
        )
        .into());
    }
    Ok(Some(fd))
}

/// A systemd mode needs systemd, and the system one needs root.
fn check_mode_for_host(mode: ModeChoice, env: &Environment) -> Result<(), String> {
    if cfg!(windows) && matches!(mode, ModeChoice::System | ModeChoice::User) {
        return Err(
            "--mode system/user need systemd; on Windows use --foreground (or --mode none to only \
            prepare)"
                .into(),
        );
    }
    if mode == ModeChoice::System && !env.root {
        return Err("--mode system needs root (use sudo), or --mode user / --foreground".into());
    }
    Ok(())
}

fn up_ports(flags: &Flags) -> Result<Ports, String> {
    let ports = Ports {
        api: format!("{}:{}", api_bind(flags)?, port(flags, "--api-port", 8081)?),
        engine: format!("127.0.0.1:{}", port(flags, "--engine-port", 18766)?),
        daemon: format!("127.0.0.1:{}", port(flags, "--daemon-port", 18080)?),
    };
    let distinct = [&ports.api, &ports.engine, &ports.daemon];
    if distinct[0] == distinct[1] || distinct[0] == distinct[2] || distinct[1] == distinct[2] {
        return Err("the API, engine and gateway ports must differ".into());
    }
    Ok(ports)
}

fn up_preset(flags: &Flags, env: &Environment) -> Result<crate::resources::Preset, String> {
    match text(flags, "--preset") {
        Some(value) => crate::resources::Preset::parse(value),
        None => match (env.var)("LELEKA_PRESET") {
            Some(value) if !value.is_empty() => crate::resources::Preset::parse(&value),
            _ => Ok(crate::resources::Preset::Dedicated),
        },
    }
}

fn up_timeout(flags: &Flags) -> Result<u64, String> {
    let value: u64 = number(flags, "--timeout-s", 3600)?;
    if !(1..=86_400).contains(&value) {
        return Err("--timeout-s must be 1..86400".into());
    }
    Ok(value)
}

fn assemble_up_options(flags: &Flags, chosen: Chosen, numbers: UpNumbers) -> UpOptions {
    UpOptions {
        dry_run: flags.contains_key("--dry-run"),
        json: flags.contains_key("--json"),
        profile: text(flags, "--profile").map(str::to_owned),
        gpu: numbers.gpu,
        dirs: chosen.dirs,
        bin_src: text(flags, "--bin-src").map(PathBuf::from),
        mode: chosen.mode,
        preset: numbers.preset,
        ports: chosen.ports,
        gpu_budget_gib: numbers.gpu_budget_gib,
        context_tokens: numbers.context_tokens,
        service_user: text(flags, "--service-user").map(str::to_owned),
        kar_fd: chosen.kar_fd,
        fetch: !flags.contains_key("--no-fetch"),
        reverify: flags.contains_key("--reverify"),
        quick: flags.contains_key("--quick"),
        trust_archive: flags.contains_key("--trust-archive"),
        mtp_pack: text(flags, "--mtp-pack").map(PathBuf::from),
        expert_profile_file: chosen.expert_profile_file,
        no_expert_tier: flags.contains_key("--no-expert-tier"),
        cublas_dir: chosen.cublas_dir,
        install_cublas: !flags.contains_key("--no-install-cublas"),
        timeout_s: numbers.timeout_s,
    }
}
