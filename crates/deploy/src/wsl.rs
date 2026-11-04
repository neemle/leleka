//! The Windows front end of the WSL2 route: `leleka.exe` runs the Linux `leleka` inside a WSL2 distribution
//! (`wsl.exe -d NAME --exec ...`), translates paths, and talks to the engine over the loopback HTTP that WSL2 forwards.
//!
//! This file is pure logic (parsers, path translation, advice) plus the thin `wsl.exe` process wrapper. The parsers
//! compile and are unit-tested on every OS; only the Windows entry point (`app.rs`) uses the process wrapper.
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const GIB: u64 = 1 << 30;
/// Distributions that exist for other products and cannot run the engine.
const FOREIGN_DISTROS: [&str; 5] = [
    "docker-desktop",
    "docker-desktop-data",
    "rancher-desktop",
    "rancher-desktop-data",
    "podman-machine-default",
];

// ---------------------------------------------------------------------------------------------------------------
// wsl.exe text

/// `wsl.exe` writes its own messages as UTF-16LE (with NULs between the ASCII bytes); programs run inside the distribution
/// write UTF-8. Decode either.
pub fn decode_console_text(bytes: &[u8]) -> String {
    let utf16 = bytes.len() >= 2
        && (bytes[..2] == [0xff, 0xfe] || (bytes.len() >= 4 && bytes[1] == 0 && bytes[3] == 0));
    if utf16 {
        let units: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        let text = String::from_utf16_lossy(&units);
        return text.trim_start_matches('\u{feff}').to_owned();
    }
    String::from_utf8_lossy(bytes).into_owned()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Distro {
    pub name: String,
    pub state: String,
    pub version: u8,
    pub default: bool,
}

/// `wsl.exe -l -v`:
/// ```text
///   NAME              STATE           VERSION
/// * Ubuntu            Running         2
/// ```
pub fn parse_distro_list(text: &str) -> Vec<Distro> {
    text.lines()
        .filter_map(|line| {
            let line = line.trim_end_matches('\r');
            let default = line.trim_start().starts_with('*');
            let rest = line.trim_start().trim_start_matches('*');
            let fields: Vec<&str> = rest.split_whitespace().collect();
            let [name, state, version] = fields[..] else {
                return None;
            };
            let version: u8 = version.parse().ok()?;
            Some(Distro {
                name: name.to_owned(),
                state: state.to_owned(),
                version,
                default,
            })
        })
        .collect()
}

/// The distribution to use: the requested one, else the default WSL2 distribution that can host the engine, else the first.
pub fn pick_distro(list: &[Distro], requested: Option<&str>) -> Result<String, String> {
    if let Some(name) = requested {
        return list
            .iter()
            .find(|d| d.name.eq_ignore_ascii_case(name))
            .map(|d| d.name.clone())
            .ok_or_else(|| {
                format!(
                    "no WSL distribution named {name:?}; installed: {}",
                    list.iter()
                        .map(|d| d.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            });
    }
    let usable: Vec<&Distro> = list
        .iter()
        .filter(|d| {
            d.version == 2 && !FOREIGN_DISTROS.contains(&d.name.to_ascii_lowercase().as_str())
        })
        .collect();
    usable
        .iter()
        .find(|d| d.default)
        .or(usable.first())
        .map(|d| d.name.clone())
        .ok_or_else(|| {
            "no WSL2 distribution found; install one with `wsl --install -d Ubuntu` (or pass --wsl-distro NAME)".into()
        })
}

// ---------------------------------------------------------------------------------------------------------------
// paths

/// A Linux path for a path the operator typed on Windows.
///
/// * `/home/me/x` (already a Linux path) and `~/x` (with `home` known) pass through.
/// * `C:\Users\me\x` or `C:/Users/me/x` becomes `/mnt/c/Users/me/x` (a Windows drive seen from WSL: slow, see [`is_drvfs`]).
/// * `\\wsl.localhost\Ubuntu\home\me\x` and `\\wsl$\Ubuntu\home\me\x` become `/home/me/x` when `distro` is the one chosen.
pub fn to_wsl_path(path: &str, distro: &str, home: Option<&str>) -> Result<String, String> {
    let normalized = path.replace('\\', "/");
    if let Some(rest) = normalized.strip_prefix("//") {
        let mut parts = rest.splitn(3, '/');
        let (host, share, tail) = (
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
        );
        if host.eq_ignore_ascii_case("wsl$") || host.eq_ignore_ascii_case("wsl.localhost") {
            if !share.eq_ignore_ascii_case(distro) {
                return Err(format!(
                    "{path} is in the WSL distribution {share:?}, but {distro:?} is the one in use"
                ));
            }
            return Ok(format!("/{}", tail.trim_end_matches('/')));
        }
        return Err(format!(
            "{path} is a network share; put the model volume on the WSL disk"
        ));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'/' {
        let drive = (bytes[0] as char).to_ascii_lowercase();
        let tail = normalized[3..].trim_end_matches('/');
        return Ok(if tail.is_empty() {
            format!("/mnt/{drive}")
        } else {
            format!("/mnt/{drive}/{tail}")
        });
    }
    if normalized == "~" || normalized.starts_with("~/") {
        let home = home.ok_or("cannot expand ~ without the home directory of the WSL user")?;
        return Ok(format!(
            "{}{}",
            home.trim_end_matches('/'),
            &normalized[1..]
        ));
    }
    if normalized.starts_with('/') {
        return Ok(normalized);
    }
    Err(format!(
        "{path} must be an absolute path (a Linux path like /home/me/leleka, or a Windows path like C:\\leleka)"
    ))
}

/// A Windows drive or share seen from WSL (`/mnt/c/...`): 9p, far too slow for mapped and direct reads of the model.
pub fn is_drvfs(linux_path: &str) -> bool {
    let mut parts = linux_path.split('/').filter(|p| !p.is_empty());
    parts.next() == Some("mnt")
        && parts
            .next()
            .is_some_and(|d| d.len() == 1 && d.as_bytes()[0].is_ascii_alphabetic())
}

/// The UNC path under which Windows sees a file of the distribution (`\\wsl.localhost\Ubuntu\home\me\x`).
pub fn linux_to_unc(distro: &str, linux_path: &str) -> String {
    format!(
        "\\\\wsl.localhost\\{distro}{}",
        linux_path.replace('/', "\\")
    )
}

/// Flags of `leleka` whose value is a path in the distribution; their values are translated before forwarding.
pub const PATH_FLAGS: [&str; 8] = [
    "--assets",
    "--state-dir",
    "--prefix",
    "--bin-src",
    "--cublas-dir",
    "--mtp-pack",
    "--expert-profile-file",
    "--config",
];

/// Split the bridge's own flags out of `args`, translating the path-valued ones. `--profile FILE` is translated when it
/// names an existing-looking path (contains a path separator or ends in `.json`).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Forwarded {
    pub args: Vec<String>,
    pub distro: Option<String>,
    pub wsl_bin: Option<String>,
    /// `--assets` after translation (checked for the slow Windows mount).
    pub assets: Option<String>,
    pub state_dir: Option<String>,
    pub api_port: Option<u16>,
}

pub fn translate_args(
    args: &[String],
    distro: &str,
    home: Option<&str>,
) -> Result<Forwarded, String> {
    let mut out = Forwarded::default();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => {
                (name.to_owned(), Some(value.to_owned()))
            }
            _ => (arg.clone(), None),
        };
        let takes_value = PATH_FLAGS.contains(&name.as_str())
            || matches!(
                name.as_str(),
                "--profile" | "--wsl-distro" | "--distro" | "--wsl-bin" | "--api-port"
            );
        if !takes_value {
            out.args.push(arg.clone());
            index += 1;
            continue;
        }
        let value = match inline {
            Some(value) => value,
            None => {
                index += 1;
                args.get(index)
                    .ok_or_else(|| format!("{name} needs a value"))?
                    .clone()
            }
        };
        index += 1;
        match name.as_str() {
            "--wsl-distro" | "--distro" => out.distro = Some(value),
            "--wsl-bin" => out.wsl_bin = Some(value),
            "--profile" => {
                let looks_like_path =
                    value.contains('/') || value.contains('\\') || value.ends_with(".json");
                let value = if looks_like_path {
                    to_wsl_path(&value, distro, home)?
                } else {
                    value
                };
                out.args.extend(["--profile".into(), value]);
            }
            "--api-port" => {
                out.api_port = value.parse().ok();
                out.args.extend(["--api-port".into(), value]);
            }
            flag => {
                let translated =
                    to_wsl_path(&value, distro, home).map_err(|e| format!("{flag}: {e}"))?;
                match flag {
                    "--assets" => out.assets = Some(translated.clone()),
                    "--state-dir" => out.state_dir = Some(translated.clone()),
                    _ => {}
                }
                out.args.extend([flag.to_owned(), translated]);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------
// .wslconfig

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WslConfig {
    pub memory_bytes: Option<u64>,
    pub swap_bytes: Option<u64>,
    pub processors: Option<u32>,
}

/// `40GB`, `40G`, `49152MB`, `40 GB`, plain bytes.
pub fn parse_size(text: &str) -> Option<u64> {
    let text = text.trim().trim_matches('"').to_ascii_lowercase();
    let digits: String = text
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let unit = text[digits.len()..].trim();
    let number: f64 = digits.parse().ok()?;
    let scale = match unit {
        "" | "b" => 1.0,
        "kb" | "k" => 1024.0,
        "mb" | "m" => 1024.0 * 1024.0,
        "gb" | "g" => GIB as f64,
        "tb" | "t" => (GIB * 1024) as f64,
        _ => return None,
    };
    Some((number * scale) as u64)
}

/// The `[wsl2]` section of `%UserProfile%\.wslconfig`.
pub fn parse_wslconfig(text: &str) -> WslConfig {
    let mut config = WslConfig::default();
    let mut in_wsl2 = false;
    for line in text.lines() {
        let line = line.split(['#', ';']).next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            in_wsl2 = line
                .trim_matches(['[', ']'])
                .trim()
                .eq_ignore_ascii_case("wsl2");
            continue;
        }
        if !in_wsl2 {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key.trim().to_ascii_lowercase().as_str() {
            "memory" => config.memory_bytes = parse_size(value),
            "swap" => config.swap_bytes = parse_size(value),
            "processors" => config.processors = value.trim().parse().ok(),
            _ => {}
        }
    }
    config
}

/// What WSL2 gives its VM: the configured memory, else half of the host RAM (the WSL2 default).
pub fn effective_wsl_memory(config: &WslConfig, host_total: u64) -> u64 {
    config.memory_bytes.unwrap_or(host_total / 2)
}

/// Advice for `%UserProfile%\.wslconfig`, or `None` when the VM already has what the profile wants.
/// `wanted_gib` is the profile's `wsl_memory_gib` (32 when absent); at least 8 GiB stay with Windows.
pub fn wslconfig_advice(config: &WslConfig, host_total: u64, wanted_gib: u32) -> Option<String> {
    let host_gib = host_total / GIB;
    let wanted = u64::from(wanted_gib).min(host_gib.saturating_sub(8)).max(1);
    let have = effective_wsl_memory(config, host_total);
    let swap_ok = config.swap_bytes.is_some_and(|s| s >= 4 * GIB);
    if have / GIB >= wanted && swap_ok {
        return None;
    }
    let mut text = format!(
        "WSL2 gives its VM {:.0} GiB of the {host_gib} GiB of this machine{}. The laptop profile wants about {wanted} GiB (page cache for the mapped experts and the archive) plus swap. \
In {}\\.wslconfig put:\n[wsl2]\nmemory={wanted}GB\nswap=8GB\nthen run `wsl --shutdown` and start the distribution again.",
        have as f64 / GIB as f64,
        if config.memory_bytes.is_some() {
            " (set in .wslconfig)"
        } else {
            " (the default: half)"
        },
        "%UserProfile%",
    );
    if have / GIB >= wanted {
        text = format!(
            "WSL2 memory is {:.0} GiB, enough, but no swap >= 4 GB is configured. In %UserProfile%\\.wslconfig [wsl2] add swap=8GB, then `wsl --shutdown`.",
            have as f64 / GIB as f64
        );
    }
    Some(text)
}

// ---------------------------------------------------------------------------------------------------------------
// bridge state kept on the Windows side

/// `%LOCALAPPDATA%\leleka\wsl-bridge.json`: what the last `leleka up` through WSL used, so that `status`, `reconfigure`
/// and `down` find the same engine without repeating the flags. Holds no secret.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeState {
    pub distro: String,
    pub leleka_bin: String,
    pub state_dir: String,
    pub api: String,
}

impl BridgeState {
    pub fn path(local_app_data: &Path) -> PathBuf {
        local_app_data.join("leleka").join("wsl-bridge.json")
    }
    pub fn read(local_app_data: &Path) -> Option<BridgeState> {
        serde_json::from_str(&std::fs::read_to_string(Self::path(local_app_data)).ok()?).ok()
    }
    pub fn write(&self, local_app_data: &Path) -> Result<(), String> {
        let path = Self::path(local_app_data);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let mut text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        text.push('\n');
        std::fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the wsl.exe wrapper

/// Locations of `wsl.exe` to try after `PATH`.
pub fn wsl_exe() -> Option<PathBuf> {
    let from_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("wsl.exe"))
            .find(|candidate| candidate.is_file())
    });
    from_path.or_else(|| {
        let root = std::env::var_os("SystemRoot")?;
        let candidate = PathBuf::from(root).join("System32").join("wsl.exe");
        candidate.is_file().then_some(candidate)
    })
}

#[derive(Clone, Debug)]
pub struct Bridge {
    pub wsl: PathBuf,
    pub distro: String,
}

/// Where a build of the Linux `leleka` is searched for inside the distribution (after an explicit `--wsl-bin`).
const FIND_LELEKA: &str = r#"for c in "$1" "$HOME/.local/share/leleka/bin/leleka" "$HOME/leleka/target/release/leleka" "$HOME/leleka-bin/leleka" "$HOME/.cargo/bin/leleka"; do if [ "$c" != "-" ] && [ -x "$c" ]; then echo "$c"; exit 0; fi; done; command -v leleka; true"#;

impl Bridge {
    /// `wsl.exe -d NAME --exec PROGRAM ARGS...` (no shell in between, so no quoting surprises).
    pub fn command(&self, program: &str, args: &[String]) -> std::process::Command {
        let mut command = std::process::Command::new(&self.wsl);
        command.args(["-d", &self.distro, "--exec", program]);
        command.args(args);
        command
    }

    /// Run a program in the distribution and return its stdout (UTF-8) when it succeeds.
    pub fn capture(&self, program: &str, args: &[&str]) -> Result<String, String> {
        let args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
        let output = self
            .command(program, &args)
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("cannot run {}: {e}", self.wsl.display()))?;
        if output.status.success() {
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        } else {
            let stderr = decode_console_text(&output.stderr);
            Err(format!(
                "{program} failed in {}: {}",
                self.distro,
                stderr.lines().next().unwrap_or("no output").trim()
            ))
        }
    }

    /// `$HOME` of the default user of the distribution.
    pub fn home(&self) -> Result<String, String> {
        Ok(self.capture("printenv", &["HOME"])?.trim().to_owned())
    }

    /// A file of the distribution, as text (`None` when it does not exist or cannot be read).
    pub fn read_file(&self, linux_path: &str) -> Option<String> {
        self.capture("cat", &[linux_path]).ok()
    }

    /// The Linux `leleka` to run: `explicit`, else the usual install locations, else `PATH` inside the distribution.
    pub fn find_leleka(&self, explicit: Option<&str>) -> Result<String, String> {
        let found = self.capture("sh", &["-c", FIND_LELEKA, "sh", explicit.unwrap_or("-")])?;
        let found = found.trim();
        if found.is_empty() {
            return Err(format!(
                "the Linux `leleka` was not found in {}; build it there (`cargo build --release -p leleka-deploy` and the other five programs, see docs/windows.md) and pass --wsl-bin PATH",
                self.distro
            ));
        }
        Ok(found.to_owned())
    }
}

/// `wsl.exe -l -v` as parsed distributions.
pub fn list_distros(wsl: &Path) -> Result<Vec<Distro>, String> {
    let output = std::process::Command::new(wsl)
        .args(["-l", "-v"])
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {}: {e}", wsl.display()))?;
    let list = parse_distro_list(&decode_console_text(&output.stdout));
    if list.is_empty() {
        return Err(
            "`wsl -l -v` lists no distribution; install one with `wsl --install -d Ubuntu`".into(),
        );
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf16_wsl_output_is_decoded() {
        let text = "  NAME      STATE           VERSION\r\n* Ubuntu    Running         2\r\n";
        let mut bytes = vec![0xff, 0xfe];
        for unit in text.encode_utf16() {
            bytes.extend(unit.to_le_bytes());
        }
        assert_eq!(decode_console_text(&bytes), text);
        // Without a BOM, and plain UTF-8 from a Linux program.
        let no_bom: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(decode_console_text(&no_bom), text);
        assert_eq!(
            decode_console_text("/home/para\n".as_bytes()),
            "/home/para\n"
        );
    }

    #[test]
    fn the_distribution_list_is_parsed_and_the_right_one_is_picked() {
        let list = parse_distro_list(
            "  NAME              STATE           VERSION\r\n* docker-desktop    Stopped         2\r\n  Ubuntu            Running         2\r\n  Debian            Stopped         1\r\n",
        );
        assert_eq!(list.len(), 3);
        assert!(list[0].default && list[0].name == "docker-desktop");
        // The default distribution belongs to Docker: skip it; Debian is WSL1: skip it too.
        assert_eq!(pick_distro(&list, None).unwrap(), "Ubuntu");
        assert_eq!(pick_distro(&list, Some("ubuntu")).unwrap(), "Ubuntu");
        assert!(
            pick_distro(&list, Some("Arch"))
                .unwrap_err()
                .contains("installed: docker-desktop, Ubuntu, Debian")
        );
        assert!(
            pick_distro(&list[..1], None)
                .unwrap_err()
                .contains("wsl --install")
        );
        let two = parse_distro_list("  NAME STATE VERSION\n  A Stopped 2\n* B Stopped 2\n");
        assert_eq!(pick_distro(&two, None).unwrap(), "B");
        assert!(parse_distro_list("garbage in\nthe output").is_empty());
    }

    #[test]
    fn windows_paths_become_wsl_paths() {
        let to = |p: &str| to_wsl_path(p, "Ubuntu", Some("/home/para"));
        assert_eq!(
            to("C:\\Users\\para\\leleka").unwrap(),
            "/mnt/c/Users/para/leleka"
        );
        assert_eq!(to("d:/models/").unwrap(), "/mnt/d/models");
        assert_eq!(to("C:\\").unwrap(), "/mnt/c");
        assert_eq!(
            to("\\\\wsl.localhost\\Ubuntu\\home\\para\\laptop").unwrap(),
            "/home/para/laptop"
        );
        assert_eq!(to("\\\\wsl$\\ubuntu\\home\\para").unwrap(), "/home/para");
        assert!(
            to("\\\\wsl$\\Debian\\home\\x")
                .unwrap_err()
                .contains("Debian")
        );
        assert!(
            to("\\\\fileserver\\share\\m")
                .unwrap_err()
                .contains("network share")
        );
        assert_eq!(to("/home/para/laptop").unwrap(), "/home/para/laptop");
        assert_eq!(to("~/laptop").unwrap(), "/home/para/laptop");
        assert!(to("relative\\dir").unwrap_err().contains("absolute"));
        assert!(to_wsl_path("~/x", "Ubuntu", None).is_err());
        assert!(
            is_drvfs("/mnt/c/Users/x")
                && is_drvfs("/mnt/d")
                && !is_drvfs("/mnt/wsl/x")
                && !is_drvfs("/home/para/mnt/c")
        );
        assert_eq!(
            linux_to_unc("Ubuntu", "/home/para/.local/state/leleka/api-key"),
            "\\\\wsl.localhost\\Ubuntu\\home\\para\\.local\\state\\leleka\\api-key"
        );
    }

    #[test]
    fn forwarded_arguments_translate_only_the_path_flags() {
        let args: Vec<String> = [
            "--assets",
            "\\\\wsl.localhost\\Ubuntu\\home\\para\\laptop",
            "--state-dir=~/state",
            "--gpu",
            "0",
            "--foreground",
            "--wsl-distro",
            "Ubuntu",
            "--profile",
            "rtx3080-16g",
            "--api-port",
            "9000",
            "--cublas-dir",
            "C:\\cuda\\bin",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let f = translate_args(&args, "Ubuntu", Some("/home/para")).unwrap();
        assert_eq!(f.distro.as_deref(), Some("Ubuntu"));
        assert_eq!(f.assets.as_deref(), Some("/home/para/laptop"));
        assert_eq!(f.state_dir.as_deref(), Some("/home/para/state"));
        assert_eq!(f.api_port, Some(9000));
        assert_eq!(
            f.args,
            [
                "--assets",
                "/home/para/laptop",
                "--state-dir",
                "/home/para/state",
                "--gpu",
                "0",
                "--foreground",
                "--profile",
                "rtx3080-16g",
                "--api-port",
                "9000",
                "--cublas-dir",
                "/mnt/c/cuda/bin"
            ]
        );
        let profile =
            translate_args(&["--profile".into(), "C:\\p\\mine.json".into()], "U", None).unwrap();
        assert_eq!(profile.args, ["--profile", "/mnt/c/p/mine.json"]);
        assert!(
            translate_args(&["--assets".into()], "U", None)
                .unwrap_err()
                .contains("needs a value")
        );
        assert!(
            translate_args(&["--assets".into(), "rel".into()], "U", None)
                .unwrap_err()
                .contains("--assets")
        );
    }

    #[test]
    fn wslconfig_is_parsed_and_judged() {
        assert_eq!(parse_size("40GB"), Some(40 * GIB));
        assert_eq!(parse_size(" 49152 MB "), Some(48 * GIB));
        assert_eq!(parse_size("\"8g\""), Some(8 * GIB));
        assert_eq!(parse_size("lots"), None);
        let config = parse_wslconfig(
            "[boot]\nmemory=1GB\n[wsl2]\n# c\nMemory=40GB ; inline\nswap=8GB\nprocessors=12\n[experimental]\nmemory=2GB\n",
        );
        assert_eq!(
            config,
            WslConfig {
                memory_bytes: Some(40 * GIB),
                swap_bytes: Some(8 * GIB),
                processors: Some(12)
            }
        );
        // This laptop: 48 GB, memory=40GB swap=8GB -> fine.
        assert_eq!(wslconfig_advice(&config, 48 * GIB, 32), None);
        // No file at all: half of 48 GB, no swap.
        let advice = wslconfig_advice(&WslConfig::default(), 48 * GIB, 32).unwrap();
        assert!(
            advice.contains("24 GiB")
                && advice.contains("memory=32GB")
                && advice.contains("swap=8GB")
                && advice.contains("wsl --shutdown"),
            "{advice}"
        );
        // Small host: at least 8 GiB stay with Windows.
        let advice = wslconfig_advice(&WslConfig::default(), 32 * GIB, 32).unwrap();
        assert!(advice.contains("memory=24GB"), "{advice}");
        // Enough memory but no swap.
        let only_memory = WslConfig {
            memory_bytes: Some(40 * GIB),
            ..WslConfig::default()
        };
        assert!(
            wslconfig_advice(&only_memory, 48 * GIB, 32)
                .unwrap()
                .contains("no swap")
        );
    }

    #[test]
    fn bridge_state_round_trips_through_the_profile_directory() {
        let dir = std::env::temp_dir().join(format!("leleka-bridge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(BridgeState::read(&dir), None);
        let state = BridgeState {
            distro: "Ubuntu".into(),
            leleka_bin: "/home/para/leleka-bin/leleka".into(),
            state_dir: "/home/para/.local/state/leleka".into(),
            api: "127.0.0.1:8081".into(),
        };
        state.write(&dir).unwrap();
        assert_eq!(BridgeState::read(&dir), Some(state));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
