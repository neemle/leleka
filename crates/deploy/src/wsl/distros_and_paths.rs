//! WSL console text, the distribution list and the translation of paths and arguments.

use super::{Distro, FOREIGN_DISTROS, Forwarded, GIB, PATH_FLAGS};

// ---------------------------------------------------------------------------------------------------------------
// wsl.exe text

/// `wsl.exe` writes its own messages as UTF-16LE (with NULs between the ASCII bytes); programs run inside the
/// distribution write UTF-8. Decode either.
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

/// The distribution to use: the requested one, else the default WSL2 distribution that can host the engine, else the
/// first.
pub fn pick_distro(list: &[Distro], requested: Option<&str>) -> Result<String, String> {
    if let Some(name) = requested {
        return named_distro(list, name);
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

fn named_distro(list: &[Distro], name: &str) -> Result<String, String> {
    list.iter()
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
        })
}

// ---------------------------------------------------------------------------------------------------------------
// paths

/// A Linux path for a path the operator typed on Windows.
///
/// * `/home/me/x` (already a Linux path) and `~/x` (with `home` known) pass through.
/// * `C:\Users\me\x` or `C:/Users/me/x` becomes `/mnt/c/Users/me/x` (a Windows drive seen from WSL: slow, see
///   [`is_drvfs`]).
/// * `\\wsl.localhost\Ubuntu\home\me\x` and `\\wsl$\Ubuntu\home\me\x` become `/home/me/x` when `distro` is the one
///   chosen.
pub fn to_wsl_path(path: &str, distro: &str, home: Option<&str>) -> Result<String, String> {
    let normalized = path.replace('\\', "/");
    if let Some(rest) = normalized.strip_prefix("//") {
        return unc_to_wsl(path, rest, distro);
    }
    if let Some(mounted) = drive_to_wsl(&normalized) {
        return Ok(mounted);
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

/// `\\wsl.localhost\Ubuntu\home\me\x` (`rest` is what follows the two slashes) in the distribution in use; any other
/// share is refused.
fn unc_to_wsl(path: &str, rest: &str, distro: &str) -> Result<String, String> {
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
    Err(format!(
        "{path} is a network share; put the model volume on the WSL disk"
    ))
}

/// `C:/Users/me/x` as `/mnt/c/Users/me/x`; `None` for a path that does not start with a drive letter.
fn drive_to_wsl(normalized: &str) -> Option<String> {
    let bytes = normalized.as_bytes();
    if bytes.len() < 3 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || bytes[2] != b'/' {
        return None;
    }
    let drive = (bytes[0] as char).to_ascii_lowercase();
    let tail = normalized[3..].trim_end_matches('/');
    Some(if tail.is_empty() {
        format!("/mnt/{drive}")
    } else {
        format!("/mnt/{drive}/{tail}")
    })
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

pub fn translate_args(
    args: &[String],
    distro: &str,
    home: Option<&str>,
) -> Result<Forwarded, String> {
    let mut out = Forwarded::default();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let (name, inline) = split_flag(arg);
        if !takes_value(&name) {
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
        forward_flag(&mut out, &name, value, distro, home)?;
    }
    Ok(out)
}

/// `--name=value` as the name and the inline value; any other argument is a name.
fn split_flag(arg: &str) -> (String, Option<String>) {
    match arg.split_once('=') {
        Some((name, value)) if name.starts_with("--") => (name.to_owned(), Some(value.to_owned())),
        _ => (arg.to_owned(), None),
    }
}

/// The flags whose value is a path or is read here.
fn takes_value(name: &str) -> bool {
    PATH_FLAGS.contains(&name)
        || matches!(
            name,
            "--profile" | "--wsl-distro" | "--distro" | "--wsl-bin" | "--api-port"
        )
}

/// One flag with its value: kept for this side, or translated and passed on to the Linux command.
fn forward_flag(
    out: &mut Forwarded,
    name: &str,
    value: String,
    distro: &str,
    home: Option<&str>,
) -> Result<(), String> {
    match name {
        "--wsl-distro" | "--distro" => out.distro = Some(value),
        "--wsl-bin" => out.wsl_bin = Some(value),
        "--profile" => forward_profile(out, value, distro, home)?,
        "--api-port" => {
            out.api_port = value.parse().ok();
            out.args.extend(["--api-port".into(), value]);
        }
        flag => forward_path_flag(out, flag, value, distro, home)?,
    }
    Ok(())
}

/// `--profile`: a path to a profile file is translated, a built-in name goes through.
fn forward_profile(
    out: &mut Forwarded,
    value: String,
    distro: &str,
    home: Option<&str>,
) -> Result<(), String> {
    let looks_like_path = value.contains('/') || value.contains('\\') || value.ends_with(".json");
    let value = if looks_like_path {
        to_wsl_path(&value, distro, home)?
    } else {
        value
    };
    out.args.extend(["--profile".into(), value]);
    Ok(())
}

/// Any other path flag: translated, and remembered when it names the assets or the state directory.
fn forward_path_flag(
    out: &mut Forwarded,
    flag: &str,
    value: String,
    distro: &str,
    home: Option<&str>,
) -> Result<(), String> {
    let translated = to_wsl_path(&value, distro, home).map_err(|e| format!("{flag}: {e}"))?;
    match flag {
        "--assets" => out.assets = Some(translated.clone()),
        "--state-dir" => out.state_dir = Some(translated.clone()),
        _ => {}
    }
    out.args.extend([flag.to_owned(), translated]);
    Ok(())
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
