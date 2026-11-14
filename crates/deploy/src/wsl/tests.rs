//! Unit tests of the WSL2 front end: decoding of UTF-16 `wsl.exe` output, picking the distribution, translation of
//! Windows, Linux and DrvFs paths and of forwarded arguments, `.wslconfig` advice, and the bridge state file.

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
        "  NAME              STATE           VERSION\r\n* docker-desktop    Stopped         2\r\n  Ubuntu            \
        Running         2\r\n  Debian            Stopped         1\r\n",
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
    check_linux_paths_translate();
    check_drvfs_paths_are_detected();
    check_a_linux_path_has_a_unc_form();
}

fn check_linux_paths_translate() {
    let to = |p: &str| to_wsl_path(p, "Ubuntu", Some("/home/para"));
    assert_eq!(to("/home/para/laptop").unwrap(), "/home/para/laptop");
    assert_eq!(to("~/laptop").unwrap(), "/home/para/laptop");
    assert!(to("relative\\dir").unwrap_err().contains("absolute"));
    assert!(to_wsl_path("~/x", "Ubuntu", None).is_err());
}

fn check_drvfs_paths_are_detected() {
    assert!(
        is_drvfs("/mnt/c/Users/x")
            && is_drvfs("/mnt/d")
            && !is_drvfs("/mnt/wsl/x")
            && !is_drvfs("/home/para/mnt/c")
    );
}

fn check_a_linux_path_has_a_unc_form() {
    assert_eq!(
        linux_to_unc("Ubuntu", "/home/para/.local/state/leleka/api-key"),
        "\\\\wsl.localhost\\Ubuntu\\home\\para\\.local\\state\\leleka\\api-key"
    );
}

/// A command line with path flags, flags for this side and flags that go through.
const FORWARDED_COMMAND_LINE: [&str; 14] = [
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
];

#[test]
fn forwarded_arguments_translate_only_the_path_flags() {
    let f = translate_args(&forwarded_arguments(), "Ubuntu", Some("/home/para")).unwrap();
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
    check_the_profile_path_is_translated();
    check_missing_values_are_refused();
}

fn forwarded_arguments() -> Vec<String> {
    FORWARDED_COMMAND_LINE
        .iter()
        .map(|s| s.to_string())
        .collect()
}

fn check_the_profile_path_is_translated() {
    let profile =
        translate_args(&["--profile".into(), "C:\\p\\mine.json".into()], "U", None).unwrap();
    assert_eq!(profile.args, ["--profile", "/mnt/c/p/mine.json"]);
}

fn check_missing_values_are_refused() {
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
    check_wslconfig_advice(&config);
}

fn check_wslconfig_advice(config: &WslConfig) {
    // This laptop: 48 GB, memory=40GB swap=8GB -> fine.
    assert_eq!(wslconfig_advice(config, 48 * GIB, 32), None);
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
