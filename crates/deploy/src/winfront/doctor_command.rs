//! `leleka doctor` on Windows.

use super::{
    Bridge, BridgeState, PathBuf, ProbeRequest, find_repo, list_distros, local_app_data, parse_wslconfig, pick_distro,
    probe, wsl_exe, wslconfig_advice,
};
use crate::{facts::Facts, layout::Paths, wsl::Distro};
use std::path::Path;

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// `leleka doctor [--assets DIR]`: everything this machine tells about the two routes, then what is missing and the one
/// command that fixes the first missing thing.
pub(super) async fn doctor(args: &[String]) -> i32 {
    let home = std::env::var_os("USERPROFILE").map(PathBuf::from);
    let paths = doctor_dirs(home.as_deref(), args).paths();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from));
    let facts = probe(&ProbeRequest {
        binary_dir: exe_dir.clone(),
        ..ProbeRequest::default()
    });
    print_windows_facts(&facts);
    let (wsl_found, linux_leleka_found) = print_wsl_route(home.as_deref(), &facts);
    println!("native route:");
    let native_missing = print_native_programs(exe_dir.as_deref());
    let cublas_missing = print_libraries(&facts);
    let volume_missing = print_volume(&paths);
    let inputs = crate::doctor::Inputs {
        repo: find_repo(),
        gpu_found: !facts.gpus.is_empty(),
        native_binaries_missing: native_missing,
        cublas_missing,
        volume_missing,
        assets: paths.dirs.assets.clone(),
        wsl_found,
        linux_leleka_found,
    };
    print_verdict(&inputs);
    print_next_command(&inputs, &paths)
}

/// The default directories with the `--assets` of the command line.
fn doctor_dirs(home: Option<&Path>, args: &[String]) -> crate::layout::Dirs {
    let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let mut dirs = crate::layout::Dirs::defaults(false, home, &var);
    apply_assets_flag(&mut dirs, args);
    dirs
}

fn apply_assets_flag(dirs: &mut crate::layout::Dirs, args: &[String]) {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if let Some(value) = arg.strip_prefix("--assets=") {
            dirs.assets = PathBuf::from(value);
        } else if arg == "--assets"
            && let Some(value) = iter.next()
        {
            dirs.assets = PathBuf::from(value);
        }
    }
}

fn print_windows_facts(facts: &Facts) {
    println!("windows facts:");
    println!("  os/arch      {}/{}", facts.os, facts.arch);
    println!("  cpu          {} logical cores", facts.cpu_cores);
    println!(
        "  ram          {} total, {} available",
        gib(facts.memory.total),
        gib(facts.memory.available)
    );
    if facts.gpus.is_empty() {
        println!(
            "  gpu          none ({})",
            facts
                .nvidia_smi_error
                .as_deref()
                .unwrap_or("nvidia-smi listed nothing")
        );
    }
    for gpu in &facts.gpus {
        println!(
            "  gpu {}        {} sm_{} {} MiB ({} free), driver {}",
            gpu.index,
            gpu.name,
            gpu.sm.map_or("?".into(), |s| s.to_string()),
            gpu.vram_total_mib,
            gpu.vram_free_mib,
            gpu.driver
        );
    }
}

/// The WSL2 route: `.wslconfig`, the distributions and the Linux `leleka`. Returns whether `wsl.exe` was found and
/// what the
/// look for the Linux binary found (`None` when it was not looked for).
fn print_wsl_route(home: Option<&Path>, facts: &Facts) -> (bool, Option<bool>) {
    println!("wsl2 (route A):");
    print_wslconfig(home, facts);
    let mut linux_leleka_found = None;
    let wsl = wsl_exe();
    match &wsl {
        None => println!(
            "  wsl.exe      not found (WSL is not installed: use --native, or `wsl --install -d Ubuntu`)"
        ),
        Some(wsl) => {
            println!("  wsl.exe      {}", wsl.display());
            linux_leleka_found = print_distros(wsl);
        }
    }
    if let Some(saved) = BridgeState::read(&local_app_data()) {
        println!(
            "  last up      distro {} state {} api {}",
            saved.distro, saved.state_dir, saved.api
        );
    }
    (wsl.is_some(), linux_leleka_found)
}

fn print_wslconfig(home: Option<&Path>, facts: &Facts) {
    let wslconfig = home.map(|home| home.join(".wslconfig"));
    let text = wslconfig
        .as_ref()
        .and_then(|path| std::fs::read_to_string(path).ok());
    match &text {
        Some(text) => {
            let config = parse_wslconfig(text);
            println!(
                "  .wslconfig   memory={} swap={}",
                config
                    .memory_bytes
                    .map_or("(default: half of RAM)".into(), gib),
                config.swap_bytes.map_or("(default)".into(), gib)
            );
        }
        None => println!("  .wslconfig   none (WSL2 gets half of the RAM and a small swap)"),
    }
    match wslconfig_advice(
        &parse_wslconfig(text.as_deref().unwrap_or("")),
        facts.memory.total,
        32,
    ) {
        Some(advice) => println!("  advice       {advice}"),
        None => println!("  advice       none: memory and swap are enough for the laptop profile"),
    }
}

/// The distributions and the one chosen; whether the Linux `leleka` was found in it when it is running.
fn print_distros(wsl: &Path) -> Option<bool> {
    let list = match list_distros(wsl) {
        Err(message) => {
            println!("  distros      {message}");
            return None;
        }
        Ok(list) => list,
    };
    print_distro_list(&list);
    match pick_distro(&list, std::env::var("LELEKA_WSL_DISTRO").ok().as_deref()) {
        Err(message) => {
            println!("  chosen       {message}");
            None
        }
        Ok(distro) => {
            println!("  chosen       {distro}");
            let bridge = Bridge {
                wsl: wsl.to_path_buf(),
                distro,
            };
            find_linux_leleka(&bridge, &list)
        }
    }
}

fn print_distro_list(list: &[Distro]) {
    for d in list {
        println!(
            "  distro       {}{} {} (WSL{})",
            if d.default { "* " } else { "" },
            d.name,
            d.state,
            d.version
        );
    }
}

fn find_linux_leleka(bridge: &Bridge, list: &[Distro]) -> Option<bool> {
    if !list
        .iter()
        .any(|d| d.name == bridge.distro && d.state.eq_ignore_ascii_case("running"))
    {
        println!("  linux leleka (the distribution is stopped; not started just to look)");
        return None;
    }
    match bridge.find_leleka(None) {
        Ok(path) => {
            println!("  linux leleka {path}");
            Some(true)
        }
        Err(message) => {
            println!("  linux leleka {message}");
            Some(false)
        }
    }
}

/// The programs next to `leleka.exe`; the missing ones.
fn print_native_programs(exe_dir: Option<&Path>) -> Vec<String> {
    let native_missing: Vec<String> = exe_dir
        .map(|dir| {
            crate::layout::BINARIES
                .iter()
                .filter(|b| !dir.join(b).is_file())
                .map(|b| (*b).to_owned())
                .collect()
        })
        .unwrap_or_else(|| {
            crate::layout::BINARIES
                .iter()
                .map(|b| (*b).to_owned())
                .collect()
        });
    println!(
        "  programs     {}",
        if native_missing.is_empty() {
            "all five .exe files are next to leleka.exe".to_owned()
        } else {
            format!("missing next to leleka.exe: {}", native_missing.join(", "))
        }
    );
    native_missing
}

/// The CUDA libraries the engine loads; the cuBLAS DLLs that were not found.
fn print_libraries(facts: &Facts) -> Vec<&'static str> {
    let mut cublas_missing = Vec::new();
    for (soname, dll) in crate::facts::WINDOWS_LIBRARIES {
        let found = facts.lib(soname);
        println!(
            "  {dll:<18} {}",
            found.map_or("not found".to_owned(), |p| p.display().to_string())
        );
        if found.is_none() && soname != "libcuda.so.1" {
            cublas_missing.push(dll);
        }
    }
    cublas_missing
}

/// The asset volume; what is missing in it.
fn print_volume(paths: &Paths) -> Vec<String> {
    let volume_missing = crate::doctor::volume_missing(paths);
    println!("  volume       {}", paths.dirs.assets.display());
    for line in &volume_missing {
        println!("               {line}");
    }
    if volume_missing.is_empty() {
        println!(
            "               complete{}",
            if crate::doctor::expert_profile_present(paths) {
                ""
            } else {
                " (data\\expert-profile.bin is absent or not the pinned table: `leleka up` installs it, or pass \
                --expert-profile-file; without it the VRAM expert tier is OFF)"
            }
        );
    }
    volume_missing
}

fn print_verdict(inputs: &crate::doctor::Inputs) {
    println!("verdict:");
    for finding in &crate::doctor::advise(inputs) {
        if finding.ok() {
            println!("  ok       {}", finding.what);
        } else {
            println!("  MISSING  {}", finding.what);
            if let Some(fix) = &finding.fix {
                println!("           fix: {fix}");
            }
        }
    }
}

/// The exit code: 1 when something is missing, with the command that fixes the first missing thing.
fn print_next_command(inputs: &crate::doctor::Inputs, paths: &Paths) -> i32 {
    match crate::doctor::next_command(inputs) {
        Some(command) => {
            println!("next (native route): {command}");
            1
        }
        None => {
            println!(
                "next (native route): leleka up --native --foreground --assets {}",
                paths.dirs.assets.display()
            );
            0
        }
    }
}
