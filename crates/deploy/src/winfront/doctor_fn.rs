//! Moved out of the parent module by STRA-338: fn doctor.

#[allow(unused_imports)]
use super::*;

/// `leleka doctor [--assets DIR]`: everything this machine tells about the two routes, then what is missing and the one command
/// that fixes the first missing thing.
pub(super) async fn doctor(args: &[String]) -> i32 {
    let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let home = std::env::var_os("USERPROFILE").map(PathBuf::from);
    let mut dirs = crate::layout::Dirs::defaults(false, home.as_deref(), &var);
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
    let paths = dirs.paths();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from));
    let facts = probe(&ProbeRequest {
        binary_dir: exe_dir.clone(),
        ..ProbeRequest::default()
    });
    let gib = |bytes: u64| format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64);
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
    let wslconfig = home.as_ref().map(|home| home.join(".wslconfig"));
    let text = wslconfig
        .as_ref()
        .and_then(|path| std::fs::read_to_string(path).ok());
    println!("wsl2 (route A):");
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
    let mut linux_leleka_found = None;
    let wsl = wsl_exe();
    match &wsl {
        None => println!(
            "  wsl.exe      not found (WSL is not installed: use --native, or `wsl --install -d Ubuntu`)"
        ),
        Some(wsl) => {
            println!("  wsl.exe      {}", wsl.display());
            match list_distros(wsl) {
                Err(message) => println!("  distros      {message}"),
                Ok(list) => {
                    for d in &list {
                        println!(
                            "  distro       {}{} {} (WSL{})",
                            if d.default { "* " } else { "" },
                            d.name,
                            d.state,
                            d.version
                        );
                    }
                    match pick_distro(&list, std::env::var("LELEKA_WSL_DISTRO").ok().as_deref()) {
                        Err(message) => println!("  chosen       {message}"),
                        Ok(distro) => {
                            println!("  chosen       {distro}");
                            let bridge = Bridge {
                                wsl: wsl.clone(),
                                distro,
                            };
                            if list.iter().any(|d| {
                                d.name == bridge.distro && d.state.eq_ignore_ascii_case("running")
                            }) {
                                match bridge.find_leleka(None) {
                                    Ok(path) => {
                                        println!("  linux leleka {path}");
                                        linux_leleka_found = Some(true);
                                    }
                                    Err(message) => {
                                        println!("  linux leleka {message}");
                                        linux_leleka_found = Some(false);
                                    }
                                }
                            } else {
                                println!(
                                    "  linux leleka (the distribution is stopped; not started just to look)"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(saved) = BridgeState::read(&local_app_data()) {
        println!(
            "  last up      distro {} state {} api {}",
            saved.distro, saved.state_dir, saved.api
        );
    }
    println!("native route:");
    let native_missing: Vec<String> = exe_dir
        .as_ref()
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
    let volume_missing = crate::doctor::volume_missing(&paths);
    println!("  volume       {}", paths.dirs.assets.display());
    for line in &volume_missing {
        println!("               {line}");
    }
    if volume_missing.is_empty() {
        println!(
            "               complete{}",
            if crate::doctor::expert_profile_present(&paths) {
                ""
            } else {
                " (data\\expert-profile.bin is absent or not the pinned table: `leleka up` installs it, or pass --expert-profile-file; without it the VRAM expert tier is OFF)"
            }
        );
    }
    let inputs = crate::doctor::Inputs {
        repo: find_repo(),
        gpu_found: !facts.gpus.is_empty(),
        native_binaries_missing: native_missing,
        cublas_missing,
        volume_missing,
        assets: paths.dirs.assets.clone(),
        wsl_found: wsl.is_some(),
        linux_leleka_found,
    };
    println!("verdict:");
    for finding in &crate::doctor::advise(&inputs) {
        if finding.ok() {
            println!("  ok       {}", finding.what);
        } else {
            println!("  MISSING  {}", finding.what);
            if let Some(fix) = &finding.fix {
                println!("           fix: {fix}");
            }
        }
    }
    match crate::doctor::next_command(&inputs) {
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
