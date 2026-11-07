//! The fixture, the fake-runtime processes and the option builders that every flow test shares.

use leleka_deploy::{
    cli::{Command, Environment, UpOptions, parse},
    config::{GATEWAY_TOKEN_ENV, Ports, RUNTIME_TOKEN_ENV, RunConfig, to_file_text},
    facts::{DirFact, Gpu, Memory},
    layout::{BINARIES, Dirs, MTP_FILES},
    plan::{Context, gather},
    preflight::evaluate,
    profile::{KarSource, Profile},
};
use std::{
    collections::BTreeMap,
    fs,
    net::TcpListener,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    process::{Child, Command as Process, Stdio},
    time::{Duration, Instant},
};

pub(super) const FAKE: &str = env!("CARGO_BIN_EXE_leleka-fake-runtime");
pub(super) const LELEKA: &str = env!("CARGO_BIN_EXE_leleka");
pub(super) const KEY: &str = "fake-api-key-0123456789abcdef0123456789abcdef";

/// A port from the range below the ephemeral one (32768+), so that the source ports of the many short
/// connections the tests make cannot collide with a port a fixture reserved but has not bound yet.
pub(super) fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    static NEXT: AtomicU16 = AtomicU16::new(0);
    loop {
        let step = NEXT.fetch_add(1, Ordering::Relaxed);
        let candidate = 20_000
            + ((std::process::id() as u16)
                .wrapping_mul(31)
                .wrapping_add(step.wrapping_mul(7)))
                % 9_000;
        if TcpListener::bind(("127.0.0.1", candidate)).is_ok() {
            return candidate;
        }
    }
}

pub(super) struct Fixture {
    pub(super) root: PathBuf,
    pub(super) dirs: Dirs,
    pub(super) ports: Ports,
}

impl Fixture {
    pub(super) fn new(name: &str) -> Fixture {
        let root = std::env::temp_dir().join(format!("leleka-e2e-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let dirs = Dirs {
            prefix: root.join("prefix"),
            state: root.join("state"),
            assets: root.join("assets"),
        };
        let ports = Ports {
            api: format!("127.0.0.1:{}", free_port()),
            engine: format!("127.0.0.1:{}", free_port()),
            daemon: format!("127.0.0.1:{}", free_port()),
        };
        Fixture { root, dirs, ports }
    }

    pub(super) fn fake_dir(&self) -> PathBuf {
        self.dirs.prefix.join("fake")
    }

    /// `PREFIX/bin` with the real `leleka` and fakes for the other five (symlinks named like the programs).
    pub(super) fn install_fake_binaries(&self, bin: &Path) {
        fs::create_dir_all(bin).unwrap();
        for name in BINARIES {
            let target = if name == "leleka" { LELEKA } else { FAKE };
            let _ = fs::remove_file(bin.join(name));
            symlink(target, bin.join(name)).unwrap();
        }
    }

    pub(super) fn write_state(&self, profile: Profile) -> PathBuf {
        let paths = self.dirs.paths();
        fs::create_dir_all(paths.logs()).unwrap();
        fs::create_dir_all(paths.run_dir()).unwrap();
        fs::write(
            paths.env_file(),
            format!(
                "{RUNTIME_TOKEN_ENV}={}\n{GATEWAY_TOKEN_ENV}={}\n",
                "r".repeat(40),
                "g".repeat(40)
            ),
        )
        .unwrap();
        fs::write(paths.api_key(), KEY).unwrap();
        let mut config =
            RunConfig::new(&self.dirs, self.ports.clone(), 0, profile, BTreeMap::new());
        config.shutdown_grace_s = 2;
        // The flow tests are not about the expert tier (it has no table here): it is off on purpose, as after
        // `--no-expert-tier`.
        config.expert_tier = false;
        fs::write(paths.run_config(), to_file_text(&config)).unwrap();
        fs::write(paths.daemon_config(), to_file_text(&config.daemon_json())).unwrap();
        fs::write(paths.strata_config(), to_file_text(&config.strata_json())).unwrap();
        paths.run_config()
    }

    pub(super) fn status(&self) -> Option<serde_json::Value> {
        fs::read_to_string(self.dirs.paths().status_file())
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
    }

    pub(super) fn wait_for(
        &self,
        what: &str,
        limit: Duration,
        mut done: impl FnMut(&serde_json::Value) -> bool,
    ) -> serde_json::Value {
        let started = Instant::now();
        loop {
            if let Some(status) = self.status()
                && done(&status)
            {
                return status;
            }
            assert!(
                started.elapsed() < limit,
                "timed out waiting for {what}; status {:?}; logs:\n{}",
                self.status(),
                self.logs()
            );
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    pub(super) fn logs(&self) -> String {
        let mut out = String::new();
        if let Ok(entries) = fs::read_dir(self.dirs.paths().logs()) {
            for entry in entries.flatten() {
                out.push_str(&format!(
                    "--- {} ---\n{}\n",
                    entry.path().display(),
                    fs::read_to_string(entry.path()).unwrap_or_default()
                ));
            }
        }
        out
    }

    pub(super) fn http_status(&self, path: &str) -> u16 {
        use std::io::{Read, Write};
        let Ok(mut stream) = std::net::TcpStream::connect(&self.ports.api) else {
            return 0;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\nConnection: \
            close\r\n\r\n"
        )
        .unwrap();
        let mut text = String::new();
        let _ = stream.read_to_string(&mut text);
        text.split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

pub(super) fn signal(pid: u64, name: &str) {
    let _ = Process::new("kill")
        .arg(format!("-{name}"))
        .arg(pid.to_string())
        .status();
}

pub(super) fn pid_alive(pid: u64) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
        && fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.contains(") Z "))
}

pub(super) fn wait_exit(child: &mut Child, limit: Duration) -> Option<std::process::ExitStatus> {
    let started = Instant::now();
    while started.elapsed() < limit {
        if let Some(status) = child.try_wait().unwrap() {
            return Some(status);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    None
}

/// Make a sealed memfd that `leleka run` inherits (no close-on-exec).
pub(super) fn inheritable_sealed_memfd(bytes: &[u8]) -> fs::File {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
    use std::io::Write;
    let mut file = fs::File::from(memfd_create("test-archive", MemfdFlags::ALLOW_SEALING).unwrap());
    file.write_all(bytes).unwrap();
    fcntl_add_seals(
        &file,
        SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL,
    )
    .unwrap();
    file
}

pub(super) fn start_supervisor(fixture: &Fixture, config: &Path, kar_fd: Option<i32>) -> Child {
    start_supervisor_with_env(fixture, config, kar_fd, &[])
}

pub(super) fn start_supervisor_with_env(
    fixture: &Fixture,
    config: &Path,
    kar_fd: Option<i32>,
    env: &[(&str, &str)],
) -> Child {
    let mut command = Process::new(LELEKA);
    command.arg("run").arg("--config").arg(config);
    command.envs(env.iter().copied());
    if let Some(fd) = kar_fd {
        command.arg("--kar-fd").arg(fd.to_string());
    }
    // A token in the environment of the supervisor must not reach any child.
    command
        .env("HF_TOKEN", "hf_test_value_that_must_not_leak")
        .stdin(Stdio::null());
    let log = fs::File::create(fixture.root.join("supervisor.out")).unwrap();
    command.stdout(log.try_clone().unwrap()).stderr(log);
    command.spawn().unwrap()
}

// -----------------------------------------------------------------------------------------------------------
// the `up` flow

/// `up` options of the 3080 profile with the expert tier switched off on purpose: the flow tests must not download
/// the real table. The tier itself is covered by `up_installs_the_expert_profile_offline_and_reports_it`.
pub(super) fn up_options(
    fixture: &Fixture,
    bin_src: &Path,
    cublas: &Path,
    mtp: &Path,
    extra: &[&str],
) -> UpOptions {
    let mut all = vec!["--no-expert-tier"];
    all.extend_from_slice(extra);
    let sources = UpSources {
        bin_src,
        cublas,
        mtp,
    };
    up_options_with(fixture, sources, "rtx3080-16g", &all)
}

/// The places an `up` installs from: the binaries, the cuBLAS directory and the MTP pack.
#[derive(Clone, Copy)]
pub(super) struct UpSources<'a> {
    pub(super) bin_src: &'a Path,
    pub(super) cublas: &'a Path,
    pub(super) mtp: &'a Path,
}

pub(super) fn up_options_with(
    fixture: &Fixture,
    sources: UpSources<'_>,
    profile: &str,
    extra: &[&str],
) -> UpOptions {
    let var = |_: &str| None;
    let mut args = up_arguments(fixture, sources, profile);
    args.extend(extra.iter().map(|s| s.to_string()));
    match parse(
        &args,
        &Environment {
            root: false,
            home: Some(fixture.root.clone()),
            var: &var,
        },
    )
    .unwrap()
    {
        Command::Up(options) => options,
        _ => unreachable!(),
    }
}

/// The command line of an `up` that locates the fixture's directories, ports and sources.
fn up_arguments(fixture: &Fixture, sources: UpSources<'_>, profile: &str) -> Vec<String> {
    let port = |address: &str| address.rsplit(':').next().unwrap().to_owned();
    [
        "up".to_owned(),
        "--assets".to_owned(),
        fixture.dirs.assets.display().to_string(),
        "--state-dir".to_owned(),
        fixture.dirs.state.display().to_string(),
        "--prefix".to_owned(),
        fixture.dirs.prefix.display().to_string(),
        "--bin-src".to_owned(),
        sources.bin_src.display().to_string(),
        "--cublas-dir".to_owned(),
        sources.cublas.display().to_string(),
        "--mtp-pack".to_owned(),
        sources.mtp.display().to_string(),
        "--api-port".to_owned(),
        port(&fixture.ports.api),
        "--engine-port".to_owned(),
        port(&fixture.ports.engine),
        "--daemon-port".to_owned(),
        port(&fixture.ports.daemon),
        "--profile".to_owned(),
        profile.to_owned(),
        "--mode".to_owned(),
        "none".to_owned(),
    ]
    .to_vec()
}

/// A host that passes the preflight, whatever machine runs the test.
pub(super) fn healthy_context(opts: &UpOptions) -> Context {
    let mut ctx = gather(opts, &|_| None);
    let gpu = Gpu {
        index: 0,
        name: "NVIDIA GeForce RTX 3080 Laptop GPU".into(),
        driver: "617.42".into(),
        vram_total_mib: 16384,
        vram_free_mib: 15500,
        sm: Some(86),
    };
    set_healthy_facts(&mut ctx, gpu);
    ctx.needs.binary_has_sm86 = Some(true);
    let profile = ctx.profile.as_ref().unwrap().clone();
    ctx.report = Some(evaluate(&ctx.facts, &profile, &ctx.needs));
    assert!(
        !ctx.report.as_ref().unwrap().failed(),
        "{}",
        ctx.report.as_ref().unwrap().render()
    );
    ctx
}

fn set_healthy_facts(ctx: &mut Context, gpu: Gpu) {
    ctx.facts.os = "linux".into();
    ctx.facts.arch = "x86_64".into();
    ctx.facts.gpus = vec![gpu];
    ctx.facts.memory = Memory {
        total: 39 << 30,
        available: 37 << 30,
        swap_total: 0,
    };
    ctx.facts.proc_fd = true;
    ctx.facts.memfd_ok = true;
    ctx.facts.busy_ports.clear();
    ctx.facts.libs.insert(
        "libcuda.so.1".into(),
        Some("/usr/lib/wsl/lib/libcuda.so.1".into()),
    );
    for key in ["assets", "state", "prefix"] {
        ctx.facts.dirs.insert(
            key.into(),
            DirFact {
                path: PathBuf::from("/x"),
                free_bytes: Some(2 << 40),
                fs_type: Some("ext4".into()),
            },
        );
    }
}

pub(super) fn fake_libraries(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("libcublas.so.12"), b"x").unwrap();
    fs::write(dir.join("libcublasLt.so.12"), b"x").unwrap();
}

pub(super) fn mtp_source(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    for name in MTP_FILES {
        fs::write(dir.join(name), b"pack").unwrap();
    }
}

pub(super) fn count_calls(fixture: &Fixture, needle: &str) -> usize {
    fs::read_to_string(fixture.fake_dir().join("calls.log"))
        .unwrap_or_default()
        .matches(needle)
        .count()
}

/// Rewrite `leleka.json` with `change` applied (the fixture writes the defaults).
pub(super) fn tune(config: &Path, change: impl FnOnce(&mut serde_json::Value)) {
    let mut value: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(config).unwrap()).unwrap();
    change(&mut value);
    fs::write(config, serde_json::to_string_pretty(&value).unwrap()).unwrap();
}

pub(super) fn file_profile() -> Profile {
    let mut profile = Profile::builtin("rtx3080-16g").unwrap();
    profile.kar_source = KarSource::File;
    profile
}
