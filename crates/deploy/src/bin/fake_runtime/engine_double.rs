//! The `leleka-inference` double: its port, its pid file and its one-shot crash and failure switches.

#[allow(unused_imports)]
use super::*;

pub(super) fn alive(address: &str) -> bool {
    address
        .parse()
        .is_ok_and(|a| TcpStream::connect_timeout(&a, Duration::from_secs(2)).is_ok())
}

pub(super) fn engine(fake: &Path, args: &[String]) {
    if args.iter().any(|a| a == "--verify-only") {
        // `--verify-only`: the load-time source verification, no listener, no model.
        if fake.join("fail-verify").exists() {
            eprintln!("fake engine: a file does not match its pinned digest");
            std::process::exit(1);
        }
        eprintln!("leleka-load-time phase=all_sources_verified seconds=0.01 total=0.01");
        return;
    }
    if fake.join("fail-engine").exists() {
        eprintln!("fake engine: failing on request");
        std::process::exit(7);
    }
    let token = std::env::var("LELEKA_RUNTIME_TOKEN").unwrap_or_default();
    if token.len() < 32 {
        eprintln!("fake engine: LELEKA_RUNTIME_TOKEN missing");
        std::process::exit(2);
    }
    if std::env::var_os("HF_TOKEN").is_some() {
        eprintln!("fake engine: HF_TOKEN leaked into the engine environment");
        std::process::exit(3);
    }
    // `fail-engine-budget` holds a `--gpu-budget` value (bytes) the engine refuses to start with: a new setting that
    // does not come up, while the previous one does.
    if let (Ok(refused), Some(budget)) = (
        fs::read_to_string(fake.join("fail-engine-budget")),
        flag(args, "--gpu-budget"),
    ) && refused.trim() == budget
    {
        eprintln!("fake engine: refusing a budget of {budget} bytes");
        std::process::exit(9);
    }
    let listen = flag(args, "--listen").unwrap_or("127.0.0.1:0").to_owned();
    if let Some(fd) = flag(args, "--kar-archive-fd") {
        // The shim must have moved the descriptor to >= 3 and the engine must find a sealed, unlinked memfd.
        let number: u32 = fd.parse().unwrap_or(0);
        let path = format!("/proc/self/fd/{number}");
        let meta = fs::metadata(&path);
        let ok = number >= 3 && meta.as_ref().is_ok_and(|m| m.is_file());
        if !ok {
            eprintln!("fake engine: descriptor {fd} is not an inherited regular file");
            std::process::exit(4);
        }
        eprintln!(
            "fake engine: kar fd {number} bytes {}",
            meta.map(|m| m.len()).unwrap_or(0)
        );
    } else if let Some(file) = flag(args, "--kar-archive-file") {
        if !Path::new(file).is_file() {
            eprintln!("fake engine: archive file {file} missing");
            std::process::exit(4);
        }
    } else {
        eprintln!("fake engine: no archive argument");
        std::process::exit(5);
    }
    let listener = TcpListener::bind(&listen).unwrap_or_else(|e| {
        eprintln!("fake engine: cannot bind {listen}: {e}");
        std::process::exit(6);
    });
    let _ = fs::remove_file(fake.join("loaded"));
    let _ = fs::write(fake.join("engine.pid"), std::process::id().to_string());
    eprintln!(
        "fake engine: listening on {listen} pid {}",
        std::process::id()
    );
    if fake.join("fail-load").exists() {
        // The real engine reports a failed load on its own stderr and stays up.
        eprintln!("leleka-load phase=OriginalStack class=BackendUnavailable");
    }
    if fake.join("crash-engine-once").exists() {
        let _ = fs::remove_file(fake.join("crash-engine-once"));
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(1500));
            eprintln!("fake engine: crashing on request");
            std::process::exit(9);
        });
    }
    for stream in listener.incoming() {
        drop(stream);
    }
}
