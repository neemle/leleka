//! A running supervisor with the fake runtime programs and an inherited sealed archive, and the request/answer helpers.

#[allow(unused_imports)]
use super::*;

pub(super) fn request(
    id: &str,
    budget_gib: Option<u64>,
    preset: Option<Preset>,
    settings: serde_json::Value,
    persist: bool,
) -> Request {
    Request {
        id: id.to_owned(),
        gpu_budget_gib: budget_gib,
        preset,
        settings: settings.as_object().cloned().unwrap_or_default(),
        persist,
    }
}

pub(super) fn ask(fixture: &Fixture, request: &Request, limit: Duration) -> Outcome {
    write_request(&fixture.dirs.paths(), request).unwrap();
    let started = Instant::now();
    loop {
        if let Some(outcome) = read_outcome(&fixture.dirs.paths(), &request.id)
            && outcome.state != State::Running
        {
            return outcome;
        }
        assert!(
            started.elapsed() < limit,
            "no answer to {}; logs:\n{}",
            request.id,
            fixture.logs()
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// A supervisor with the fake runtime programs and an inherited sealed archive, ready.
pub(super) struct Service {
    pub(super) fixture: Fixture,
    pub(super) supervisor: Child,
    pub(super) _memfd: fs::File,
    pub(super) first: serde_json::Value,
}

pub(super) fn start(name: &str) -> Service {
    let fixture = Fixture::new(name);
    fixture.install_fake_binaries(&fixture.dirs.prefix.join("bin"));
    let mut profile = Profile::builtin("rtx3080-16g").unwrap();
    profile.kar_source = KarSource::Memfd;
    let config = fixture.write_state(profile);
    let memfd = inheritable_sealed_memfd(&vec![7u8; 100_000]);
    let supervisor = start_supervisor(
        &fixture,
        &config,
        Some(std::os::fd::AsRawFd::as_raw_fd(&memfd)),
    );
    let first = fixture.wait_for("ready", Duration::from_secs(120), |s| s["phase"] == "ready");
    Service {
        fixture,
        supervisor,
        _memfd: memfd,
        first,
    }
}

impl Service {
    pub(super) fn starts(&self) -> Vec<String> {
        fs::read_to_string(self.fixture.fake_dir().join("calls.log"))
            .unwrap()
            .lines()
            .filter(|line| line.starts_with("leleka-inference "))
            .map(str::to_owned)
            .collect()
    }

    pub(super) fn stop(mut self) {
        signal(u64::from(self.supervisor.id()), "TERM");
        assert!(
            wait_exit(&mut self.supervisor, Duration::from_secs(60)).is_some_and(|s| s.success()),
            "{}",
            self.fixture.logs()
        );
    }
}
