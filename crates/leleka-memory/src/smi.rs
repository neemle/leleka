//! GPU telemetry through `nvidia-smi`, for hosts where NVML (`libnvidia-ml`) cannot be loaded from inside the process:
//! WSL2 (the driver lives on the Windows side and `nvidia-smi` is a shim under `/usr/lib/wsl/lib`), containers that
//! mount the device nodes but not the management library, and drivers whose library the loader does not find.
//!
//! The probe runs `nvidia-smi --query-gpu=... --format=csv,noheader,nounits -i N` at most once per [`MIN_INTERVAL`]
//! (the sampler asks once a second, a process start is cheap but not free) and kills a run that takes longer than
//! [`RUN_LIMIT`]. The parser is a pure function over the CSV text and is unit-tested on real output samples, including
//! the `[N/A]` and `[Not Supported]` placeholders.
use crate::telemetry::GpuSample;
use leleka_obs::time::{Clock, SystemClock};
use std::{
    io::Read,
    process::{Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};

/// The `--query-gpu` fields, in the order [`parse_csv`] reads them.
pub const QUERY: &str =
    "index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu,name";
/// A new process at most this often; the sample in between is the previous one.
pub const MIN_INTERVAL: Duration = Duration::from_secs(2);
/// A `nvidia-smi` that has not answered by now is killed (a wedged driver can block it for a long time).
pub const RUN_LIMIT: Duration = Duration::from_secs(5);

/// Where `nvidia-smi` is looked for besides `PATH`: the WSL2 shim and the usual package locations.
const EXTRA_LOCATIONS: [&str; 3] =
    ["/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"];

/// A field that is a number, or `None` for the placeholders `[N/A]`, `[Not Supported]`, `N/A`, `[Unknown Error]` and
/// anything else.
fn number(field: &str) -> Option<f64> {
    let field = field.trim();
    if field.is_empty() || field.starts_with('[') || field.eq_ignore_ascii_case("n/a") {
        return None;
    }
    field.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0)
}

/// Parse the CSV `nvidia-smi` printed for [`QUERY`] (`--format=csv,noheader,nounits`) and return device `index`.
///
/// Memory is the one required figure: without used and total VRAM the row is useless and the answer is `None`.
/// Utilisation, power, clock and temperature are optional (a laptop GPU often reports `[N/A]` for power).
pub fn parse_csv(text: &str, index: u32) -> Option<GpuSample> {
    for line in text.lines() {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 9 || fields[0].parse::<u32>().ok() != Some(index) {
            continue;
        }
        let used = number(fields[3])?;
        let total = number(fields[4])?;
        if total <= 0.0 || used > total * 1.01 {
            return None;
        }
        // The name is the last field and may itself contain commas on some boards: rejoin whatever is left.
        let name = fields[8..].join(", ");
        return Some(GpuSample {
            index,
            util_pct: number(fields[1]).map_or(0, |v| v.round() as u32),
            mem_util_pct: number(fields[2]).map_or(0, |v| v.round() as u32),
            vram_used_mib: used.round() as u64,
            vram_total_mib: total.round() as u64,
            power_w: number(fields[5]),
            sm_clock_mhz: number(fields[6]).map(|v| v.round() as u32),
            temp_c: number(fields[7]).map(|v| v.round() as u32),
            name: (!name.is_empty() && !name.starts_with('[')).then_some(name),
            ..Default::default()
        });
    }
    None
}

/// The first existing `nvidia-smi` in `PATH`, then in [`EXTRA_LOCATIONS`].
pub fn find_binary() -> Option<std::path::PathBuf> {
    let from_path = crate::settings::search_path().and_then(|paths| {
        std::env::split_paths(&paths).map(|dir| dir.join("nvidia-smi")).find(|candidate| candidate.is_file())
    });
    from_path.or_else(|| EXTRA_LOCATIONS.iter().map(std::path::PathBuf::from).find(|candidate| candidate.is_file()))
}

/// Start `nvidia-smi` for [`QUERY`] on device `index`, its standard output piped.
fn spawn_query(binary: &std::path::Path, index: u32) -> Option<std::process::Child> {
    Command::new(binary)
        .arg(format!("--query-gpu={QUERY}"))
        .arg("--format=csv,noheader,nounits")
        .arg("-i")
        .arg(index.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

/// Run `nvidia-smi` for [`QUERY`] on device `index` and parse the answer. `None`: the binary is missing, failed, timed
/// out or printed something unusable.
pub fn query(binary: &std::path::Path, index: u32) -> Option<GpuSample> {
    let mut child = spawn_query(binary, index)?;
    let mut stdout = child.stdout.take()?;
    let started = SystemClock.now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut text = String::new();
                stdout.by_ref().take(64 * 1024).read_to_string(&mut text).ok()?;
                return parse_csv(&text, index);
            }
            Ok(None) if started.elapsed() < RUN_LIMIT => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// A rate-limited probe for the telemetry sampler: `None` when no `nvidia-smi` exists on this host.
pub fn probe(index: u32) -> Option<Box<dyn Fn() -> Option<GpuSample> + Send + Sync>> {
    Some(probe_with(find_binary()?, index))
}

/// [`probe`] over a given binary.
pub fn probe_with(binary: std::path::PathBuf, index: u32) -> Box<dyn Fn() -> Option<GpuSample> + Send + Sync> {
    Box::new(probe_with_clock(binary, index, SystemClock))
}

/// [`probe_with`] whose rate limit is judged on `clock`.
pub fn probe_with_clock(
    binary: std::path::PathBuf,
    index: u32,
    clock: impl Clock + Send + Sync + 'static,
) -> impl Fn() -> Option<GpuSample> + Send + Sync {
    let last: Mutex<Option<(Instant, Option<GpuSample>)>> = Mutex::new(None);
    move || {
        let mut last = last.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((at, sample)) = last.as_ref()
            && clock.since(*at) < MIN_INTERVAL
        {
            return sample.clone();
        }
        let sample = query(&binary, index);
        *last = Some((clock.now(), sample.clone()));
        sample
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_desktop_board_parses_with_all_fields() {
        let text = "0, 87, 41, 30112, 32607, 478.52, 2842, 63, NVIDIA GeForce RTX 5090\n";
        let sample = parse_csv(text, 0).unwrap();
        assert_eq!((sample.util_pct, sample.mem_util_pct), (87, 41));
        assert_eq!((sample.vram_used_mib, sample.vram_total_mib), (30112, 32607));
        assert_eq!(sample.power_w, Some(478.52));
        assert_eq!((sample.sm_clock_mhz, sample.temp_c), (Some(2842), Some(63)));
        assert_eq!(sample.name.as_deref(), Some("NVIDIA GeForce RTX 5090"));
    }

    #[test]
    fn output_captured_from_real_drivers_parses() {
        // `nvidia-smi --query-gpu=<QUERY> --format=csv,noheader,nounits` on the RTX 5090 server (driver 595.99.02,
        // Linux)
        let server = parse_csv("0, 94, 21, 31606, 32607, 271.40, 2887, 58, NVIDIA GeForce RTX 5090\n", 0).unwrap();
        assert_eq!((server.util_pct, server.vram_used_mib, server.vram_total_mib), (94, 31606, 32607));
        assert_eq!((server.power_w, server.sm_clock_mhz, server.temp_c), (Some(271.4), Some(2887), Some(58)));
        // and on the RTX 3080 Laptop through the Windows driver (the path WSL2 takes)
        let laptop =
            parse_csv("0, 0, 100, 0, 16384, 32.83, 1545, 59, NVIDIA GeForce RTX 3080 Laptop GPU\n", 0).unwrap();
        assert_eq!((laptop.vram_used_mib, laptop.vram_total_mib, laptop.temp_c), (0, 16384, Some(59)));
        assert_eq!(laptop.name.as_deref(), Some("NVIDIA GeForce RTX 3080 Laptop GPU"));
    }

    #[test]
    fn placeholders_become_missing_values_not_zeros() {
        // a laptop board under WSL2: power and clock are not reported
        let text = "0, 3, 1, 1420, 16384, [N/A], [Not Supported], 47, NVIDIA GeForce RTX 3080 Laptop GPU\n";
        let sample = parse_csv(text, 0).unwrap();
        assert_eq!(sample.power_w, None);
        assert_eq!(sample.sm_clock_mhz, None);
        assert_eq!(sample.temp_c, Some(47));
        assert_eq!(sample.vram_total_mib, 16384);
    }

    #[test]
    fn the_requested_device_is_picked_from_several_rows() {
        let text = "0, 10, 5, 1000, 24576, 100.0, 1500, 40, NVIDIA GeForce RTX 3090\n1, 99, 80, 20000, 32607, 450.1, \
2900, 71, NVIDIA GeForce RTX 5090\n";
        assert_eq!(parse_csv(text, 1).unwrap().vram_used_mib, 20000);
        assert_eq!(parse_csv(text, 0).unwrap().name.as_deref(), Some("NVIDIA GeForce RTX 3090"));
        assert_eq!(parse_csv(text, 2), None);
    }

    #[test]
    fn a_row_without_memory_or_a_garbled_row_is_refused() {
        assert_eq!(parse_csv("0, 1, 1, [N/A], [N/A], 1, 1, 1, X\n", 0), None);
        assert_eq!(parse_csv("0, 1, 1, 100\n", 0), None);
        assert_eq!(parse_csv("", 0), None);
        assert_eq!(parse_csv("No devices were found\n", 0), None);
        // used larger than total is a corrupt reading, not a number to publish
        assert_eq!(parse_csv("0, 1, 1, 40000, 32607, 1, 1, 1, X\n", 0), None);
        // a failure message on the same stream
        assert_eq!(parse_csv("Failed to initialize NVML: Driver/library version mismatch\n", 0), None);
    }

    #[test]
    fn a_name_with_a_comma_is_kept_whole_and_a_placeholder_name_is_dropped() {
        let text = "0, 1, 1, 100, 200, 5, 300, 30, Odd Board, Rev B\n";
        assert_eq!(parse_csv(text, 0).unwrap().name.as_deref(), Some("Odd Board, Rev B"));
        let text = "0, 1, 1, 100, 200, 5, 300, 30, [N/A]\n";
        assert_eq!(parse_csv(text, 0).unwrap().name, None);
    }

    #[cfg(unix)]
    #[test]
    fn a_stand_in_binary_is_run_parsed_and_rate_limited() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("leleka-smi-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let counter = dir.join("calls");
        let script = dir.join("nvidia-smi");
        // appends to a file on every call so the test can count the processes started
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\necho x >> {}\necho '0, 55, 20, 2048, 8192, 75.5, 1800, 50, Test GPU'\n",
                counter.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let sample = query(&script, 0).expect("the stand-in answers");
        assert_eq!((sample.util_pct, sample.vram_used_mib), (55, 2048));
        // the sampler's probe starts one process for two asks within the interval
        let probe = probe_with(script.clone(), 0);
        assert!(probe().is_some() && probe().is_some());
        let calls = std::fs::read_to_string(&counter).unwrap().lines().count();
        assert_eq!(calls, 2, "one direct query plus one probe run");
        // a failing binary yields nothing
        let failing = dir.join("failing");
        std::fs::write(&failing, "#!/bin/sh\nexit 9\n").unwrap();
        std::fs::set_permissions(&failing, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(query(&failing, 0), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[cfg(unix)]
    #[test]
    fn the_probe_asks_again_only_after_the_clock_passes_the_interval() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("leleka-smi-clock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let counter = dir.join("calls");
        let script = dir.join("nvidia-smi");
        let body = format!(
            "#!/bin/sh
echo x >> {}
echo '0, 55, 20, 2048, 8192, 75.5, 1800, 50, Test GPU'
",
            counter.display()
        );
        std::fs::write(&script, body).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let clock = leleka_obs::time::ManualClock::new();
        let probe = probe_with_clock(script, 0, clock.clone());
        let runs = || std::fs::read_to_string(&counter).map_or(0, |text| text.lines().count());
        assert!(probe().is_some());
        clock.advance(MIN_INTERVAL - Duration::from_millis(1));
        assert!(probe().is_some());
        assert_eq!(runs(), 1, "inside the interval the last answer is reused");
        clock.advance_ms(1);
        assert!(probe().is_some());
        assert_eq!(runs(), 2, "at the interval the device is asked again");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
