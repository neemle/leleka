//! The load ledger: what each startup stage really cost, measured from the kernel and the driver rather than
//! predicted. A stage is a bracket around one step of opening the stack (embedding table, dense weights, MoE arena,
//! KV, expert tier, ...): the ledger records the change of the process's `VmRSS`/`VmPin`, of system `Shmem` and
//! `MemAvailable`, and of the device (the context's accounted bytes and the driver's free VRAM). Allocations nobody
//! registered with the inventory (cuBLAS workspaces, graphs, the CUDA context) show up here.

use crate::host::{HostFacts, ProcSource};
use leleka_obs::time::{AnyClock, Clock};
use serde::Serialize;
use std::sync::Mutex;
use std::time::Instant;

/// A device reading, supplied by the runtime (the driver crate is not a dependency of this one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DeviceSample {
    /// Bytes the context's own budget accounts as allocated.
    pub accounted: u64,
    /// `cuMemGetInfo` free.
    pub free: u64,
    pub total: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HostSample {
    pub rss: u64,
    pub pinned: u64,
    pub locked: u64,
    pub swap: u64,
    pub shmem: u64,
    pub available: u64,
}

impl HostSample {
    pub fn take(src: &(impl ProcSource + ?Sized)) -> Self {
        let f = HostFacts::probe(src);
        Self {
            rss: f.status.vm_rss.unwrap_or(0),
            pinned: f.status.vm_pin.unwrap_or(0),
            locked: f.status.vm_lck.unwrap_or(0),
            swap: f.status.vm_swap.unwrap_or(0),
            shmem: f.meminfo.shmem.unwrap_or(0),
            available: f.effective_available().unwrap_or(0),
        }
    }
}

/// One measured stage. Deltas are signed: a stage may free memory.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Stage {
    pub name: String,
    pub millis: f64,
    pub rss: i64,
    pub pinned: i64,
    pub shmem: i64,
    /// Change of `MemAvailable` (negative = the stage consumed host memory).
    pub available: i64,
    /// Change of the context's accounted device bytes.
    pub device_accounted: Option<i64>,
    /// Change of used VRAM as the driver sees it (`-Δ free`): includes what the context does not account.
    pub device_driver: Option<i64>,
    pub host_after: HostSample,
    pub device_after: Option<DeviceSample>,
}

fn delta(after: u64, before: u64) -> i64 {
    i64::try_from(i128::from(after) - i128::from(before)).unwrap_or(if after > before { i64::MAX } else { i64::MIN })
}

/// A stage in progress.
pub struct OpenStage {
    name: String,
    started: Instant,
    host: HostSample,
    device: Option<DeviceSample>,
}

#[derive(Debug, Default)]
pub struct Ledger {
    stages: Mutex<Vec<Stage>>,
    clock: AnyClock,
}

impl Ledger {
    pub fn new() -> Self {
        Self::default()
    }
    /// A ledger that times its stages on `clock`.
    pub fn with_clock(clock: AnyClock) -> Self {
        Self { stages: Mutex::default(), clock }
    }
    pub fn begin(&self, name: &str, src: &(impl ProcSource + ?Sized), device: Option<DeviceSample>) -> OpenStage {
        OpenStage { name: name.to_owned(), started: self.clock.now(), host: HostSample::take(src), device }
    }
    pub fn end(&self, open: OpenStage, src: &(impl ProcSource + ?Sized), device: Option<DeviceSample>) -> Stage {
        let after = HostSample::take(src);
        let stage = Stage {
            name: open.name,
            millis: self.clock.since(open.started).as_secs_f64() * 1e3,
            rss: delta(after.rss, open.host.rss),
            pinned: delta(after.pinned, open.host.pinned),
            shmem: delta(after.shmem, open.host.shmem),
            available: delta(after.available, open.host.available),
            device_accounted: open.device.zip(device).map(|(a, b)| delta(b.accounted, a.accounted)),
            device_driver: open.device.zip(device).map(|(a, b)| delta(a.free, b.free)),
            host_after: after,
            device_after: device,
        };
        self.stages.lock().unwrap_or_else(|p| p.into_inner()).push(stage.clone());
        stage
    }
    pub fn stages(&self) -> Vec<Stage> {
        self.stages.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
    pub fn clear(&self) {
        self.stages.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
    /// Fixed-width rendering for the startup log.
    pub fn table(&self) -> String {
        let mib = |v: i64| format!("{:+.1}", v as f64 / 1_048_576.0);
        let opt = |v: Option<i64>| v.map_or("-".to_owned(), mib);
        let mut out = format!(
            "{:<34} {:>9} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11}\n",
            "stage", "ms", "rss MiB", "pinned MiB", "shmem MiB", "avail MiB", "dev acct", "dev driver"
        );
        for s in self.stages() {
            out.push_str(&format!(
                "{:<34} {:>9.0} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11}\n",
                s.name,
                s.millis,
                mib(s.rss),
                mib(s.pinned),
                mib(s.shmem),
                mib(s.available),
                opt(s.device_accounted),
                opt(s.device_driver)
            ));
        }
        out
    }
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self.stages()).unwrap_or(serde_json::Value::Null)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::FakeProc;

    fn proc(rss_kib: u64, pin_kib: u64, avail_kib: u64, shmem_kib: u64) -> FakeProc {
        FakeProc::default().with("/proc/self/status", &format!("VmRSS: {rss_kib} kB\nVmPin: {pin_kib} kB\n")).with(
            "/proc/meminfo",
            &format!("MemTotal: 100000000 kB\nMemAvailable: {avail_kib} kB\nShmem: {shmem_kib} kB\n"),
        )
    }

    #[test]
    fn a_stage_records_signed_deltas_of_host_and_device() {
        let led = Ledger::new();
        let open = led.begin(
            "expert bank",
            &proc(1000, 0, 90_000_000, 5000),
            Some(DeviceSample { accounted: 100, free: 1000, total: 2000 }),
        );
        let stage = led.end(
            open,
            &proc(51_000, 50_000, 40_000_000, 5000),
            Some(DeviceSample { accounted: 300, free: 700, total: 2000 }),
        );
        assert_eq!(stage.rss, 50_000 * 1024);
        assert_eq!(stage.pinned, 50_000 * 1024);
        assert_eq!(stage.available, -50_000_000 * 1024);
        assert_eq!(stage.shmem, 0);
        assert_eq!(stage.device_accounted, Some(200));
        assert_eq!(stage.device_driver, Some(300), "driver-seen use grows by more than the context accounts");
        assert_eq!(led.stages().len(), 1);
        assert!(led.table().contains("expert bank"));
        assert_eq!(led.to_json()[0]["name"], "expert bank");
    }

    #[test]
    fn a_stage_without_a_device_reading_has_no_device_delta() {
        let led = Ledger::new();
        let open = led.begin("tokenizer", &proc(1, 1, 1, 1), None);
        let stage = led.end(open, &proc(1, 1, 1, 1), Some(DeviceSample::default()));
        assert_eq!((stage.device_accounted, stage.device_driver), (None, None));
    }

    #[test]
    fn delta_saturates_instead_of_wrapping() {
        assert_eq!(delta(u64::MAX, 0), i64::MAX);
        assert_eq!(delta(0, u64::MAX), i64::MIN);
        assert_eq!(delta(5, 7), -2);
    }
}
