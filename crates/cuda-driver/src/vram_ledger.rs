//! Per-call-site ledger of the device allocations made through `Context::allocate`, for the VRAM footprint audit.
//!
//! `LELEKA_VRAM_LEDGER=1` turns it on (default off: the hot path then costs one cached `bool` read). Every allocation
//! records its call site (the innermost `leleka_*` frames of a captured backtrace); every free removes it.
//! `report(label)` prints the live bytes per site that appeared or grew since the previous report, so a report after
//! each opening stage is the stage's own account. Beside the requested bytes it prints the bytes the driver is
//! estimated to reserve: on the WDDM laptop probe (`scripts/dev/alloc-granularity-probe.py`) an allocation above 1 MiB
//! is rounded up to a multiple of 2 MiB (3 MiB takes 4 MiB, 2.5 MiB takes 4 MiB) while smaller ones are packed; the
//! 5090 load ledger agrees (the 322.1 MiB token table takes 324 MiB). The estimate is the "granularity waste" column.
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const MIB: f64 = 1_048_576.0;
const GRANULE: usize = 2 << 20;
const PACKED_BELOW: usize = 1 << 20;
const TOP_SITES: usize = 24;

/// Bytes of device memory the driver is estimated to reserve for one allocation of `bytes`.
pub fn driver_bytes(bytes: usize) -> usize {
    if bytes > PACKED_BELOW { bytes.div_ceil(GRANULE) * GRANULE } else { bytes.next_multiple_of(256) }
}

#[derive(Default, Clone)]
struct Site {
    key: String,
    live: usize,
    live_n: usize,
    driver: usize,
    peak: usize,
    total_n: usize,
    reported_live: usize,
    reported_driver: usize,
    reported_n: usize,
}

/// The accounting itself, free of the process-global state so that tests can drive it.
#[derive(Default)]
pub(crate) struct Ledger {
    sites: Vec<Site>,
    by_key: HashMap<String, usize>,
    live: HashMap<u64, (usize, usize)>,
}

impl Ledger {
    pub(crate) fn alloc(&mut self, address: u64, bytes: usize, key: &str) {
        let index = match self.by_key.get(key) {
            Some(&i) => i,
            None => {
                self.sites.push(Site { key: key.to_owned(), ..Site::default() });
                self.by_key.insert(key.to_owned(), self.sites.len() - 1);
                self.sites.len() - 1
            }
        };
        let site = &mut self.sites[index];
        site.live += bytes;
        site.live_n += 1;
        site.driver += driver_bytes(bytes);
        site.total_n += 1;
        site.peak = site.peak.max(site.live);
        self.live.insert(address, (index, bytes));
    }

    pub(crate) fn free(&mut self, address: u64) {
        if let Some((index, bytes)) = self.live.remove(&address) {
            let site = &mut self.sites[index];
            site.live = site.live.saturating_sub(bytes);
            site.live_n = site.live_n.saturating_sub(1);
            site.driver = site.driver.saturating_sub(driver_bytes(bytes));
        }
    }

    pub(crate) fn live_bytes(&self) -> usize {
        self.sites.iter().map(|s| s.live).sum()
    }

    pub(crate) fn driver_estimate(&self) -> usize {
        self.sites.iter().map(|s| s.driver).sum()
    }

    /// The sites whose live bytes grew since the previous report, biggest first, as text. Marks them reported.
    pub(crate) fn report(&mut self, label: &str) -> String {
        let mut grown: Vec<usize> =
            (0..self.sites.len()).filter(|&i| self.sites[i].live != self.sites[i].reported_live).collect();
        grown.sort_by_key(|&i| std::cmp::Reverse(self.sites[i].live.abs_diff(self.sites[i].reported_live)));
        let mut text = self.report_header(label, grown.len());
        for &i in grown.iter().take(TOP_SITES) {
            text.push_str(&site_line(&self.sites[i]));
        }
        if grown.len() > TOP_SITES {
            let rest: f64 = grown[TOP_SITES..]
                .iter()
                .map(|&i| self.sites[i].live as f64 - self.sites[i].reported_live as f64)
                .sum();
            text.push_str(&format!("\n  {:+9.1} MiB req in {} more sites", rest / MIB, grown.len() - TOP_SITES));
        }
        for s in &mut self.sites {
            s.reported_live = s.live;
            s.reported_driver = s.driver;
            s.reported_n = s.live_n;
        }
        text
    }
    /// The first line of a report: the totals, the change since the last report and the number of changed sites.
    fn report_header(&self, label: &str, changed: usize) -> String {
        let live: usize = self.live_bytes();
        let driver: usize = self.driver_estimate();
        let reported_live: usize = self.sites.iter().map(|s| s.reported_live).sum();
        let reported_driver: usize = self.sites.iter().map(|s| s.reported_driver).sum();
        format!(
            "leleka-vram-ledger [{label}]: live {:.1} MiB requested / {:.1} MiB driver-estimated in {} allocations; \
             since the last report {:+.1} MiB requested / {:+.1} MiB driver-estimated (granularity waste in the delta \
             {:+.1} MiB), {} sites changed",
            live as f64 / MIB,
            driver as f64 / MIB,
            self.live.len(),
            (live as f64 - reported_live as f64) / MIB,
            (driver as f64 - reported_driver as f64) / MIB,
            ((driver as f64 - live as f64) - (reported_driver as f64 - reported_live as f64)) / MIB,
            changed
        )
    }
}
/// The report line of one changed site.
fn site_line(s: &Site) -> String {
    let d_live = s.live as f64 - s.reported_live as f64;
    let d_driver = s.driver as f64 - s.reported_driver as f64;
    let d_n = s.live_n as i64 - s.reported_n as i64;
    format!(
        "\n  {:+9.1} MiB req {:+9.1} MiB drv  waste {:+7.1}  n {:+5}  {}",
        d_live / MIB,
        d_driver / MIB,
        (d_driver - d_live) / MIB,
        d_n,
        s.key
    )
}

/// The call site of an allocation from `Backtrace` text: the innermost frames of this workspace's crates, past the
/// ledger and the allocator themselves, symbol hashes stripped. Pure, for tests.
pub(crate) fn site_key(trace: &str) -> String {
    let mut frames: Vec<String> = Vec::new();
    for line in trace.lines() {
        let Some(symbol) = workspace_symbol(line) else { continue };
        frames.push(symbol.replace("leleka_runtime::qwen_forward::", "rt::").replace("leleka_cuda_driver::", "drv::"));
        if frames.len() == 4 {
            break;
        }
    }
    if frames.is_empty() { "unknown".to_owned() } else { frames.join(" < ") }
}
/// The symbol of a numbered `Backtrace` line, hash stripped, when it belongs to this workspace and is neither the
/// ledger nor the allocator.
fn workspace_symbol(line: &str) -> Option<&str> {
    let line = line.trim_start();
    let (number, symbol) = line.split_once(':')?;
    if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let symbol = strip_hash(symbol.trim());
    if !(symbol.starts_with("leleka_") || symbol.starts_with("<leleka_")) {
        return None;
    }
    if symbol.contains("vram_ledger")
        || symbol.ends_with("Context::allocate")
        || symbol.ends_with("Context::allocate_inner")
    {
        return None;
    }
    Some(symbol)
}
/// The symbol without its `::h<16 hex digits>` hash suffix.
fn strip_hash(symbol: &str) -> &str {
    match symbol.rfind("::h") {
        Some(at) if symbol.len() - at == 19 && symbol[at + 3..].bytes().all(|b| b.is_ascii_hexdigit()) => &symbol[..at],
        _ => symbol,
    }
}

fn state() -> &'static Mutex<Ledger> {
    static STATE: OnceLock<Mutex<Ledger>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(Ledger::default()))
}

/// `LELEKA_VRAM_LEDGER=1`.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::settings::var_os("LELEKA_VRAM_LEDGER").is_some_and(|v| v == "1"))
}

pub(crate) fn note_alloc(address: u64, bytes: usize) {
    if !enabled() {
        return;
    }
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    let key = site_key(&trace);
    state().lock().unwrap_or_else(|e| e.into_inner()).alloc(address, bytes, &key);
}

pub(crate) fn note_free(address: u64) {
    if !enabled() {
        return;
    }
    state().lock().unwrap_or_else(|e| e.into_inner()).free(address);
}

/// Print the sites that changed since the last report to stderr (nothing when the ledger is off).
pub fn report(label: &str) {
    if !enabled() {
        return;
    }
    let text = state().lock().unwrap_or_else(|e| e.into_inner()).report(label);
    eprintln!("{text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: usize = 1024;
    const MB: usize = 1 << 20;

    #[test]
    fn the_driver_estimate_rounds_allocations_above_one_mib_to_two_mib_and_packs_small_ones() {
        assert_eq!(driver_bytes(4 * KIB), 4 * KIB);
        assert_eq!(driver_bytes(100), 256);
        assert_eq!(driver_bytes(MB), MB);
        assert_eq!(driver_bytes(MB + 1), 2 * MB);
        assert_eq!(driver_bytes(3 * MB), 4 * MB);
        assert_eq!(driver_bytes(5 * MB / 2), 4 * MB);
        assert_eq!(driver_bytes(4 * MB), 4 * MB);
        assert_eq!(driver_bytes(50 * MB), 50 * MB);
    }

    #[test]
    fn a_report_lists_what_grew_since_the_previous_one_and_frees_shrink_it() {
        let mut l = Ledger::default();
        l.alloc(0x1000, 3 * MB, "dense");
        l.alloc(0x2000, 3 * MB, "dense");
        l.alloc(0x3000, 100 * KIB, "aux");
        let first = l.report("stage one");
        assert!(first.contains("stage one"));
        assert!(first.contains("+6.1 MiB requested / +8.1 MiB driver-estimated"), "{first}");
        assert!(first.contains("waste    +2.0"), "two 3 MiB buffers take 4 MiB each: {first}");
        assert!(first.contains("dense") && first.contains("aux"));
        // nothing changed: no site line
        let second = l.report("stage two");
        assert!(second.contains("0 sites changed"), "{second}");
        assert_eq!(second.lines().count(), 1);
        // a free is a negative delta of its site
        l.free(0x1000);
        l.alloc(0x4000, 8 * MB, "mtp");
        let third = l.report("stage three");
        assert!(third.contains("2 sites changed"), "{third}");
        let mtp = third.lines().position(|t| t.contains("mtp")).unwrap();
        let dense = third.lines().position(|t| t.contains("dense")).unwrap();
        assert!(mtp < dense, "the bigger change is listed first: {third}");
        assert!(third.contains("-3.0 MiB req"), "{third}");
        assert_eq!(l.live_bytes(), 3 * MB + 100 * KIB + 8 * MB);
    }

    #[test]
    fn freeing_an_unknown_address_is_ignored_and_totals_track_the_estimate() {
        let mut l = Ledger::default();
        l.free(0xdead);
        l.alloc(0x1, 3 * MB, "a");
        l.alloc(0x2, 3 * MB, "a");
        assert_eq!(l.live_bytes(), 6 * MB);
        assert_eq!(l.driver_estimate(), 8 * MB);
        l.free(0x1);
        l.free(0x1);
        assert_eq!((l.live_bytes(), l.driver_estimate()), (3 * MB, 4 * MB));
    }

    #[test]
    fn the_site_key_is_the_innermost_workspace_frames_past_the_allocator() {
        let trace = concat!(
            "   0: leleka_cuda_driver::vram_ledger::note_alloc::h0123456789abcdef\n",
            "             at ./crates/cuda-driver/src/vram_ledger.rs:1\n",
            "   1: leleka_cuda_driver::Context::allocate::hfedcba9876543210\n",
            "   2: leleka_runtime::qwen_forward::dense_weight_cache::DenseWeightCache::add::h0011223344556677\n",
            "   3: leleka_runtime::qwen_forward::dense_weight_cache::DenseWeightCache::new_with_selected::",
            "{{closure}}::h8899aabbccddeeff\n",
            "   4: core::ops::function::FnOnce::call_once::h0000000000000000\n",
            "   5: leleka_runtime::qwen_forward::original_serve_stack::OriginalServeStack::open::h1111111111111111\n",
        );
        assert_eq!(
            site_key(trace),
            concat!(
                "rt::dense_weight_cache::DenseWeightCache::add < ",
                "rt::dense_weight_cache::DenseWeightCache::new_with_selected::{{closure}} < ",
                "rt::original_serve_stack::OriginalServeStack::open"
            )
        );
        assert_eq!(site_key("nothing useful"), "unknown");
    }
}
