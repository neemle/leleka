//! The allocation inventory: every host and device allocation class of the runtime with its size formula, when it is
//! allocated, and its current and peak bytes. Components register their classes (`set`), update them while they grow
//! (`add`/`set_bytes`) and release them; the governor renders the table once at startup and serves it as JSON.
//!
//! Two kinds of numbers live side by side and are never mixed: the *accounted* bytes a component reports for its own
//! class (an exact formula or the owner's counter), and the *measured* stage deltas of the load ledger
//! ([`crate::ledger`]), which come from the kernel (`VmRSS`, `VmPin`, `Shmem`) and the driver (`cuMemGetInfo`) and so
//! include allocations nobody registered (cuBLAS workspaces, graphs, the CUDA context itself).

use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Where the bytes live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Space {
    /// Ordinary anonymous host memory (swappable).
    HostPageable,
    /// Host memory the CUDA driver pinned (`cuMemHostAlloc`/`cuMemHostRegister`): not swappable, counted in `VmPin`.
    HostPinned,
    /// Shared memory (memfd): swappable unless locked.
    HostShmem,
    /// A file mapping (the OS file cache holds the pages; reclaimable).
    HostMapped,
    /// Device memory (VRAM).
    Device,
}

impl Space {
    pub fn is_host(self) -> bool {
        self != Space::Device
    }
    pub fn label(self) -> &'static str {
        match self {
            Space::HostPageable => "host pageable",
            Space::HostPinned => "host pinned",
            Space::HostShmem => "host shmem",
            Space::HostMapped => "host file-mapped",
            Space::Device => "device",
        }
    }
}

/// When the class is allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum When {
    /// Once, before the first request (fixed footprint).
    Startup,
    /// On first use, then kept (graphs, workspaces).
    Lazy,
    /// Grows and shrinks with traffic under a budget (caches).
    Elastic,
    /// Allocated and freed within one request.
    PerRequest,
}

impl When {
    pub fn label(self) -> &'static str {
        match self {
            When::Startup => "startup",
            When::Lazy => "lazy",
            When::Elastic => "elastic",
            When::PerRequest => "per request",
        }
    }
}

/// One allocation class.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Entry {
    pub component: String,
    pub class: String,
    pub space: Space,
    pub when: When,
    /// Current accounted bytes.
    pub bytes: u64,
    /// Highest accounted bytes seen.
    pub peak: u64,
    /// What the planner expected before the allocation (None = not predicted).
    pub expected: Option<u64>,
    /// The size formula in words and numbers.
    pub formula: String,
    /// Whether the pages can be swapped out (false for pinned, locked).
    pub swappable: bool,
}

impl Entry {
    pub fn new(component: &str, class: &str, space: Space, when: When, formula: &str) -> Self {
        Self {
            component: component.to_owned(),
            class: class.to_owned(),
            space,
            when,
            bytes: 0,
            peak: 0,
            expected: None,
            formula: formula.to_owned(),
            swappable: matches!(space, Space::HostPageable | Space::HostShmem | Space::HostMapped),
        }
    }
    pub fn bytes(mut self, bytes: u64) -> Self {
        self.bytes = bytes;
        self.peak = bytes;
        self
    }
    pub fn expected(mut self, bytes: u64) -> Self {
        self.expected = Some(bytes);
        self
    }
    pub fn swappable(mut self, swappable: bool) -> Self {
        self.swappable = swappable;
        self
    }
    pub fn id(&self) -> String {
        format!("{}.{}", self.component, self.class)
    }
}

/// The registry. `Inventory::global()` is the process-wide one; tests make their own.
#[derive(Debug, Default)]
pub struct Inventory {
    entries: Mutex<BTreeMap<String, Entry>>,
}

impl Inventory {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn global() -> &'static Inventory {
        static GLOBAL: OnceLock<Inventory> = OnceLock::new();
        GLOBAL.get_or_init(Inventory::new)
    }
    fn lock(&self) -> MutexGuard<'_, BTreeMap<String, Entry>> {
        // A panic while holding the lock cannot leave a half-written entry (each update is one assignment).
        self.entries.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
    /// Insert or replace a class (keeping the peak of the previous registration).
    pub fn set(&self, mut entry: Entry) {
        let id = entry.id();
        let mut map = self.lock();
        if let Some(old) = map.get(&id) {
            entry.peak = entry.peak.max(old.peak);
            if entry.expected.is_none() {
                entry.expected = old.expected;
            }
        }
        entry.peak = entry.peak.max(entry.bytes);
        map.insert(id, entry);
    }
    /// Update the accounted bytes of a registered class; an unknown id is ignored (a component that did not register
    /// must not be able to fabricate a row).
    pub fn set_bytes(&self, id: &str, bytes: u64) {
        if let Some(e) = self.lock().get_mut(id) {
            e.bytes = bytes;
            e.peak = e.peak.max(bytes);
        }
    }
    /// Grow (or shrink, with `sub`) a registered class.
    pub fn add(&self, id: &str, bytes: u64) {
        if let Some(e) = self.lock().get_mut(id) {
            e.bytes = e.bytes.saturating_add(bytes);
            e.peak = e.peak.max(e.bytes);
        }
    }
    pub fn sub(&self, id: &str, bytes: u64) {
        if let Some(e) = self.lock().get_mut(id) {
            e.bytes = e.bytes.saturating_sub(bytes);
        }
    }
    /// The class is gone (bytes 0, row kept so the peak stays visible).
    pub fn release(&self, id: &str) {
        self.set_bytes(id, 0);
    }
    pub fn get(&self, id: &str) -> Option<Entry> {
        self.lock().get(id).cloned()
    }
    pub fn entries(&self) -> Vec<Entry> {
        self.lock().values().cloned().collect()
    }
    pub fn clear(&self) {
        self.lock().clear();
    }
    /// Current accounted bytes per space.
    pub fn totals(&self) -> BTreeMap<Space, u64> {
        let mut totals = BTreeMap::new();
        for e in self.lock().values() {
            *totals.entry(e.space).or_insert(0u64) += e.bytes;
        }
        totals
    }
    /// Host RAM the classes account for: everything except file-backed mappings (the OS file cache holds those and gives them back).
    pub fn total_host(&self) -> u64 {
        self.lock().values().filter(|e| e.space.is_host() && e.space != Space::HostMapped).map(|e| e.bytes).sum()
    }
    /// Bytes mapped from files (page cache, reclaimable).
    pub fn total_mapped(&self) -> u64 {
        self.lock().values().filter(|e| e.space == Space::HostMapped).map(|e| e.bytes).sum()
    }
    pub fn total_device(&self) -> u64 {
        self.lock().values().filter(|e| !e.space.is_host()).map(|e| e.bytes).sum()
    }
    pub fn to_json(&self) -> serde_json::Value {
        let entries = self.entries();
        let totals = self.totals();
        serde_json::json!({
            "entries": entries,
            "totals": totals.iter().map(|(k, v)| (k.label().to_owned(), *v)).collect::<BTreeMap<_, _>>(),
            "host_bytes": self.total_host(),
            "mapped_bytes": self.total_mapped(),
            "device_bytes": self.total_device(),
        })
    }
    /// The startup table: one row per class, grouped by space, fixed-width.
    pub fn table(&self) -> String {
        let mut rows = self.entries();
        rows.sort_by(|a, b| {
            (a.space, a.when, a.component.as_str(), a.class.as_str()).cmp(&(
                b.space,
                b.when,
                b.component.as_str(),
                b.class.as_str(),
            ))
        });
        let mut out = String::new();
        out.push_str(&format!(
            "{:<15} {:<11} {:<34} {:>11} {:>11} {:>11} {:>5}  {}\n",
            "space", "when", "component.class", "MiB", "peak MiB", "planned", "swap", "size formula"
        ));
        let mib = |b: u64| format!("{:.1}", b as f64 / 1_048_576.0);
        for e in &rows {
            out.push_str(&format!(
                "{:<15} {:<11} {:<34} {:>11} {:>11} {:>11} {:>5}  {}\n",
                e.space.label(),
                e.when.label(),
                e.id(),
                mib(e.bytes),
                mib(e.peak),
                e.expected.map_or("-".to_owned(), mib),
                if e.swappable { "yes" } else { "no" },
                e.formula
            ));
        }
        out.push_str(&format!(
            "{:<15} {:<11} {:<34} {:>11}\n{:<15} {:<11} {:<34} {:>11}\n{:<15} {:<11} {:<34} {:>11}\n",
            "total",
            "",
            "host RAM (accounted)",
            mib(self.total_host()),
            "total",
            "",
            "file-mapped (page cache)",
            mib(self.total_mapped()),
            "total",
            "",
            "device (accounted)",
            mib(self.total_device())
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv() -> Entry {
        Entry::new("kv", "host_pinned", Space::HostPinned, When::Startup, "12 layers x cells x 1056 B")
            .bytes(3_321_901_056)
    }

    #[test]
    fn classes_are_registered_updated_and_keep_their_peak() {
        let inv = Inventory::new();
        inv.set(kv());
        inv.set(Entry::new("prefix", "store", Space::HostPageable, When::Elastic, "blocks + states").expected(8 << 30));
        inv.add("prefix.store", 100);
        inv.add("prefix.store", 50);
        inv.sub("prefix.store", 120);
        let e = inv.get("prefix.store").unwrap();
        assert_eq!((e.bytes, e.peak, e.expected), (30, 150, Some(8 << 30)));
        inv.release("prefix.store");
        assert_eq!(inv.get("prefix.store").unwrap().peak, 150, "the peak survives a release");
        assert_eq!(inv.total_host(), 3_321_901_056);
        assert_eq!(inv.total_device(), 0);
    }

    #[test]
    fn unknown_ids_cannot_fabricate_rows() {
        let inv = Inventory::new();
        inv.add("ghost.row", 5);
        inv.set_bytes("ghost.row", 5);
        inv.sub("ghost.row", 1);
        assert!(inv.entries().is_empty());
    }

    #[test]
    fn re_registering_a_class_keeps_the_peak_and_the_prediction() {
        let inv = Inventory::new();
        inv.set(Entry::new("a", "b", Space::Device, When::Lazy, "f").expected(10).bytes(500));
        inv.set(Entry::new("a", "b", Space::Device, When::Lazy, "f").bytes(20));
        let e = inv.get("a.b").unwrap();
        assert_eq!((e.bytes, e.peak, e.expected), (20, 500, Some(10)));
    }

    #[test]
    fn pinned_and_locked_classes_are_not_swappable_by_default() {
        assert!(!kv().swappable);
        assert!(Entry::new("c", "d", Space::HostShmem, When::Startup, "").swappable);
        assert!(!Entry::new("c", "d", Space::HostShmem, When::Startup, "").swappable(false).swappable);
    }

    #[test]
    fn table_and_json_carry_every_class_and_the_totals() {
        let inv = Inventory::new();
        inv.set(kv());
        inv.set(Entry::new("vram", "kv_resident", Space::Device, When::Startup, "slots x 4244 B").bytes(1 << 30));
        let t = inv.table();
        assert!(
            t.contains("kv.host_pinned") && t.contains("vram.kv_resident") && t.contains("host RAM (accounted)"),
            "{t}"
        );
        let j = inv.to_json();
        assert_eq!(j["device_bytes"], 1u64 << 30);
        assert_eq!(j["entries"].as_array().unwrap().len(), 2);
        assert_eq!(j["entries"][0]["space"], "host_pinned");
    }
}
