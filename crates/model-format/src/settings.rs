//! The only place of this crate that reads the process environment: the operator's load switches, as typed values.

/// One of the `LELEKA_LOAD_*` variables of the bulk reader (`READ`, `THREADS`, `CHUNK_MIB`, `AHEAD_MIB`), as text.
pub(crate) fn load_variable(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `LELEKA_LOAD_READ=legacy`: keep the sequential read loop instead of the parallel bulk reader.
pub(crate) fn legacy_sequential_read() -> bool {
    std::env::var("LELEKA_LOAD_READ").as_deref() == Ok("legacy")
}

/// `LELEKA_HUGEPAGES` (`on | thp | off`), as text, when it is set to valid text.
pub(crate) fn huge_pages_text() -> Option<String> {
    std::env::var("LELEKA_HUGEPAGES").ok()
}

/// `LELEKA_BANK_THP=on`: back the expert bank with transparent huge pages when `LELEKA_HUGEPAGES` says nothing.
pub(crate) fn bank_thp_on() -> bool {
    std::env::var("LELEKA_BANK_THP").is_ok_and(|v| v == "on")
}

/// `LELEKA_KAR_IDENTITY_RECHECK=off|0|no|false`: the per-read comparison with the verified file state is off.
pub(crate) fn kar_identity_recheck_disabled() -> bool {
    std::env::var("LELEKA_KAR_IDENTITY_RECHECK")
        .as_deref()
        .map(str::trim)
        .is_ok_and(|text| matches!(text, "off" | "0" | "no" | "false"))
}
