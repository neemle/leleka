//! Kernel-entry parameter counting for PTX text.
//!
//! The CUDA sources and the committed PTX are produced separately (the PTX is built on the Linux host with a
//! pinned toolkit). When a `.cu` entry gains parameters, the Rust launch code must not send the new arguments
//! to a stale PTX, nor silently drop them: the driver counts the parameters of the PTX it embeds and enables
//! the new ABI only when the count equals the regenerated one. This module is the pure counting half so the
//! committed assets can be checked on any machine.

/// Number of `.param` declarations of `.entry <entry>(...)`, or `None` if the entry is absent or malformed.
pub fn entry_param_count(ptx: &str, entry: &str) -> Option<usize> {
    let needle = format!(".entry {entry}(");
    let start = ptx.find(&needle)? + needle.len();
    let end = ptx[start..].find(')')? + start;
    Some(ptx[start..end].matches(".param").count())
}

/// Which argument list a PTX entry takes relative to the committed (frozen) one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiState {
    /// Exactly the frozen parameter list.
    Frozen,
    /// The frozen list followed by `extra` appended parameters (regenerated PTX).
    Extended,
    /// Anything else, or the entry is absent.
    Unknown,
}

/// Classify `entry` given its frozen parameter count and the number appended by the source change.
pub fn abi_state(ptx: &str, entry: &str, frozen: usize, extra: usize) -> AbiState {
    match entry_param_count(ptx, entry) {
        Some(n) if n == frozen => AbiState::Frozen,
        Some(n) if n == frozen + extra => AbiState::Extended,
        _ => AbiState::Unknown,
    }
}

/// The ABI of a set of entries that must all change together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetAbi {
    Frozen,
    Extended,
}

/// `entries` are `(ptx, entry, frozen parameter count)`. All frozen or all extended is a valid asset set;
/// a mix (half-regenerated assets) or any unrecognised entry is `None`.
pub fn classify_set(entries: &[(&str, &str, usize)], extra: usize) -> Option<SetAbi> {
    let mut frozen = 0;
    let mut extended = 0;
    for (ptx, entry, count) in entries {
        match abi_state(ptx, entry, *count, extra) {
            AbiState::Frozen => frozen += 1,
            AbiState::Extended => extended += 1,
            AbiState::Unknown => return None,
        }
    }
    match (frozen, extended) {
        (n, 0) if n == entries.len() => Some(SetAbi::Frozen),
        (0, n) if n == entries.len() => Some(SetAbi::Extended),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = ".visible .entry k(\n\t.param .u64 k_param_0,\n\t.param .u32 k_param_1\n)\n.maxntid 1, 1, 1\n{\n}\n";

    #[test]
    fn counts_params_of_the_named_entry_only() {
        assert_eq!(entry_param_count(SAMPLE, "k"), Some(2));
        assert_eq!(entry_param_count(SAMPLE, "kk"), None);
        assert_eq!(entry_param_count(SAMPLE, "missing"), None);
        assert_eq!(abi_state(SAMPLE, "k", 2, 5), AbiState::Frozen);
        assert_eq!(abi_state(SAMPLE, "k", 1, 1), AbiState::Extended);
        assert_eq!(abi_state(SAMPLE, "k", 4, 5), AbiState::Unknown);
    }

    #[test]
    fn a_half_regenerated_set_is_refused() {
        let old = ".entry a(\n.param .u64 p0\n)\n";
        let new = ".entry b(\n.param .u64 p0,\n.param .f32 p1\n)\n";
        assert_eq!(classify_set(&[(old, "a", 1)], 1), Some(SetAbi::Frozen));
        assert_eq!(classify_set(&[(new, "b", 1)], 1), Some(SetAbi::Extended));
        assert_eq!(classify_set(&[(old, "a", 1), (new, "b", 1)], 1), None);
        assert_eq!(classify_set(&[(old, "missing", 1)], 1), None);
        assert_eq!(classify_set(&[], 1), Some(SetAbi::Frozen));
    }

    fn committed(name: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cuda-driver/src")
            .join(name);
        std::fs::read_to_string(path).unwrap()
    }

    /// The committed PTX is the frozen ABI. After regeneration from the edited `.cu` sources, the entries
    /// listed with `extra > 0` must report `AbiState::Extended`; this test then needs its expected state
    /// updated together with the PTX (see docs/rope-and-memory-plan.md).
    #[test]
    fn committed_ptx_has_the_frozen_argument_lists() {
        for (file, entry, frozen, extra) in [
            ("qsa_prompt_indexer.ptx", "qsa_append_first", 6, 5),
            ("qsa_prompt_indexer.ptx", "qsa_append_blocks", 13, 5),
            ("qsa_prompt_indexer.ptx", "qsa_decode_append", 11, 5),
            ("qsa_prompt_postops.ptx", "qsa_rope_rows", 6, 5),
            ("qsa_decode_postops.ptx", "qsa_decode_rope", 6, 5),
            // `n_blocks` (context pages) and `n_slots` (the `--kv-resident` page count)
            ("qsa_prompt_resolver.ptx", "leleka_qsa_stream_reset", 7, 2),
            ("qsa_prompt_resolver.ptx", "leleka_qsa_resolve", 10, 1),
        ] {
            let text = committed(file);
            let state = abi_state(&text, entry, frozen, extra);
            assert!(
                state == AbiState::Extended,
                "{file}:{entry} has {:?} params, expected {frozen} or {}",
                entry_param_count(&text, entry),
                frozen + extra
            );
        }
    }
}
