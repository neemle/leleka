//! Kernel launch plans of the literal Verifier window (child of `original_verify`).
//!
//! A producer of the window never touches the driver directly: it computes a
//! `Vec<Launch>` (pure arithmetic over arena/weight addresses, unit tested) and
//! the window ops submit it on the capture stream. Every kernel belongs to a
//! sealed PTX asset (`AssetSpec`: the bytes, their SHA-256 pin and the exact set of
//! entries a producer may name). An asset that is not sealed/present fails closed
//! with its name; no producer substitutes other arithmetic.
use super::abi::{Arg, Command};
use crate::{Error, Result};

/// One sealed PTX module a window producer launches from.
///
/// `ptx` is the whole file INCLUDING the single terminal NUL the loader requires
/// (the SHA is over the bytes before it, exactly like `sealed_asset`). `entries`
/// are the symbol names loaded with `cuModuleGetFunction`; a `Launch` may only
/// name one of them.
pub(crate) struct AssetSpec {
    pub name: &'static str,
    pub ptx: &'static [u8],
    pub sha: [u8; 32],
    pub entries: &'static [&'static str],
    /// Static, human-readable refusal returned when the asset is not sealed.
    pub unsealed: &'static str,
}
impl std::fmt::Debug for AssetSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AssetSpec({})", self.name)
    }
}
impl AssetSpec {
    /// The PTX is acceptable for loading: one terminal NUL, no interior NUL, not marked
    /// UNSEALED and equal to its pinned digest.
    pub(crate) fn sealed(&self) -> Result<&'static [u8]> {
        let p = self.ptx;
        if p.len() < 2 || p.last() != Some(&0) || p[..p.len() - 1].contains(&0) {
            return Err(Error::InvalidDriverValue(self.unsealed));
        }
        if p.windows(8).any(|w| w == b"UNSEALED") || crate::qwen_ffi::sha256(&p[..p.len() - 1]) != self.sha {
            return Err(Error::InvalidDriverValue(self.unsealed));
        }
        Ok(p)
    }
    /// Module identity: specs of the same PTX file share one loaded module (their entry lists are
    /// unioned). A `#suffix` on the name only distinguishes specs that list different entries.
    pub(crate) fn key(&self) -> &'static str {
        self.name.split('#').next().unwrap_or(self.name)
    }
    pub(crate) fn has_entry(&self, entry: &str) -> bool {
        self.entries.contains(&entry)
    }
}

#[cfg(test)]
impl AssetSpec {
    /// A leaked copy of this spec with other bytes and/or another pin (same name, entries and refusal text), so a
    /// test can exercise the fail-closed paths on synthetic corrupted copies without touching the real PTX.
    pub(crate) fn derived(&self, ptx: &'static [u8], sha: [u8; 32]) -> &'static AssetSpec {
        Box::leak(Box::new(AssetSpec { name: self.name, ptx, sha, entries: self.entries, unsealed: self.unsealed }))
    }

    /// The real asset is sealed (pin + structure: nvcc 13.2.86, sm_120, every named entry exported, no marker)
    /// and every deviation from it is refused with the asset's own refusal text, on synthetic copies.
    /// Structure and pin only: GPU load is verified separately by the host smokes; no numerical claim.
    pub(crate) fn assert_sealed_and_fail_closed(&self) {
        use crate::sealed_ptx::test_support::*;
        let refuse = Err(Error::InvalidDriverValue(self.unsealed));
        assert_eq!(self.sealed(), Ok(self.ptx), "{}", self.name);
        assert_ne!(self.sha, [0; 32], "{}", self.name);
        assert_eq!(self.sha, crate::qwen_ffi::sha256(&self.ptx[..self.ptx.len() - 1]), "{}", self.name);
        assert_real_sm120_ptx(self.name, self.ptx, self.entries.iter().copied());
        if matches!(self.name, "original_verify_window_moe_experts.ptx" | "original_verify_window_qsa_gate.ptx") {
            assert_nvcc_13_2_86(self.name, self.ptx); // the two NEW sources are compiled only by the 2026-10-15 seal
        }
        // wrong bytes against the real pin
        for copy in [
            one_byte_corrupted(self.ptx),
            one_byte_shorter(self.ptx),
            one_byte_longer(self.ptx),
            with_embedded_nul(self.ptx),
            without_terminator(self.ptx),
        ] {
            assert_eq!(self.derived(copy, self.sha).sealed(), refuse, "{}", self.name);
        }
        // the real bytes against a wrong or zero pin
        let mut wrong = self.sha;
        wrong[31] ^= 1;
        assert_eq!(self.derived(self.ptx, wrong).sealed(), refuse, "{}", self.name);
        assert_eq!(self.derived(self.ptx, [0; 32]).sealed(), refuse, "{}", self.name);
        self.assert_marker_refused(refuse);
    }

    /// A placeholder marker is refused even when its digest matches the bytes.
    fn assert_marker_refused(&self, refuse: Result<&'static [u8]>) {
        use crate::sealed_ptx::test_support::*;
        let mut marked = b"// UNSEALED placeholder\n".to_vec();
        marked.extend_from_slice(&self.ptx[..self.ptx.len() - 1]);
        let digest = crate::qwen_ffi::sha256(&marked);
        marked.push(0);
        assert_eq!(self.derived(leak(marked), digest).sealed(), refuse, "{}", self.name);
    }
}

/// One kernel argument (the ABI `Arg` without a driver object, so plans compare in tests).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum A {
    /// Device (or mapped-device) address.
    P(u64),
    I32(i32),
    I64(i64),
    U64(u64),
    F32(f32),
    /// A by-value struct parameter, as little-endian u64 words.
    Words(Vec<u64>),
}
impl A {
    fn abi(&self) -> Arg {
        match self {
            A::P(v) => Arg::Address(*v),
            A::I32(v) => Arg::I32(*v),
            A::I64(v) => Arg::I64(*v),
            A::U64(v) => Arg::U64(*v),
            A::F32(v) => Arg::F32(*v),
            A::Words(v) => Arg::Words(v.clone().into_boxed_slice()),
        }
    }
}

/// The `<<<grid, block, shared>>>` extent of one window kernel launch: blocks per grid, threads per block and
/// dynamic shared memory bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaunchExtent {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
impl LaunchExtent {
    /// The extent of `grid` blocks of `block` threads with `shared` bytes of dynamic shared memory.
    #[inline]
    pub(crate) const fn new(grid: [u32; 3], block: [u32; 3], shared: u32) -> Self {
        Self { grid, block, shared }
    }
}

/// One `cuLaunchKernel`: `<<<grid, block, shared>>>` of `entry` in `asset`.
#[derive(Clone, Debug)]
pub(crate) struct Launch {
    pub asset: &'static AssetSpec,
    pub entry: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub args: Vec<A>,
    /// > 0: a thread-block cluster of this many CTAs along x (`cuLaunchKernelEx`, sm_90+); 0: a plain launch.
    pub cluster: u32,
}
impl PartialEq for Launch {
    fn eq(&self, o: &Self) -> bool {
        std::ptr::eq(self.asset, o.asset)
            && self.entry == o.entry
            && self.grid == o.grid
            && self.block == o.block
            && self.shared == o.shared
            && self.cluster == o.cluster
            && self.args == o.args
    }
}
impl Launch {
    /// Refuses an entry the asset does not export and degenerate geometry.
    pub(crate) fn new(
        asset: &'static AssetSpec,
        entry: &'static str,
        extent: LaunchExtent,
        args: Vec<A>,
    ) -> Result<Self> {
        let LaunchExtent { grid, block, shared } = extent;
        if !asset.has_entry(entry) || grid.contains(&0) || block.contains(&0) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { asset, entry, grid, block, shared, args, cluster: 0 })
    }
    /// The same launch as a cluster of `cluster` CTAs along x (the grid x extent must be a multiple of it).
    pub(crate) fn clustered(mut self, cluster: u32) -> Self {
        self.cluster = cluster;
        self
    }
    pub(crate) fn command(&self) -> Result<Command> {
        Command::new(self.entry, self.grid, self.block, self.shared, self.args.iter().map(A::abi).collect())
            .map(|c| c.with_cluster(self.cluster))
    }
    /// Short text used by unit tests and by diagnostics: `asset:entry <<<g,b,s>>>`.
    pub(crate) fn label(&self) -> String {
        format!("{}:{} <<<{:?},{:?},{}>>>", self.asset.name, self.entry, self.grid, self.block, self.shared)
    }
}

/// The address of a named arena span (`OriginalVerifyLayout` spans carved from one
/// allocation). The real implementation is the verifier journal; tests use a base
/// address plus the pure layout so every offset is the real one.
pub(crate) trait ArenaMap {
    fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64>;
}

/// Pure test double of `ArenaMap`: `base + layout.span(name).offset + offset`, with the same
/// bounds refusal as the real arena.
#[cfg(test)]
pub(crate) struct LayoutMap {
    pub base: u64,
    pub layout: super::layout::OriginalVerifyLayout,
}
#[cfg(test)]
impl LayoutMap {
    pub(crate) fn new(base: u64, geometry: super::OriginalVerifyGeometry) -> Self {
        Self { base, layout: super::layout::OriginalVerifyLayout::new(geometry).expect("layout") }
    }
}
#[cfg(test)]
impl ArenaMap for LayoutMap {
    fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        let s = self.layout.span(name)?;
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|n| n > s.bytes) {
            return Err(Error::InvalidSize);
        }
        Ok(self.base + (s.offset + offset) as u64)
    }
}

/// The geometry of a mode17 target at the window's maximum T = 8 (the shapes
/// `OriginalVerifyGeometry::validate` admits), shared by the plan unit tests.
#[cfg(test)]
pub(crate) fn test_geometry() -> super::OriginalVerifyGeometry {
    super::OriginalVerifyGeometry {
        max_t: 8,
        n: 2560,
        hc: 4,
        lr: 320,
        ff: 640,
        experts: 512,
        k: 10,
        channels: 10240,
        value_heads: 48,
        key_heads: 16,
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        index_heads: 4,
        index_dim: 128,
        index_block: 4,
        selection: 2051,
        max_cells: 4096,
        vocabulary: 248320,
        max_expert_blob: 1 << 20,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    static SPEC: AssetSpec =
        AssetSpec { name: "demo", ptx: b"// demo\n\0", sha: [0; 32], entries: &["a", "b"], unsealed: "demo unsealed" };

    #[test]
    fn launch_refuses_foreign_entries_and_empty_geometry() {
        assert!(Launch::new(&SPEC, "a", LaunchExtent::new([1, 1, 1], [32, 1, 1], 0), vec![]).is_ok());
        assert_eq!(
            Launch::new(&SPEC, "c", LaunchExtent::new([1, 1, 1], [32, 1, 1], 0), vec![]).unwrap_err(),
            Error::InvalidQwenShape
        );
        assert_eq!(
            Launch::new(&SPEC, "a", LaunchExtent::new([0, 1, 1], [32, 1, 1], 0), vec![]).unwrap_err(),
            Error::InvalidQwenShape
        );
        assert_eq!(
            Launch::new(&SPEC, "a", LaunchExtent::new([1, 1, 1], [32, 0, 1], 0), vec![]).unwrap_err(),
            Error::InvalidQwenShape
        );
    }

    #[test]
    fn a_pin_mismatch_fails_closed_with_the_asset_name() {
        // all-zero digest cannot match any PTX
        assert_eq!(SPEC.sealed().unwrap_err(), Error::InvalidDriverValue("demo unsealed"));
        static MARK: AssetSpec = AssetSpec {
            name: "m",
            ptx: b"UNSEALED placeholder\n\0",
            sha: [0; 32],
            entries: &[],
            unsealed: "m unsealed",
        };
        assert_eq!(MARK.sealed().unwrap_err(), Error::InvalidDriverValue("m unsealed"));
        static NONUL: AssetSpec =
            AssetSpec { name: "n", ptx: b"abc", sha: [0; 32], entries: &[], unsealed: "n unsealed" };
        assert_eq!(NONUL.sealed().unwrap_err(), Error::InvalidDriverValue("n unsealed"));
    }

    #[test]
    fn layout_map_resolves_the_real_carve_offsets_and_bounds() {
        let m = LayoutMap::new(0x1000_0000, test_geometry());
        let r = m.layout.span("R").unwrap();
        assert_eq!(m.span("R", 0, 16).unwrap(), 0x1000_0000 + r.offset as u64);
        assert_eq!(m.span("R", 64, 16).unwrap(), 0x1000_0000 + r.offset as u64 + 64);
        assert!(m.span("R", r.bytes, 4).is_err());
        assert!(m.span("nope", 0, 4).is_err());
    }

    #[test]
    fn launch_label_names_asset_entry_and_geometry() {
        let l = Launch::new(&SPEC, "b", LaunchExtent::new([2, 3, 1], [32, 4, 1], 16), vec![A::I32(1)]).unwrap();
        assert_eq!(l.label(), "demo:b <<<[2, 3, 1],[32, 4, 1],16>>>");
    }
}
