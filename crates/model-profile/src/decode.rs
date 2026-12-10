//! Decode-graph choices of one model: a profile section with a compiled default (`KernelSet::decode`).
use serde::Deserialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeSwitches {
    /// The GDN mixer, the QSA prelude and the shared expert of a verify window run on side streams beside the main
    /// stream (sm_120 cards only). `LELEKA_SM120_SIDE_MIXER`, `_SIDE_QSA` and `_SIDE_SHARED` still win either way.
    pub side_streams: bool,
    /// The hyper-connection reads of a verify window run as the chain kernels (`chain_window`: split, tiled down,
    /// up8) instead of the Original's (sm_120 cards only). `LELEKA_CHAIN` and `LELEKA_CHAIN_GR` still win either way.
    pub chain_gr: bool,
}

impl DecodeSwitches {
    /// Every switch off: what a window recorded before the section existed.
    pub const OFF: Self = Self { side_streams: false, chain_gr: false };
}
