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

    /// The load-log line for the switches a card does not take from the profile (`chain_gr` is a 12.x default,
    /// `side_streams` a 12.0 one); `None` when everything the profile asks for applies.
    pub fn not_applied_note(self, major: i32, minor: i32) -> Option<String> {
        let chain_gr = self.chain_gr && major != 12;
        let side_streams = self.side_streams && (major, minor) != (12, 0);
        let names: Vec<&str> = [(chain_gr, "chain_gr"), (side_streams, "side_streams")]
            .into_iter()
            .filter_map(|(ignored, name)| ignored.then_some(name))
            .collect();
        (!names.is_empty()).then(|| {
            let names = names.join(", ");
            format!("model profile default not applied on compute capability {major}.{minor}: {names}")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_default_a_card_does_not_take_is_named_for_the_load_log() {
        let both = DecodeSwitches { side_streams: true, chain_gr: true };
        let line = both.not_applied_note(8, 6).expect("sm_86 takes neither");
        assert!(line.ends_with("8.6: chain_gr, side_streams"), "{line}");
        assert!(both.not_applied_note(12, 1).expect("12.1 takes the chain only").ends_with("12.1: side_streams"));
        assert_eq!(both.not_applied_note(12, 0), None);
        assert_eq!(DecodeSwitches::OFF.not_applied_note(8, 6), None);
    }
}
