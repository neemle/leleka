//! The two sealed PTX assets of the MTP session rope and the probe that reports whether each is the pinned build.
const SESSION_NATIVE_ASSET_PIN: Option<(usize, [u8; 32])> = Some((
    10519,
    [
        133, 183, 239, 124, 165, 148, 61, 189, 113, 7, 16, 107, 48, 41, 213, 2, 123, 70, 68, 20, 141, 112, 5, 164, 125,
        239, 127, 169, 1, 163, 215, 10,
    ],
));
const SESSION_LEGACY_ASSET_PIN: Option<(usize, [u8; 32])> = Some((
    12203,
    [
        155, 186, 59, 53, 133, 12, 227, 134, 158, 50, 197, 108, 157, 230, 106, 6, 82, 105, 17, 136, 244, 199, 255, 29,
        196, 177, 238, 155, 47, 157, 13, 159,
    ],
));

fn session_native_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(
        concat!(include_str!("../../../../../mtp_original_session_native_rope.ptx"), "\0").as_bytes(),
        SESSION_NATIVE_ASSET_PIN,
    )
}

fn session_legacy_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(
        concat!(include_str!("../../../../../mtp_original_session_legacy_rope.ptx"), "\0").as_bytes(),
        SESSION_LEGACY_ASSET_PIN,
    )
}

/// Sealed-state of the two compiled MTP session assets (probe only).
pub(crate) fn session_assets_sealed() -> [(&'static str, bool); 2] {
    [("mtp_session.native", session_native_asset().is_some()), ("mtp_session.legacy", session_legacy_asset().is_some())]
}
