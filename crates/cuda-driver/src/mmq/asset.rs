//! Sealed PTX assets of the MMQ kernels: each artifact is checked once for pinned length, NUL-terminated ASCII and
//! SHA-256 before use (the Original-formats pair against its own pin), plus small buffer helpers and mmq_experiment().

use super::{Context, Error, MmqExperiment, ORIGINAL_FORMATS_FIXUP_PIN, ORIGINAL_FORMATS_MUL_PIN, Result};

const EXPECTED_MUL: [u8; 32] = [
    0x5a, 0x56, 0xd8, 0xeb, 0x66, 0xf1, 0xf9, 0x8e, 0x3c, 0xb3, 0xab, 0x75, 0x18, 0x1e, 0x0f, 0x26, 0x3e, 0x4d, 0x51,
    0xc4, 0xe7, 0x1e, 0x27, 0xab, 0x2b, 0xc9, 0x9a, 0x1a, 0x3b, 0x7c, 0x01, 0xcb,
];
const EXPECTED_QUANT: [u8; 32] = [
    0xbe, 0x3b, 0x9f, 0x55, 0xff, 0x60, 0x69, 0xde, 0x50, 0x52, 0xc8, 0x3e, 0xf2, 0x2d, 0xa8, 0xfe, 0x88, 0xcd, 0x65,
    0xe3, 0xe4, 0xfb, 0x1b, 0x13, 0xa7, 0xf9, 0x3d, 0xd1, 0x4f, 0x69, 0x9c, 0x1b,
];
const EXPECTED_FIXUP: [u8; 32] = [
    0x32, 0xa0, 0xc8, 0xc5, 0x45, 0x8b, 0xce, 0x5f, 0x2e, 0x07, 0xc7, 0x95, 0x7e, 0x39, 0xaa, 0x97, 0xbe, 0xac, 0x8d,
    0x79, 0xbf, 0xad, 0x4a, 0x95, 0x4c, 0x91, 0xdc, 0xe3, 0x97, 0xa4, 0x79, 0x71,
];
const EXPECTED_ADAPTIVE: [u8; 32] = [
    0x0c, 0x7f, 0xa1, 0x08, 0x28, 0x02, 0x0b, 0x9e, 0xc8, 0x9b, 0x8b, 0x2f, 0xe5, 0x85, 0x50, 0x2c, 0x84, 0x89, 0xbe,
    0x92, 0xf1, 0xf8, 0x25, 0x18, 0x7d, 0x4c, 0x6b, 0x90, 0xf1, 0x06, 0x49, 0x48,
];
const EXPECTED_ADAPTIVE_FIXUP: [u8; 32] = [
    0xe8, 0x14, 0xd7, 0x50, 0x21, 0xa7, 0x3c, 0x38, 0x31, 0x02, 0x3d, 0x29, 0x81, 0x84, 0x72, 0x23, 0x2d, 0xb4, 0x47,
    0x29, 0x21, 0x3d, 0xf1, 0x0d, 0x60, 0xc4, 0x78, 0x63, 0xaa, 0x47, 0x72, 0x78,
];
static ASSET_MUL: &[u8] = include_bytes!("../mmq-selected.ptx");
static ASSET_QUANT: &[u8] = include_bytes!("../quantize-d4-selected.ptx");
static ASSET_FIXUP: &[u8] = include_bytes!("../mmq-fixup-selected.ptx");
static ASSET_ADAPTIVE: &[u8] = include_bytes!("../mmq-adaptive-selected.ptx");
static ASSET_ADAPTIVE_FIXUP: &[u8] = include_bytes!("../mmq-adaptive-fixup.ptx");

/// Every immutable artifact has its pinned length, is NUL-terminated ASCII and matches its pinned digest.
fn artifacts_valid() -> bool {
    [
        (ASSET_MUL, 955353, EXPECTED_MUL),
        (ASSET_QUANT, 102238, EXPECTED_QUANT),
        (ASSET_FIXUP, 183343, EXPECTED_FIXUP),
        (ASSET_ADAPTIVE, 3249626, EXPECTED_ADAPTIVE),
        (ASSET_ADAPTIVE_FIXUP, 445571, EXPECTED_ADAPTIVE_FIXUP),
    ]
    .into_iter()
    .all(|(b, len, hash)| {
        b.len() == len
            && b.last() == Some(&0)
            && b[..b.len() - 1].is_ascii()
            && !b[..b.len() - 1].contains(&0)
            && crate::qwen_ffi::sha256(&b[..b.len() - 1]) == hash
    })
}

pub(crate) fn asset(kind: u32) -> Result<&'static [u8]> {
    if matches!(kind, 5 | 6) {
        return original_formats_asset(kind);
    }
    static VERIFIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let valid = *VERIFIED.get_or_init(artifacts_valid);
    if !valid {
        return Err(Error::InvalidDriverValue("MMQ immutable artifact"));
    }
    match kind {
        0 => Ok(ASSET_MUL),
        1 => Ok(ASSET_QUANT),
        2 => Ok(ASSET_FIXUP),
        3 => Ok(ASSET_ADAPTIVE),
        4 => Ok(ASSET_ADAPTIVE_FIXUP),
        _ => Err(Error::InvalidProjectionShape),
    }
}
pub(super) fn original_formats_asset(kind: u32) -> Result<&'static [u8]> {
    let (b, pin): (&[u8], _) = match kind {
        5 => (include_bytes!("../mmq-original-formats.ptx"), ORIGINAL_FORMATS_MUL_PIN),
        6 => (include_bytes!("../mmq-original-formats-fixup.ptx"), ORIGINAL_FORMATS_FIXUP_PIN),
        _ => return Err(Error::InvalidProjectionShape),
    };
    let (len, sha) = pin.ok_or(Error::InvalidDriverValue("MMQ Original formats unsealed"))?;
    if b.len() != len
        || b.last() != Some(&0)
        || !b[..b.len() - 1].is_ascii()
        || b[..b.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&b[..b.len() - 1]) != sha
    {
        return Err(Error::InvalidDriverValue("MMQ Original formats artifact"));
    }
    Ok(b)
}
pub(super) fn bytes(size: usize) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    b.try_reserve_exact(size).map_err(|_| Error::HostAllocation)?;
    b.resize(size, 0);
    Ok(b)
}
pub(super) fn finite_f32(b: &[u8]) -> bool {
    b.as_chunks::<4>().0.iter().all(|v| f32::from_le_bytes(*v).is_finite())
}
impl Context<'_> {
    pub fn mmq_experiment(&self) -> Result<MmqExperiment<'_>> {
        MmqExperiment::new(self)
    }
}
