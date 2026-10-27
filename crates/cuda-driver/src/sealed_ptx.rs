//! Pin check for compiled PTX assets that are embedded as `concat!(include_str!("x.ptx"), "\0")`.
//! `pin` is `Some((raw length + 1 for the terminal NUL, sha256 of the raw body))`; `None` means unsealed.
//! An unsealed, wrongly sized or digest-mismatched asset is reported as absent, never loaded.
//! (All checked-in assets were compiled with nvcc 13.2.86 and sealed on 2026-10-15; `None` and the
//! mismatch paths stay as the fail-closed guards and are exercised on synthetic corrupted copies.)

pub(crate) fn pinned(
    ptx: &'static [u8],
    pin: Option<(usize, [u8; 32])>,
) -> Option<&'static [u8]> {
    let (len, digest) = pin?;
    if len < 2 || ptx.len() != len || ptx.last() != Some(&0) {
        return None;
    }
    let body = &ptx[..len - 1];
    if body.contains(&0) || crate::qwen_ffi::sha256(body) != digest {
        return None;
    }
    Some(ptx)
}

#[cfg(test)]
mod tests {
    use super::pinned;

    static GOOD: &[u8] = b".version 8.7\n.target sm_120\0";

    #[test]
    fn unsealed_wrong_size_and_wrong_digest_are_absent() {
        let body = &GOOD[..GOOD.len() - 1];
        let digest = crate::qwen_ffi::sha256(body);
        assert!(pinned(GOOD, None).is_none());
        assert_eq!(pinned(GOOD, Some((GOOD.len(), digest))), Some(GOOD));
        assert!(pinned(GOOD, Some((GOOD.len() - 1, digest))).is_none());
        assert!(pinned(GOOD, Some((GOOD.len() + 1, digest))).is_none());
        let mut wrong = digest;
        wrong[0] ^= 1;
        assert!(pinned(GOOD, Some((GOOD.len(), wrong))).is_none());
        assert!(pinned(b"a\0b\0", Some((4, digest))).is_none());
    }
}

/// Test-only helpers shared by the per-asset seal tests: they build corrupted COPIES of a real PTX (the checked-in
/// file is never touched) and check the structure of the real compiled output.
#[cfg(test)]
pub(crate) mod test_support {
    /// Leak a copy so it can be handed to the `&'static [u8]` admission functions.
    pub(crate) fn leak(bytes: Vec<u8>) -> &'static [u8] {
        Box::leak(bytes.into_boxed_slice())
    }

    /// A copy whose body differs from `ptx` in exactly one byte (still ASCII, still no NUL, same length).
    pub(crate) fn one_byte_corrupted(ptx: &[u8]) -> &'static [u8] {
        let mut copy = ptx.to_vec();
        let at = copy[..copy.len() / 2 + 1]
            .iter()
            .rposition(|b| b.is_ascii_alphanumeric())
            .expect("an alphanumeric byte");
        copy[at] ^= 1;
        assert!(copy[at].is_ascii() && copy[at] != 0 && copy[at] != ptx[at]);
        assert_eq!(copy.iter().zip(ptx).filter(|(a, b)| a != b).count(), 1);
        leak(copy)
    }

    /// A copy one body byte shorter (the terminal NUL is kept).
    pub(crate) fn one_byte_shorter(ptx: &[u8]) -> &'static [u8] {
        let mut copy = ptx.to_vec();
        copy.remove(copy.len() - 2);
        leak(copy)
    }

    /// A copy one body byte longer (a space before the terminal NUL).
    pub(crate) fn one_byte_longer(ptx: &[u8]) -> &'static [u8] {
        let mut copy = ptx.to_vec();
        copy.insert(copy.len() - 1, b' ');
        leak(copy)
    }

    /// A copy with an interior NUL replacing one body byte (same length).
    pub(crate) fn with_embedded_nul(ptx: &[u8]) -> &'static [u8] {
        let mut copy = ptx.to_vec();
        let at = copy.len() / 2;
        copy[at] = 0;
        leak(copy)
    }

    /// A copy without the terminal NUL.
    pub(crate) fn without_terminator(ptx: &[u8]) -> &'static [u8] {
        leak(ptx[..ptx.len() - 1].to_vec())
    }

    /// The PTX was produced by nvcc 13.2.86 (the compiler of the 2026-10-15 seal).
    pub(crate) fn assert_nvcc_13_2_86(label: &str, ptx: &[u8]) {
        let text = std::str::from_utf8(&ptx[..ptx.len() - 1]).unwrap();
        assert!(text.contains("// Cuda compilation tools, release 13.2, V13.2.86\n"), "{label}: nvcc 13.2.86 banner");
    }

    /// The pinned PTX is real sm_120 output exporting every named entry. This is a structural check only:
    /// loading on a GPU is verified separately by the host smokes, and it makes no numerical claim.
    pub(crate) fn assert_real_sm120_ptx<'a>(label: &str, ptx: &[u8], entries: impl IntoIterator<Item = &'a str>) {
        assert_eq!(ptx.last(), Some(&0), "{label}: single terminal NUL");
        let body = &ptx[..ptx.len() - 1];
        assert!(!body.contains(&0) && body.is_ascii(), "{label}: ASCII body without interior NUL");
        let text = std::str::from_utf8(body).unwrap();
        assert!(!text.contains("UNSEALED"), "{label}: placeholder marker");
        let targets: Vec<&str> = text.lines().filter(|l| l.starts_with(".target")).collect();
        assert_eq!(targets, [".target sm_120"], "{label}: exactly one sm_120 target");
        assert!(text.lines().any(|l| l == ".address_size 64"), "{label}: 64-bit addressing");
        for entry in entries {
            assert!(text.contains(&format!(".entry {entry}(")), "{label}: entry {entry} not exported");
        }
    }
}
