//! Pin check for compiled PTX assets that are embedded as `concat!(include_str!("x.ptx"), "\0")`.
//! `pin` is `Some((raw length + 1 for the terminal NUL, sha256 of the raw body))`; `None` means unsealed.
//! An unsealed, wrongly sized or digest-mismatched asset is reported as absent, never loaded.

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
