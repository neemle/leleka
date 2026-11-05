//! A file or a sealed memfd read by position: the bytes stay in the file, a caller's buffer receives a range.
use super::{
    BackingKind, Region, Verification, WeightError, WeightIdentity, WeightSource, bounded,
    sha256_of,
};
use std::{borrow::Borrow, fs::File, io, ops::Range};

#[cfg(unix)]
pub(super) fn read_exact_at(file: &File, offset: u64, out: &mut [u8]) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, offset)
}

#[cfg(windows)]
pub(super) fn read_exact_at(file: &File, mut offset: u64, mut out: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !out.is_empty() {
        let count = file.seek_read(out, offset)?;
        if count == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        out = &mut out[count..];
        offset += count as u64;
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
pub(super) fn read_exact_at(_: &File, _: u64, _: &mut [u8]) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

/// A source over an open file. `F` is the file itself or a reference to one the caller keeps (a sealed memfd that
/// another owner holds is borrowed, never duplicated into the heap).
pub struct FileWeightSource<F: Borrow<File>> {
    file: F,
    identity: WeightIdentity,
}

impl<F: Borrow<File>> FileWeightSource<F> {
    /// The file with the identity the caller already established (a pinned digest, a verification result).
    pub fn new(file: F, identity: WeightIdentity) -> Self {
        Self { file, identity }
    }

    /// The file with its current length and no claim about its content.
    pub fn unverified(file: F, backing: BackingKind) -> Result<Self, WeightError> {
        let bytes = file.borrow().metadata()?.len();
        let identity = WeightIdentity {
            sha256: [0; 32],
            bytes,
            verification: Verification::Unverified,
            backing,
        };
        Ok(Self::new(file, identity))
    }

    /// The file hashed once through `scratch`, which makes its digest and `FullPass` verification a fact.
    pub fn hashed(file: F, backing: BackingKind, scratch: &mut [u8]) -> Result<Self, WeightError> {
        let mut source = Self::unverified(file, backing)?;
        source.identity.sha256 = sha256_of(&source, scratch)?;
        source.identity.verification = Verification::FullPass;
        Ok(source)
    }
}

impl<F: Borrow<File>> WeightSource for FileWeightSource<F> {
    fn identity(&self) -> WeightIdentity {
        self.identity
    }

    fn region(&self, range: Range<u64>) -> Result<Region<'_>, WeightError> {
        bounded(&range, self.identity.bytes)?;
        Ok(Region::Positional {
            file: self.file.borrow(),
            offset: range.start,
            len: range.end - range.start,
        })
    }

    fn live_len(&self) -> Result<u64, WeightError> {
        Ok(self.file.borrow().metadata()?.len())
    }
}
