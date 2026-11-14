//! Retained actual admitted file, not a caller pointer or an immutable-file claim.
use super::{
    BTreeMap, BufRead, BufReader, Digest, Error, File, HashSet, Path, Read, Result, Seek, SeekFrom, Sha256,
    VerifiedGgufFile,
};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
pub struct ExpertFileOwner {
    file: File,
    indexed_bytes: u64,
    digest: [u8; 32],
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}
impl ExpertFileOwner {
    pub fn file(&self) -> &File {
        &self.file
    }
    pub fn indexed_bytes(&self) -> u64 {
        self.indexed_bytes
    }
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    pub fn validate_current(&self) -> Result<()> {
        let metadata = self.file.metadata()?;
        if !metadata.is_file() || metadata.len() != self.indexed_bytes {
            return Err("expert file changed extent".into());
        }
        #[cfg(unix)]
        if metadata.dev() != self.dev || metadata.ino() != self.ino {
            return Err("expert file changed owner".into());
        }
        Ok(())
    }
}
impl VerifiedGgufFile {
    pub(crate) fn expert_file_owner(&self) -> Result<ExpertFileOwner> {
        self.check_size()?;
        let metadata = self.file.metadata()?;
        if !metadata.is_file() {
            return Err("expert source not regular".into());
        }
        let file = self.file.try_clone()?; // same opened file description, not path reopen
        let owner = ExpertFileOwner {
            file,
            indexed_bytes: self.index.summary.file_size,
            digest: self.artifact_sha256,
            #[cfg(unix)]
            dev: metadata.dev(),
            #[cfg(unix)]
            ino: metadata.ino(),
        };
        owner.validate_current()?;
        Ok(owner)
    }
}
