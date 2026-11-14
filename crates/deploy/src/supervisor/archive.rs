//! The sealed archive the engine inherits: opened from a descriptor, copied into a memfd, or absent.

use super::{
    Clock, ARCHIVE_BYTES, Child, Failure, File, FileIdentity, Flow, Instant, KarSource, MemfdExtents, Path, Phase,
    ServiceSupervisor, archive_sha256, fail, sealed,
};

type SealedCopy = Result<
    (
        File,
        Option<FileIdentity>,
        leleka_model_format::bulk_read::Report,
    ),
    String,
>;

/// What the archive file looked like before the copy: its identity and whether a stamp vouches for it.
struct SourceState {
    before: Option<FileIdentity>,
    stamped: bool,
}

impl ServiceSupervisor {
    /// Stage 1 of `drive`: the archive descriptor (`None` when the profile reads the PLE rows from the GGUF shard).
    pub(super) async fn prepare_archive(
        &mut self,
        kar_fd: Option<u32>,
    ) -> Result<Option<File>, Flow> {
        match (kar_fd, self.config.profile.kar_source) {
            (Some(fd), KarSource::None) => fail(
                2,
                format!(
                    "descriptor {fd} was inherited but profile {} has kar_source none (no archive is used)",
                    self.config.profile.name
                ),
            ),
            (None, KarSource::None) => {
                self.log.line(concat!(
                    "kar_source none: no KAR archive; the PLE rows are read from the GGUF ",
                    "shard (qwen4exp-native-mtp-v1)"
                ));
                Ok(None)
            }
            (Some(fd), _) => self.open_inherited_archive(fd).map(Some),
            (None, KarSource::Memfd) => self.seal_archive().await.map(Some),
            (None, KarSource::File) => Ok(None),
        }
    }

    fn open_inherited_archive(&mut self, fd: u32) -> Result<File, Flow> {
        self.log.line(&format!(
            "using the sealed archive descriptor {fd} inherited from the parent"
        ));
        self.archive_sparse_pin = self.sparse_pin()?;
        self.check_single_copy(fd)?;
        sealed::open_inherited(fd).map_err(|message| Flow::Fatal(Failure { code: 2, message }))
    }

    /// A `ple_only` profile must not be handed a memfd that holds the whole archive (a second copy in shmem).
    fn check_single_copy(&self, fd: u32) -> Result<(), Flow> {
        let allocated = sealed::inherited_archive_allocated_bytes(fd)
            .map_err(|message| Flow::Fatal(Failure { code: 2, message }))?;
        let allow_full_copy =
            crate::env_settings::operator_var(sealed::ALLOW_FULL_MEMFD_ENV).as_deref() == Some("1");
        let form = self.config.profile.memfd_extents;
        sealed::single_copy_verdict(form, allocated, allow_full_copy)
            .or_else(|message| fail(2, message))?;
        if allow_full_copy && form == MemfdExtents::PleOnly {
            self.log.line(&format!(
                "{} is set: the inherited memfd may hold the whole archive ({:.1} GiB allocated)",
                sealed::ALLOW_FULL_MEMFD_ENV,
                allocated as f64 / 1073741824.0
            ));
        }
        Ok(())
    }

    async fn seal_archive(&mut self) -> Result<File, Flow> {
        let kar = self.paths.kar();
        // `memfd_extents: ple_only`: only the byte ranges the serve path reads (about 16 GB of 55) go into the memfd.
        let sparse = self.sparse_pin()?;
        let extents = match sparse {
            Some(_) => Some(Self::serve_extents(&kar)?),
            None => None,
        };
        self.announce_sealing(&kar, extents.as_deref());
        let started = self.clock.now();
        let mut preverify = self.spawn_shard_preverify();
        let source = self.source_state(&kar);
        let sealed = self.copy_archive(&kar, extents.as_deref());
        self.await_preverify(preverify.as_mut()).await?;
        self.accept_sealed(sealed, sparse, &source, started)
    }

    fn announce_sparse_sealing(&mut self, kar: &Path, list: &[leleka_model_format::kar::Extent]) {
        self.set_phase(
            Phase::Sealing,
            "copying the archive extents the serve path reads into a sealed memfd",
        );
        self.log.line(&format!(
            concat!(
                "sealing {} extents ({:.2} GiB of {:.2} GiB) of {} into RAM; the rest ",
                "of the memfd is a hole (once per service life)"
            ),
            list.len(),
            leleka_model_format::kar::extents_bytes(list) as f64 / 1073741824.0,
            ARCHIVE_BYTES as f64 / 1073741824.0,
            kar.display()
        ));
    }

    fn announce_sealing(
        &mut self,
        kar: &Path,
        extents: Option<&[leleka_model_format::kar::Extent]>,
    ) {
        match extents {
            Some(list) => self.announce_sparse_sealing(kar, list),
            None => {
                self.set_phase(Phase::Sealing, "copying the archive into a sealed memfd");
                self.log.line(&format!(
                    "sealing {} into RAM (once per service life)",
                    kar.display()
                ));
            }
        }
    }

    /// A stamp of the archive file (written after a start whose engine hashed the copy) lets the engine
    /// skip the hash of the memfd; it applies only if the file is still in the stamped state before
    /// AND after the copy.
    fn source_state(&self, kar: &Path) -> SourceState {
        let before = std::fs::File::open(kar)
            .and_then(|f| f.metadata())
            .ok()
            .and_then(|m| FileIdentity::of(&m));
        let stamped = self.config.verify_stamps
            && before.is_some_and(|id| self.stamps.trusts("kar-source", &archive_sha256(), &id));
        SourceState { before, stamped }
    }

    fn copy_archive(
        &self,
        kar: &Path,
        extents: Option<&[leleka_model_format::kar::Extent]>,
    ) -> SealedCopy {
        let log = &self.log;
        let mut progress = |done: u64, total: u64| {
            log.line(&format!(
                "sealing archive: {:.1} of {:.1} GiB",
                done as f64 / 1073741824.0,
                total as f64 / 1073741824.0
            ));
        };
        match extents {
            Some(list) => {
                sealed::seal_extents_report(kar, Some(ARCHIVE_BYTES), list, &mut progress)
            }
            None => sealed::seal_file_report(kar, Some(ARCHIVE_BYTES), &mut progress),
        }
    }

    async fn await_preverify(&self, preverify: Option<&mut Child>) -> Result<(), Flow> {
        let Some(child) = preverify else {
            return Ok(());
        };
        let waited = self.clock.now();
        match child.wait().await {
            Ok(status) if status.success() => {
                self.log.line(&format!(
                    "shards verified ({:.1}s after the copy ended)",
                    waited.elapsed().as_secs_f32()
                ));
                Ok(())
            }
            Ok(status) => fail(
                1,
                format!(
                    "a shard does not match its pinned digest ({status}); see {}",
                    self.paths.logs().join("preverify.log").display()
                ),
            ),
            Err(error) => fail(1, format!("shard verification did not finish: {error}")),
        }
    }

    fn accept_sealed(
        &mut self,
        sealed: SealedCopy,
        sparse: Option<[u8; 32]>,
        source: &SourceState,
        started: Instant,
    ) -> Result<File, Flow> {
        let (file, identity, read) = match sealed {
            Ok(copy) => copy,
            Err(message) => return fail(1, format!("cannot seal the archive: {message}")),
        };
        self.log.line(&format!(
            "sealed memfd ready in {:.1}s (read: {} blocks, {:.0} MB/s)",
            started.elapsed().as_secs_f32(),
            read.strategy.as_str(),
            read.mb_per_s()
        ));
        self.record_source_state(sparse, identity, source);
        if self.archive_attested {
            self.log.line(concat!(
                "the archive file matches its verification stamp: ",
                "the engine will not hash the copy again"
            ));
        }
        Ok(file)
    }

    fn record_source_state(
        &mut self,
        sparse: Option<[u8; 32]>,
        identity: Option<FileIdentity>,
        source: &SourceState,
    ) {
        if sparse.is_some() {
            // A sparse copy says nothing about the archive file as a whole: no identity, no stamp, no attestation.
            self.archive_sparse_pin = sparse;
            self.source_identity = None;
            self.archive_attested = false;
        } else {
            self.source_identity = identity;
            self.archive_attested = source.stamped && identity == source.before;
        }
    }
}
