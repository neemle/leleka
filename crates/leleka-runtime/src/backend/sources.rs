//! Verification of the pinned sources (shards, KAR archive, ranked profile) at load time.
use super::*;

/// What the three source verifications returned. Errors are reduced to text because the verifying threads hand
/// them over; the callers map each to the same fixed refusal as before.
pub(super) struct VerifiedSources {
    pub(super) shard0: Result<VerifiedGgufFile, String>,
    pub(super) shard1: Result<VerifiedGgufFile, String>,
    /// `None` when no inherited archive is configured.
    pub(super) kar: Option<InputResultKar>,
}

pub(super) type InputResultKar =
    Result<leleka_model_format::kar::VerifiedKarPleArtifact, InputBindingError>;

/// Verify shard 0, shard 1 and the inherited KAR archive at the same time. They are independent files; the
/// SHA-256 of each is sequential, so the wall time is the slowest one instead of their sum. Each verification
/// is the very function the sequential load used (full hash, strict index, pinned profile), and the results are
/// consumed in the original order, so every refusal is the same as before.
pub(super) fn verify_sources_parallel(
    config: &NativeBackendConfig,
    want_kar: bool,
    clock: &(impl Clock + Sync),
) -> VerifiedSources {
    let begun = clock.now();
    let result = std::thread::scope(|scope| {
        let shard1 = scope.spawn(|| {
            let started = clock.now();
            let result = VerifiedGgufFile::open(&config.shard1, SHARD1).map_err(|e| e.to_string());
            crate::load_clock::span("shard1_sha256_and_index", started);
            result
        });
        let kar = config
            .kar_ple_inherited
            .as_ref()
            .filter(|_| want_kar)
            .map(|archive| {
                scope.spawn(move || {
                    let started = clock.now();
                    let result =
                        crate::model_binding::qwen4exp_kar_ple::load_pinned_inherited_archive(
                            archive,
                        );
                    crate::load_clock::span("kar_inspect_verify", started);
                    result
                })
            });
        let started = clock.now();
        let shard0 = VerifiedGgufFile::open(&config.shard0, SHARD0).map_err(|e| e.to_string());
        crate::load_clock::span("shard0_sha256_and_index", started);
        VerifiedSources {
            shard0,
            shard1: shard1
                .join()
                .unwrap_or_else(|_| Err("verification thread failed".into())),
            kar: kar.map(|handle| handle.join().unwrap_or(Err(InputBindingError::Busy))),
        }
    });
    crate::load_clock::span("sources_verified_in_parallel_wall", begun);
    result
}

/// `leleka-inference --verify-only`: the load-time verification of the sources (both shards, the KAR archive)
/// and nothing else: no CUDA, no GPU, no model state. Prints the `leleka-load-time` lines and returns.
/// It uses exactly the functions of `serve_load`, so what it measures is what a start spends.
pub fn verify_sources_only(config: NativeBackendConfig) -> Result<(), BackendError> {
    crate::load_clock::begin();
    let sources = verify_sources_parallel(&config, true, &SystemClock);
    sources
        .shard0
        .map_err(|_| invalid("pinned shard 0 verification failed"))?;
    sources
        .shard1
        .map_err(|_| invalid("pinned shard 1 verification failed"))?;
    if let Some(kar) = sources.kar {
        kar.map_err(|_| invalid("pinned KAR archive verification failed"))?;
    }
    crate::load_clock::lap("all_sources_verified");
    Ok(())
}

/// `leleka-inference --kar-attested-by-stamp`: the parent copied the sealed archive from a file whose verification
/// stamp matched and was unchanged while it was copied; skip hashing the memfd again. Never implied.
pub fn set_archive_attested() {
    leleka_model_format::verify_stamp::set_attested_archive();
}

/// Operator switch of `leleka-inference --verify-stamps DIR [--verify-rehash]`: a file that matched its pinned
/// digest before and is unchanged (device, inode, size, mtime, ctime) is not hashed again. Set once, before Load.
pub fn set_verify_stamps(directory: PathBuf, rehash: bool) -> bool {
    leleka_model_format::verify_stamp::set_global(
        leleka_model_format::verify_stamp::VerifyStamps::new(directory, rehash),
    )
}
pub(super) fn read_ranked_expert_profile(
    source: &RankedExpertProfileSource,
) -> Result<Vec<u8>, BackendError> {
    use std::io::Read;
    if source.sha256 != RANKED_EXPERT_PROFILE_SHA {
        return Err(invalid("unrecognized ranked expert profile"));
    }
    let file = std::fs::File::open(&source.path)
        .map_err(|_| invalid("ranked expert profile unavailable"))?;
    if file
        .metadata()
        .map_err(|_| invalid("ranked expert profile unavailable"))?
        .len()
        != RANKED_EXPERT_PROFILE_BYTES as u64
    {
        return Err(invalid("ranked expert profile extent mismatch"));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(RANKED_EXPERT_PROFILE_BYTES + 1)
        .map_err(|_| exhausted("ranked expert profile metadata unavailable"))?;
    file.take((RANKED_EXPERT_PROFILE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| invalid("ranked expert profile read failed"))?;
    let mut actual_digest = String::with_capacity(64);
    for value in Sha256::digest(&bytes) {
        use std::fmt::Write;
        let _ = write!(actual_digest, "{value:02x}");
    }
    if bytes.len() != RANKED_EXPERT_PROFILE_BYTES || actual_digest != source.sha256 {
        return Err(invalid("ranked expert profile digest mismatch"));
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    {
        crate::qwen_forward::moe_weight_cache::validate_ranked_profile(&bytes)
            .map_err(|_| invalid("ranked expert profile domain mismatch"))?;
        Ok(bytes)
    }
    #[cfg(not(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    )))]
    {
        Err(unsupported(
            "optimized CUDA execution requires Linux x86_64",
        ))
    }
}
