//! The start-up arguments: verification flags, the fixed 14-item base, the endpoint and the engine config.

use super::{
    Failure, InheritedKarArchive, NativeBackendConfig, OperatorSources, OriginalServeMode, OriginalServeOptions,
    PathBuf, Selection, SocketAddr, operator_original_serve, operator_sources_with_inherited, parse_sha256,
    select_execution, set_archive_attested, set_verify_stamps, take_option,
};

/// The operator's whole command line, parsed and checked; nothing is started yet.
pub(super) struct Operator {
    pub(super) address: SocketAddr,
    pub(super) token: String,
    pub(super) config: NativeBackendConfig,
    pub(super) requested_mode: Option<OriginalServeMode>,
    pub(super) original_options: OriginalServeOptions,
    pub(super) selection: Selection,
}

/// The seven `--flag VALUE` pairs every start carries, in this order.
struct BaseArguments<'a> {
    address: &'a str,
    token_env: &'a str,
    shard0: &'a str,
    shard1: &'a str,
    gpu: &'a str,
    budget: &'a str,
    context: &'a str,
}

const BASE_FLAGS: [&str; 7] = [
    "--listen",
    "--token-env",
    "--shard0",
    "--shard1",
    "--gpu",
    "--gpu-budget",
    "--context-tokens",
];

/// Remove `name` from `args` and say whether it was there.
fn take_flag(args: &mut Vec<String>, name: &str) -> bool {
    let given = args.iter().any(|arg| arg == name);
    args.retain(|arg| arg != name);
    given
}

/// `--verify-only`: run the load-time source verification (shards, KAR archive) and exit; no CUDA is touched.
///
/// Also applies the verification flags of the process (`--kar-attested-by-stamp`, `--verify-stamps`) and returns
/// `--verify-only` and the digest of `--kar-sparse-extents-sha256`.
pub(super) fn take_verification_flags(
    args: &mut Vec<String>,
) -> Result<(bool, Option<[u8; 32]>), Failure> {
    let verify_only = take_flag(args, "--verify-only");
    // `--verify-stamps DIR [--verify-rehash]`: a file that already matched its pinned digest and is unchanged
    // (device, inode, size, mtime, ctime) is not hashed again; `--verify-rehash` hashes everything and renews
    // the stamps. Without `--verify-stamps` every start verifies in full.
    let verify_rehash = take_flag(args, "--verify-rehash");
    if take_flag(args, "--kar-attested-by-stamp") {
        // Only `leleka run` passes this, after matching the stamp of the archive file it copied the memfd from.
        set_archive_attested();
    }
    // `--kar-sparse-extents-sha256 HEX` (only `leleka run` passes it, `memfd_extents: ple_only`, the form of
    // rtx5090-32g): the sealed memfd holds only the byte ranges the serve path reads, and is verified against
    // the pinned digest of those ranges.
    let sparse_extents = take_option(args, "--kar-sparse-extents-sha256")?
        .map(|text| parse_sha256(&text))
        .transpose()?;
    configure_verify_stamps(args, verify_rehash)?;
    Ok((verify_only, sparse_extents))
}

fn configure_verify_stamps(args: &mut Vec<String>, rehash: bool) -> Result<(), Failure> {
    match take_option(args, "--verify-stamps")? {
        Some(directory) if directory.is_empty() => Err("invalid_verify_stamps".into()),
        Some(directory) => {
            set_verify_stamps(PathBuf::from(directory), rehash);
            Ok(())
        }
        None if rehash => Err("verify_rehash_requires_verify_stamps".into()),
        None => Ok(()),
    }
}

/// Split the 14 base items from the optional rest.
pub(super) fn split_arguments(args: &[String]) -> Result<(&[String], &[String]), Failure> {
    if args.len() >= 14 {
        Ok(args.split_at(14))
    } else {
        Err("invalid_inference_arguments".into())
    }
}

/// Parse and check the whole command line (the part after the process flags).
pub(super) fn parse_operator(
    args: &[String],
    sparse_extents: Option<[u8; 32]>,
) -> Result<Operator, Failure> {
    let (base, extra) = split_arguments(args)?;
    let (requested_mode, original_options, extra) = operator_original_serve(extra)?;
    let (selection, source_args) = select_execution(&extra)?;
    let sources = operator_sources_with_inherited(&source_args)?;
    let base = base_arguments(base)?;
    let address = listen_address(base.address)?;
    let token = runtime_credential(base.token_env)?;
    let config = native_config(&base, sources, sparse_extents)?;
    Ok(Operator {
        address,
        token,
        config,
        requested_mode,
        original_options,
        selection,
    })
}

fn flags_in_order(base: &[String]) -> bool {
    let flags = BASE_FLAGS.iter().enumerate();
    base.len() == 14
        && flags
            .into_iter()
            .all(|(index, flag)| base[2 * index] == *flag)
}

fn base_arguments(base: &[String]) -> Result<BaseArguments<'_>, Failure> {
    if !flags_in_order(base) {
        return Err("invalid_inference_arguments".into());
    }
    Ok(BaseArguments {
        address: &base[1],
        token_env: &base[3],
        shard0: &base[5],
        shard1: &base[7],
        gpu: &base[9],
        budget: &base[11],
        context: &base[13],
    })
}

fn listen_address(text: &str) -> Result<SocketAddr, Failure> {
    let address: SocketAddr = text.parse().map_err(|_| "invalid_runtime_endpoint")?;
    if !address.ip().is_loopback() {
        return Err("loopback_required".into());
    }
    Ok(address)
}

/// The runtime credential, read from the environment variable `name`.
fn runtime_credential(name: &str) -> Result<String, Failure> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err("invalid_token_environment_name".into());
    }
    let token = strata_desktop_core::env_settings::credential(name).ok_or("missing_runtime_credential")?;
    if !(32..=4096).contains(&token.len()) || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err("invalid_runtime_credential".into());
    }
    Ok(token)
}

fn native_config(
    base: &BaseArguments<'_>,
    sources: OperatorSources,
    sparse_extents: Option<[u8; 32]>,
) -> Result<NativeBackendConfig, Failure> {
    Ok(NativeBackendConfig {
        shard0: PathBuf::from(base.shard0),
        shard1: PathBuf::from(base.shard1),
        gpu_device_ordinal: base.gpu.parse().map_err(|_| "invalid_gpu_ordinal")?,
        gpu_budget_bytes: base.budget.parse().map_err(|_| "invalid_gpu_budget")?,
        context_tokens: base.context.parse().map_err(|_| "invalid_context_bound")?,
        kar_ple_source: sources.kar,
        kar_ple_inherited: inherited_archive(sources.inherited, sources.kar_file, sparse_extents)?,
        mtp_source: sources.mtp,
        // The routed-expert KAR source has no operator flag in this binary yet.
        kar_expert_source: None,
        experimental: Default::default(),
    })
}

/// The archive handed down as a descriptor or as a read-only file, if either was given.
fn inherited_archive(
    inherited: Option<(u32, PathBuf)>,
    kar_file: Option<(PathBuf, PathBuf)>,
    sparse_extents: Option<[u8; 32]>,
) -> Result<Option<InheritedKarArchive>, Failure> {
    Ok(match (inherited, kar_file) {
        (Some((fd, provenance)), None) => Some(match sparse_extents {
            Some(digest) => InheritedKarArchive::open_sparse(fd, provenance, digest)?,
            None => InheritedKarArchive::open(fd, provenance)?,
        }),
        // Low-RAM form (docs/laptop-profile.md): an ordinary read-only file instead of a 55 GB sealed memfd.
        (None, Some((file, provenance))) if sparse_extents.is_none() => {
            Some(InheritedKarArchive::open_read_only_file(&file, provenance)?)
        }
        _ if sparse_extents.is_some() => {
            return Err("kar_sparse_extents_requires_kar_archive_fd".into());
        }
        _ => None,
    })
}
