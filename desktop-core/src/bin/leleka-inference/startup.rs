//! The start-up arguments: verification flags, the fixed 14-item base, the endpoint and the engine config.

use super::{
    Failure, InheritedKarArchive, NativeBackendConfig, OperatorSources, OriginalServeMode, OriginalServeOptions,
    PathBuf, Selection, SocketAddr, VerifyPolicy, VerifyStamps, operator_original_serve,
    operator_sources_with_inherited, parse_sha256, select_execution, take_option,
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

const BASE_FLAGS: [&str; 7] =
    ["--listen", "--token-env", "--shard0", "--shard1", "--gpu", "--gpu-budget", "--context-tokens"];

/// Remove `name` from `args` and say whether it was there.
fn take_flag(args: &mut Vec<String>, name: &str) -> bool {
    let given = args.iter().any(|arg| arg == name);
    args.retain(|arg| arg != name);
    given
}

/// What the verification flags of the command line decided.
pub(super) struct VerificationFlags {
    /// `--verify-only`: run the load-time source verification (shards, KAR archive) and exit; no CUDA is touched.
    pub(super) verify_only: bool,
    /// `--kar-sparse-extents-sha256`: the digest of the extents a sparse sealed memfd holds.
    pub(super) sparse_extents: Option<[u8; 32]>,
    /// `--verify-stamps`, `--verify-rehash` and `--kar-attested-by-stamp`: what vouches for a pinned file at Load.
    pub(super) policy: VerifyPolicy,
}

/// Take the verification flags (`--verify-only`, `--kar-attested-by-stamp`, `--verify-stamps`, `--verify-rehash`,
/// `--kar-sparse-extents-sha256`) off the command line.
pub(super) fn take_verification_flags(args: &mut Vec<String>) -> Result<VerificationFlags, Failure> {
    let verify_only = take_flag(args, "--verify-only");
    // `--verify-stamps DIR [--verify-rehash]`: a file that already matched its pinned digest and is unchanged
    // (device, inode, size, mtime, ctime) is not hashed again; `--verify-rehash` hashes everything and renews
    // the stamps. Without `--verify-stamps` every start verifies in full.
    let verify_rehash = take_flag(args, "--verify-rehash");
    // Only `leleka run` passes `--kar-attested-by-stamp`, after matching the stamp of the archive file it copied the
    // memfd from.
    let archive_attested = take_flag(args, "--kar-attested-by-stamp");
    // `--kar-sparse-extents-sha256 HEX` (only `leleka run` passes it, `memfd_extents: ple_only`, the form of
    // rtx5090-32g): the sealed memfd holds only the byte ranges the serve path reads, and is verified against
    // the pinned digest of those ranges.
    let sparse_extents =
        take_option(args, "--kar-sparse-extents-sha256")?.map(|text| parse_sha256(&text)).transpose()?;
    let stamps = verify_stamps(args, verify_rehash)?;
    Ok(VerificationFlags { verify_only, sparse_extents, policy: VerifyPolicy::new(stamps, archive_attested) })
}

fn verify_stamps(args: &mut Vec<String>, rehash: bool) -> Result<Option<VerifyStamps>, Failure> {
    match take_option(args, "--verify-stamps")? {
        Some(directory) if directory.is_empty() => Err("invalid_verify_stamps".into()),
        Some(directory) => Ok(Some(VerifyStamps::new(PathBuf::from(directory), rehash))),
        None if rehash => Err("verify_rehash_requires_verify_stamps".into()),
        None => Ok(None),
    }
}

/// Split the 14 base items from the optional rest.
pub(super) fn split_arguments(args: &[String]) -> Result<(&[String], &[String]), Failure> {
    if args.len() >= 14 { Ok(args.split_at(14)) } else { Err("invalid_inference_arguments".into()) }
}

/// Parse and check the whole command line (the part after the process flags).
pub(super) fn parse_operator(args: &[String], flags: &VerificationFlags) -> Result<Operator, Failure> {
    let (base, extra) = split_arguments(args)?;
    let (requested_mode, original_options, extra) = operator_original_serve(extra)?;
    let (selection, source_args) = select_execution(&extra)?;
    let sources = operator_sources_with_inherited(&source_args)?;
    let base = base_arguments(base)?;
    let address = listen_address(base.address)?;
    let token = runtime_credential(base.token_env)?;
    let config = native_config(&base, sources, flags)?;
    Ok(Operator { address, token, config, requested_mode, original_options, selection })
}

fn flags_in_order(base: &[String]) -> bool {
    let flags = BASE_FLAGS.iter().enumerate();
    base.len() == 14 && flags.into_iter().all(|(index, flag)| base[2 * index] == *flag)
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
    let token = leleka_engine_host::env_settings::credential(name).ok_or("missing_runtime_credential")?;
    if !(32..=4096).contains(&token.len()) || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err("invalid_runtime_credential".into());
    }
    Ok(token)
}

fn native_config(
    base: &BaseArguments<'_>,
    sources: OperatorSources,
    flags: &VerificationFlags,
) -> Result<NativeBackendConfig, Failure> {
    Ok(NativeBackendConfig {
        shard0: PathBuf::from(base.shard0),
        shard1: PathBuf::from(base.shard1),
        gpu_device_ordinal: base.gpu.parse().map_err(|_| "invalid_gpu_ordinal")?,
        gpu_budget_bytes: base.budget.parse().map_err(|_| "invalid_gpu_budget")?,
        context_tokens: base.context.parse().map_err(|_| "invalid_context_bound")?,
        kar_ple_source: sources.kar,
        kar_ple_inherited: inherited_archive(sources.inherited, sources.kar_file, flags.sparse_extents)?,
        mtp_source: sources.mtp,
        // The routed-expert KAR source has no operator flag in this binary yet.
        kar_expert_source: None,
        experimental: Default::default(),
        verification: flags.policy.clone(),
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
        // Low-RAM form: an ordinary read-only file instead of a 55 GB sealed memfd.
        (None, Some((file, provenance))) if sparse_extents.is_none() => {
            Some(InheritedKarArchive::open_read_only_file(&file, provenance)?)
        }
        _ if sparse_extents.is_some() => {
            return Err("kar_sparse_extents_requires_kar_archive_fd".into());
        }
        _ => None,
    })
}

#[cfg(test)]
mod verification_flag_tests {
    use super::*;

    fn take(args: &[&str]) -> (Result<VerificationFlags, Failure>, Vec<String>) {
        let mut args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
        (take_verification_flags(&mut args), args)
    }

    #[test]
    fn the_stamp_directory_and_the_attestation_are_the_policy_of_this_command_line_only() {
        let (flags, rest) =
            take(&["--verify-only", "--verify-stamps", "/stamps", "--verify-rehash", "--kar-attested-by-stamp", "--x"]);
        let flags = flags.unwrap();
        assert!(flags.verify_only && flags.policy.archive_attested());
        assert_eq!(flags.policy.stamps().map(|stamps| stamps.dir().to_owned()), Some(PathBuf::from("/stamps")));
        assert_eq!(rest, ["--x"]);
        // another command line in the same process is not touched by the first one
        let (plain, _) = take(&["--x"]);
        let plain = plain.unwrap();
        assert!(!plain.verify_only && !plain.policy.archive_attested() && plain.policy.stamps().is_none());
    }

    #[test]
    fn a_rehash_without_a_stamp_directory_and_an_empty_directory_are_refused() {
        assert!(take(&["--verify-rehash"]).0.is_err());
        assert!(take(&["--verify-stamps", ""]).0.is_err());
    }
}
