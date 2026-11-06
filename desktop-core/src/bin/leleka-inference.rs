//! Linux CUDA inference process. Operator-owned artifact paths never enter RPCs.
use leleka_runtime::backend::{
    InheritedKarArchive, NativeBackendConfig, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, Qwen35Cuda, Qwen35CudaStart, RankedExpertProfileSource, original_serve_choice,
    set_archive_attested, set_verify_stamps,
    spawn_backend_experimental_native_integer_iq3_windowed256_retained_gr,
    spawn_backend_experimental_optimized_windowed256,
    spawn_backend_experimental_optimized_windowed256_adaptive_slots,
    spawn_backend_experimental_optimized_windowed256_queued_owners,
    spawn_backend_experimental_optimized_windowed256_resident_owners,
    spawn_backend_experimental_optimized_windowed256_retained_scratch,
    spawn_backend_experimental_optimized_windowed256_streamed_spill,
    spawn_backend_observed_experimental_optimized_windowed256_adaptive_slots, verify_sources_only,
};
use leleka_engine_core::family::spawn;
use std::{net::SocketAddr, path::PathBuf};
use strata_desktop_core::runtime_rpc::RuntimeServer;
#[path = "../evaluation_measurement.rs"]
pub mod evaluation_measurement;

const PUBLIC_EVALUATION_OUTPUT_FLAG: &str = "--public-evaluation-output";
const INTEGER_WINDOWED_FLAG: &str = "--experimental-native-integer-iq3-windowed256-retained-gr";
const OPTIMIZED_FLAG: &str = "--experimental-optimized-windowed256-mtp";
const ADAPTIVE_SLOTS_FLAG: &str = "--experimental-optimized-windowed256-mtp-strata-adaptive-slots";
const RESIDENT_OWNERS_FLAG: &str = "--experimental-optimized-windowed256-mtp-resident-owners";
const RETAINED_SCRATCH_FLAG: &str = "--experimental-optimized-windowed256-mtp-retained-scratch";
const STREAMED_SPILL_FLAG: &str = "--experimental-optimized-windowed256-mtp-streamed-spill";
const QUEUED_OWNERS_FLAG: &str = "--experimental-optimized-windowed256-mtp-queued-owners";
const BACKEND_MODE_FLAG: &str = "--backend-mode";
const ORIGINAL_PREFILL_CAPACITY_FLAG: &str = "--original-prefill-capacity";
const MTP_RT_DIR_FLAG: &str = "--mtp-rt-dir";
const SPEC_MIN_P_FLAG: &str = "--spec-min-p";
const KV_FLAG: &str = "--kv";
const KV_RESIDENT_FLAG: &str = "--kv-resident";
const PROMPT_CACHE_FLAG: &str = "--prompt-cache";
const PROMPT_CACHE_EVERY_FLAG: &str = "--prompt-cache-every";
const PROMPT_CACHE_ROOT_FLAG: &str = "--prompt-cache-root";
const TURN_TOKEN_FLAG: &str = "--turn-token";
const EXPERT_SOURCE_FLAG: &str = "--expert-source";
const PREFIX_CACHE_MIB_FLAG: &str = "--prefix-cache-mib";
const PREFIX_CACHE_BLOCK_FLAG: &str = "--prefix-cache-block";
const PREFIX_CACHE_TAIL_FLAG: &str = "--prefix-cache-tail";
const EXECUTION_FLAGS: [&str; 7] = [
    ADAPTIVE_SLOTS_FLAG,
    RESIDENT_OWNERS_FLAG,
    RETAINED_SCRATCH_FLAG,
    STREAMED_SPILL_FLAG,
    QUEUED_OWNERS_FLAG,
    OPTIMIZED_FLAG,
    INTEGER_WINDOWED_FLAG,
];

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // `--verify-only`: run the load-time source verification (shards, KAR archive) and exit; no CUDA is touched.
    let verify_only = args.iter().any(|arg| arg == "--verify-only");
    args.retain(|arg| arg != "--verify-only");
    // `--verify-stamps DIR [--verify-rehash]`: a file that already matched its pinned digest and is unchanged
    // (device, inode, size, mtime, ctime) is not hashed again; `--verify-rehash` hashes everything and renews
    // the stamps. Without `--verify-stamps` every start verifies in full.
    let verify_rehash = args.iter().any(|arg| arg == "--verify-rehash");
    args.retain(|arg| arg != "--verify-rehash");
    if args.iter().any(|arg| arg == "--kar-attested-by-stamp") {
        // Only `leleka run` passes this, after matching the stamp of the archive file it copied the memfd from.
        args.retain(|arg| arg != "--kar-attested-by-stamp");
        set_archive_attested();
    }
    // `--kar-sparse-extents-sha256 HEX` (only `leleka run` passes it, `memfd_extents: ple_only`, the form of rtx5090-32g): the sealed memfd holds
    // only the byte ranges the serve path reads, and is verified against the pinned digest of those ranges.
    let sparse_extents = take_option(&mut args, "--kar-sparse-extents-sha256")?
        .map(|text| parse_sha256(&text))
        .transpose()?;
    let verify_stamps = take_option(&mut args, "--verify-stamps")?;
    if let Some(directory) = verify_stamps {
        if directory.is_empty() {
            return Err("invalid_verify_stamps".into());
        }
        set_verify_stamps(PathBuf::from(directory), verify_rehash);
    } else if verify_rehash {
        return Err("verify_rehash_requires_verify_stamps".into());
    }
    if args.as_slice() == ["--help"] {
        println!(
            "leleka-inference --listen IP:PORT --token-env NAME --shard0 PATH --shard1 PATH --gpu ORDINAL --gpu-budget BYTES --context-tokens COUNT [--kar-archive PATH --kar-staging PATH | --kar-archive-fd N --kar-provenance PATH | --kar-archive-file PATH --kar-provenance PATH (read-only regular file, no write bits, owned by the caller: the low-RAM form of the pinned archive)] [--mtp-pack PATH --mtp-staging PATH] [--experimental-native-integer-iq3-windowed256-retained-gr | --experimental-optimized-windowed256-mtp [--ranked-expert-profile PATH --expert-profile-sha256 DIGEST] | --experimental-optimized-windowed256-mtp-queued-owners --ranked-expert-profile PATH --expert-profile-sha256 DIGEST | --experimental-optimized-windowed256-mtp-streamed-spill --ranked-expert-profile PATH --expert-profile-sha256 DIGEST | --experimental-optimized-windowed256-mtp-retained-scratch --ranked-expert-profile PATH --expert-profile-sha256 DIGEST | --experimental-optimized-windowed256-mtp-strata-adaptive-slots --ranked-expert-profile PATH --expert-profile-sha256 DIGEST] [--public-evaluation-output /PRIVATE/measurements.jsonl (adaptive slots only; LELEKA_PUBLIC_EVALUATION=yes and LELEKA_EVALUATION_NONCE required)] [--backend-mode auto|original|preview (default auto; an --experimental-* flag selects preview unless the mode is given)] [--original-prefill-capacity 256..8192] [--mtp-rt-dir PATH] [--spec-min-p 0..1] [--kv int8 (fp16|q4_0|k8v4 are refused)] [--kv-resident CELLS (default 32768, min 20480, 0 = all in VRAM)] [--prompt-cache N (conversation checkpoints, default 6 as in the Original, 0 = off)] [--prompt-cache-every N] [--prompt-cache-root N] [--turn-token ID (negative = none)] [--prefix-cache-mib auto|N|0 (cross-session prefix cache in host RAM, replaces the conversation cache; auto = a share of the memory available at start; default off)] [--prefix-cache-tail off|prompt|reply (also checkpoint where the next turn resumes: the end of the prompt, or of the reply too (experimental); default off)] [--prefix-cache-block TOKENS (block and chunk-grid size, a multiple of 256; default the prefill capacity)] [--verify-only (verify shards and archive, print timings, exit)] [--kar-sparse-extents-sha256 HEX (with --kar-archive-fd: the sealed memfd holds only the byte ranges the serve path reads and is verified against the pinned SHA-256 of those ranges instead of the archive's)] [--kar-attested-by-stamp (the parent verified the archive file's stamp; the sealed memfd is not hashed again)] [--verify-stamps DIR [--verify-rehash] (skip the hash of a file that is unchanged since it last matched its pin)] [--expert-source resident|mapped (default resident: a ~50 GB RAM copy of the routed experts; mapped: read-only mappings of shard 0, the low-RAM laptop form)]"
        );
        return Ok(());
    }
    let (base, extra) = if args.len() >= 14 {
        args.split_at(14)
    } else {
        return Err("invalid_inference_arguments".into());
    };
    let (requested_mode, mut original_options, extra) = operator_original_serve(extra)?;
    let (public_evaluation_output, execution_args) = operator_public_evaluation_output(&extra)?;
    let (adaptive_slots, adaptive_args) = operator_adaptive_slots_execution(&execution_args)?;
    if public_evaluation_output.is_some() && !adaptive_slots {
        return Err("public_evaluation_requires_adaptive_slots".into());
    }
    let (resident_owners, resident_args) = operator_resident_owners_execution(&adaptive_args)?;
    let (retained_scratch, scratch_args) = operator_retained_scratch_execution(&resident_args)?;
    let (streamed_spill, streamed_args) = operator_streamed_spill_execution(&scratch_args)?;
    let (queued_owners, optimized_args) = operator_queued_owners_execution(&streamed_args)?;
    let (optimized, ranked_profile, ordinary) = operator_optimized_execution(&optimized_args)?;
    let (experimental_integer_windowed, source_args) = operator_execution(&ordinary)?;
    if optimized && experimental_integer_windowed {
        return Err("conflicting_experimental_execution_flags".into());
    }
    let sources = operator_sources_with_inherited(&source_args)?;
    let [
        l,
        address,
        t,
        token_env,
        s0,
        shard0,
        s1,
        shard1,
        g,
        gpu,
        b,
        budget,
        c,
        context,
    ] = base
    else {
        return Err("invalid_inference_arguments".into());
    };
    if l != "--listen"
        || t != "--token-env"
        || s0 != "--shard0"
        || s1 != "--shard1"
        || g != "--gpu"
        || b != "--gpu-budget"
        || c != "--context-tokens"
    {
        return Err("invalid_inference_arguments".into());
    }
    let address: SocketAddr = address.parse().map_err(|_| "invalid_runtime_endpoint")?;
    if !address.ip().is_loopback() {
        return Err("loopback_required".into());
    }
    if token_env.is_empty()
        || !token_env
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("invalid_token_environment_name".into());
    }
    let token = std::env::var(token_env).map_err(|_| "missing_runtime_credential")?;
    if !(32..=4096).contains(&token.len()) || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err("invalid_runtime_credential".into());
    }
    let config = NativeBackendConfig {
        shard0: PathBuf::from(shard0),
        shard1: PathBuf::from(shard1),
        gpu_device_ordinal: gpu.parse().map_err(|_| "invalid_gpu_ordinal")?,
        gpu_budget_bytes: budget.parse().map_err(|_| "invalid_gpu_budget")?,
        context_tokens: context.parse().map_err(|_| "invalid_context_bound")?,
        kar_ple_source: sources.kar,
        kar_ple_inherited: match (sources.inherited, sources.kar_file) {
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
        },
        mtp_source: sources.mtp,
        // The routed-expert KAR source has no operator flag in this binary yet.
        kar_expert_source: None,
        experimental: Default::default(),
    };
    if verify_only {
        return verify_sources_only(config).map_err(|error| {
            eprintln!("leleka-inference: {}", error.message);
            "source_verification_failed".into()
        });
    }
    let observer = public_evaluation_output
        .map(evaluation_measurement::observer_adaptive_slots)
        .transpose()?;
    // An explicit experimental execution flag is an explicit preview choice unless the mode is also given.
    let explicit_preview = adaptive_slots
        || resident_owners
        || retained_scratch
        || streamed_spill
        || queued_owners
        || optimized
        || experimental_integer_windowed;
    let mode = match requested_mode {
        Some(mode) => mode,
        None if explicit_preview => OriginalServeMode::Preview,
        None => OriginalServeMode::Auto,
    };
    if mode == OriginalServeMode::Original && (explicit_preview || observer.is_some()) {
        return Err("conflicting_experimental_execution_flags".into());
    }
    original_options.mode = mode;
    let choice = original_serve_choice(mode, &config).map_err(|error| {
        // Fixed texts naming the missing assets or unsupported configuration; never operator paths.
        eprintln!("leleka-inference: {}", error.message);
        "original_serve_unavailable"
    })?;
    if let OriginalServeChoice::Preview { reason } = &choice
        && mode == OriginalServeMode::Auto
    {
        eprintln!("leleka-inference: backend=preview ({reason})");
    }
    let backend = if matches!(choice, OriginalServeChoice::Original) {
        spawn::<Qwen35Cuda>(Qwen35CudaStart::OriginalServe(config, original_options))
    } else if let Some(observer) = observer {
        spawn_backend_observed_experimental_optimized_windowed256_adaptive_slots(
            config,
            ranked_profile.ok_or("adaptive_slots_requires_ranked_expert_profile")?,
            observer,
        )
    } else if adaptive_slots {
        spawn_backend_experimental_optimized_windowed256_adaptive_slots(
            config,
            ranked_profile.ok_or("adaptive_slots_requires_ranked_expert_profile")?,
        )
    } else if resident_owners {
        spawn_backend_experimental_optimized_windowed256_resident_owners(
            config,
            ranked_profile.ok_or("resident_owners_requires_ranked_expert_profile")?,
        )
    } else if retained_scratch {
        spawn_backend_experimental_optimized_windowed256_retained_scratch(
            config,
            ranked_profile.ok_or("retained_scratch_requires_ranked_expert_profile")?,
        )
    } else if streamed_spill {
        spawn_backend_experimental_optimized_windowed256_streamed_spill(
            config,
            ranked_profile.ok_or("streamed_spill_requires_ranked_expert_profile")?,
        )
    } else if queued_owners {
        spawn_backend_experimental_optimized_windowed256_queued_owners(
            config,
            ranked_profile.ok_or("queued_owners_require_ranked_expert_profile")?,
        )
    } else if optimized {
        spawn_backend_experimental_optimized_windowed256(config, ranked_profile)
    } else if experimental_integer_windowed {
        spawn_backend_experimental_native_integer_iq3_windowed256_retained_gr(config)
    } else {
        spawn::<Qwen35Cuda>(Qwen35CudaStart::Native(config))
    }
    .map_err(|error| {
        eprintln!("leleka-inference: {}", error.message);
        "runtime_startup_failed"
    })?;
    let server = RuntimeServer::new(backend, token.clone())?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    // Transport starts closed for model admission. Loading is an explicit typed
    // lifecycle command; successful configuration parsing is never model ready.
    server.serve(listener, stop_signal()).await?;
    Ok(())
}

/// Ctrl-C everywhere; on Windows also Ctrl-Break, which is how `leleka run` asks a child (they run in their own process
/// groups, where Ctrl-C is not delivered) to drain and stop.
async fn stop_signal() {
    #[cfg(windows)]
    if let Ok(mut break_signal) = tokio::signal::windows::ctrl_break() {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = break_signal.recv() => {}
        }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}

/// 64 hex digits as a SHA-256.
fn parse_sha256(text: &str) -> Result<[u8; 32], &'static str> {
    let mut out = [0u8; 32];
    hex::decode_to_slice(text, &mut out).map_err(|_| "invalid_kar_sparse_extents_sha256")?;
    Ok(out)
}

/// Remove `--name VALUE` from `args` and return the value (`None` if absent, an error if it is repeated or has none).
fn take_option(args: &mut Vec<String>, name: &str) -> Result<Option<String>, &'static str> {
    let Some(position) = args.iter().position(|arg| arg == name) else {
        return Ok(None);
    };
    let value = args
        .get(position + 1)
        .cloned()
        .ok_or("option_value_required")?;
    args.drain(position..position + 2);
    if args.iter().any(|arg| arg == name) {
        return Err("duplicate_option");
    }
    Ok(Some(value))
}

/// Closed adapter reuses the existing optimized profile parser. Only an actual
/// standalone new flag selects it; tuple operands remain opaque. The legacy
/// parser marker is internal and never changes the process's observed argv.
fn operator_queued_owners_execution(args: &[String]) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == QUEUED_OWNERS_FLAG {
            if selected {
                return Err("duplicate_queued_owners_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if args[offset] == OPTIMIZED_FLAG || args[offset] == INTEGER_WINDOWED_FLAG {
            other_selection = true;
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            let tuple = args
                .get(offset..end)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(tuple);
            offset = end;
        }
    }
    if selected {
        if other_selection {
            return Err("conflicting_experimental_execution_flags");
        }
        // Reuse only the closed old profile grammar; startup still selects the
        // new constructor from selected and requires a real profile below.
        ordinary.push(OPTIMIZED_FLAG.into());
    }
    Ok((selected, ordinary))
}
/// New selection is read only at tuple boundaries; operands stay opaque. A
/// profile cannot silently activate optimization or replace an old execution.
fn operator_optimized_execution(
    args: &[String],
) -> Result<(bool, Option<RankedExpertProfileSource>, Vec<String>), &'static str> {
    let mut selected = false;
    let mut profile = None;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == OPTIMIZED_FLAG {
            if selected {
                return Err("duplicate_optimized_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if args[offset] == INTEGER_WINDOWED_FLAG {
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            let tuple = args
                .get(offset..end)
                .ok_or("invalid_operator_source_pairs")?;
            if tuple[0] == "--ranked-expert-profile" {
                if profile.is_some()
                    || tuple[1].is_empty()
                    || tuple[2] != "--expert-profile-sha256"
                    || tuple[3].len() != 64
                    || !tuple[3]
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err("invalid_ranked_expert_profile_arguments");
                }
                profile = Some(RankedExpertProfileSource {
                    path: tuple[1].clone().into(),
                    sha256: tuple[3].clone(),
                });
            } else {
                ordinary.extend_from_slice(tuple);
            }
            offset = end;
        }
    }
    if profile.is_some() && !selected {
        return Err("ranked_profile_requires_optimized_execution");
    }
    Ok((selected, profile, ordinary))
}

/// A standalone opt-in is parsed only at a source-tuple boundary. Artifact
/// operands remain opaque and are never scanned or interpreted as switches.
fn operator_execution(args: &[String]) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut sources = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == INTEGER_WINDOWED_FLAG {
            if selected {
                return Err("duplicate_experimental_execution_flag");
            }
            selected = true;
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            let tuple = args
                .get(offset..end)
                .ok_or("invalid_operator_source_pairs")?;
            sources.extend_from_slice(tuple);
            offset = end;
        }
    }
    Ok((selected, sources))
}

type OperatorSource = Option<(PathBuf, PathBuf)>;

#[derive(Debug, PartialEq)]
struct OperatorSources {
    kar: OperatorSource,
    mtp: OperatorSource,
    inherited: Option<(u32, PathBuf)>,
    /// `--kar-archive-file PATH --kar-provenance PATH`: the archive as a read-only regular file.
    kar_file: Option<(PathBuf, PathBuf)>,
}

fn operator_sources_with_inherited(args: &[String]) -> Result<OperatorSources, &'static str> {
    if !args.len().is_multiple_of(4) {
        return Err("invalid_operator_source_pairs");
    }
    let mut inherited = None;
    let mut kar_file = None;
    let mut ordinary = Vec::with_capacity(args.len());
    for pair in args.as_chunks::<4>().0 {
        if pair[0] == "--kar-archive-file" {
            if kar_file.is_some()
                || pair[2] != "--kar-provenance"
                || pair[1].is_empty()
                || pair[3].is_empty()
            {
                return Err("invalid_kar_archive_file_arguments");
            }
            kar_file = Some((PathBuf::from(&pair[1]), PathBuf::from(&pair[3])));
        } else if pair[0] == "--kar-archive-fd" {
            if inherited.is_some()
                || pair[2] != "--kar-provenance"
                || pair[1].is_empty()
                || !pair[1].bytes().all(|b| b.is_ascii_digit())
                || pair[3].is_empty()
            {
                return Err("invalid_inherited_kar_arguments");
            }
            let fd: u32 = pair[1]
                .parse()
                .map_err(|_| "invalid_inherited_kar_arguments")?;
            if !(3..=1_048_576).contains(&fd) {
                return Err("invalid_inherited_kar_arguments");
            }
            inherited = Some((fd, PathBuf::from(&pair[3])));
        } else {
            ordinary.extend_from_slice(pair);
        }
    }
    let (kar, mtp) = operator_sources(&ordinary)?;
    if (kar.is_some() as u8) + (inherited.is_some() as u8) + (kar_file.is_some() as u8) > 1 {
        return Err("conflicting_kar_sources");
    }
    Ok(OperatorSources {
        kar,
        mtp,
        inherited,
        kar_file,
    })
}

fn operator_sources(args: &[String]) -> Result<(OperatorSource, OperatorSource), &'static str> {
    let mut kar = None;
    let mut mtp = None;
    if !args.len().is_multiple_of(4) {
        return Err("invalid_operator_source_pairs");
    }
    for pair in args.as_chunks::<4>().0 {
        match pair[0].as_str() {
            "--kar-archive" if kar.is_none() => kar = kar_source(pair)?,
            "--mtp-pack"
                if mtp.is_none()
                    && pair[2] == "--mtp-staging"
                    && !pair[1].is_empty()
                    && !pair[3].is_empty() =>
            {
                mtp = Some((PathBuf::from(&pair[1]), PathBuf::from(&pair[3])));
            }
            _ => return Err("invalid_operator_source_pairs"),
        }
    }
    Ok((kar, mtp))
}

fn kar_source(args: &[String]) -> Result<Option<(PathBuf, PathBuf)>, &'static str> {
    match args {
        [] => Ok(None),
        [archive_flag, archive, staging_flag, staging]
            if archive_flag == "--kar-archive"
                && staging_flag == "--kar-staging"
                && !archive.is_empty()
                && !staging.is_empty() =>
        {
            Ok(Some((PathBuf::from(archive), PathBuf::from(staging))))
        }
        _ => Err("invalid_kar_operator_arguments"),
    }
}

#[cfg(test)]
mod queued_owner_operator_tests {
    use super::*;

    #[test]
    fn queued_owner_selection_requires_profile_and_refuses_conflicts_without_scanning_operands() {
        let profile = [
            "--ranked-expert-profile",
            "sanitized-profile",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
        ]
        .map(String::from);
        let mtp = ["--mtp-pack", QUEUED_OWNERS_FLAG, "--mtp-staging", "private"].map(String::from);
        let (selected, ordinary) = operator_queued_owners_execution(&mtp).unwrap();
        assert!(!selected);
        assert_eq!(ordinary, mtp);
        for args in [
            [QUEUED_OWNERS_FLAG.to_owned()]
                .into_iter()
                .chain(profile.clone())
                .chain(mtp.clone())
                .collect::<Vec<_>>(),
            profile
                .clone()
                .into_iter()
                .chain(mtp.clone())
                .chain([QUEUED_OWNERS_FLAG.to_owned()])
                .collect(),
        ] {
            let (selected, parsed) = operator_queued_owners_execution(&args).unwrap();
            assert!(selected);
            let (optimized, profile, ordinary) = operator_optimized_execution(&parsed).unwrap();
            assert!(optimized);
            assert_eq!(profile.unwrap().path, PathBuf::from("sanitized-profile"));
            assert_eq!(ordinary, mtp);
        }
        for other in [QUEUED_OWNERS_FLAG, OPTIMIZED_FLAG, INTEGER_WINDOWED_FLAG] {
            assert!(
                operator_queued_owners_execution(&[QUEUED_OWNERS_FLAG.into(), other.into()])
                    .is_err()
            );
        }
        let (_, empty) = operator_queued_owners_execution(&[QUEUED_OWNERS_FLAG.into()]).unwrap();
        let (_, profile, _) = operator_optimized_execution(&empty).unwrap();
        assert!(profile.is_none()); // main refuses this before spawning the owner.
        let unknown = ["--unknown", "x", "--other", "y"].map(String::from);
        let (_, parsed) = operator_queued_owners_execution(&unknown).unwrap();
        let (_, _, ordinary) = operator_optimized_execution(&parsed).unwrap();
        assert!(operator_sources_with_inherited(&ordinary).is_err());
        let mut duplicated = vec![QUEUED_OWNERS_FLAG.to_owned()];
        duplicated.extend(profile_tuple());
        duplicated.extend(profile_tuple());
        let (_, parsed) = operator_queued_owners_execution(&duplicated).unwrap();
        assert!(operator_optimized_execution(&parsed).is_err());
    }

    fn profile_tuple() -> [String; 4] {
        [
            "--ranked-expert-profile",
            "sanitized-profile",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
        ]
        .map(String::from)
    }
}

#[cfg(test)]
mod inherited_source_tests {
    use super::*;

    #[test]
    fn the_sparse_extents_digest_is_exactly_64_hex_digits() {
        assert_eq!(parse_sha256(&"ab".repeat(32)).unwrap(), [0xab; 32]);
        assert_eq!(parse_sha256(&"0F".repeat(32)).unwrap(), [0x0f; 32]);
        for bad in ["", "ab", &"ab".repeat(31), &"ab".repeat(33), &"zz".repeat(32), " abab"] {
            assert!(parse_sha256(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn take_option_removes_one_value_and_refuses_repeats_and_missing_values() {
        let mut args: Vec<String> = ["--a", "1", "--verify-stamps", "/s", "--b"]
            .map(String::from)
            .to_vec();
        assert_eq!(
            take_option(&mut args, "--verify-stamps")
                .unwrap()
                .as_deref(),
            Some("/s")
        );
        assert_eq!(args, ["--a", "1", "--b"].map(String::from));
        assert_eq!(take_option(&mut args, "--verify-stamps").unwrap(), None);
        let mut repeated: Vec<String> = ["--verify-stamps", "/a", "--verify-stamps", "/b"]
            .map(String::from)
            .to_vec();
        assert!(take_option(&mut repeated, "--verify-stamps").is_err());
        let mut missing: Vec<String> = ["--verify-stamps"].map(String::from).to_vec();
        assert!(take_option(&mut missing, "--verify-stamps").is_err());
    }

    #[test]
    fn read_only_file_form_is_exclusive_with_the_fd_and_the_staged_forms() {
        let file = [
            "--kar-archive-file",
            "/assets/a.kar",
            "--kar-provenance",
            "/assets/a.json",
        ]
        .map(String::from);
        let mtp = ["--mtp-pack", "pack", "--mtp-staging", "private"].map(String::from);
        let parsed =
            operator_sources_with_inherited(&file.iter().chain(&mtp).cloned().collect::<Vec<_>>())
                .unwrap();
        assert_eq!(
            parsed.kar_file,
            Some(("/assets/a.kar".into(), "/assets/a.json".into()))
        );
        assert_eq!((parsed.inherited, parsed.kar), (None, None));
        let fd = ["--kar-archive-fd", "9", "--kar-provenance", "proof.json"].map(String::from);
        let staged = ["--kar-archive", "archive", "--kar-staging", "private"].map(String::from);
        for other in [&fd, &staged, &file] {
            assert!(
                operator_sources_with_inherited(
                    &file.iter().chain(other).cloned().collect::<Vec<_>>()
                )
                .is_err()
            );
        }
        let mut invalid = file.clone();
        invalid[2] = "--kar-staging".into();
        assert!(operator_sources_with_inherited(&invalid).is_err());
        let mut invalid = file.clone();
        invalid[1].clear();
        assert!(operator_sources_with_inherited(&invalid).is_err());
    }

    #[test]
    fn inherited_kar_pair_is_bounded_exclusive_and_keeps_mtp_independent() {
        let inherited =
            ["--kar-archive-fd", "9", "--kar-provenance", "proof.json"].map(String::from);
        let mtp = ["--mtp-pack", "pack", "--mtp-staging", "private"].map(String::from);
        let expected = OperatorSources {
            kar: None,
            mtp: Some(("pack".into(), "private".into())),
            inherited: Some((9, "proof.json".into())),
            kar_file: None,
        };
        for args in [
            inherited.iter().chain(&mtp).cloned().collect::<Vec<_>>(),
            mtp.iter().chain(&inherited).cloned().collect(),
        ] {
            assert_eq!(operator_sources_with_inherited(&args).unwrap(), expected);
        }
        let kar = ["--kar-archive", "archive", "--kar-staging", "private"].map(String::from);
        assert!(
            operator_sources_with_inherited(
                &inherited.iter().chain(&kar).cloned().collect::<Vec<_>>()
            )
            .is_err()
        );
        assert!(
            operator_sources_with_inherited(
                &inherited
                    .iter()
                    .chain(&inherited)
                    .cloned()
                    .collect::<Vec<_>>()
            )
            .is_err()
        );
        for fd in ["", "0", "1", "2", "-3", "+9", " 9", "1048577", "4294967296"] {
            let mut invalid = inherited.clone();
            invalid[1] = fd.into();
            assert!(operator_sources_with_inherited(&invalid).is_err());
        }
        for length in [1, 2, 3] {
            assert!(operator_sources_with_inherited(&inherited[..length]).is_err());
        }
        let mut invalid = inherited.clone();
        invalid[2] = "--kar-staging".into();
        assert!(operator_sources_with_inherited(&invalid).is_err());
        invalid[2] = "--kar-provenance".into();
        invalid[3].clear();
        assert!(operator_sources_with_inherited(&invalid).is_err());
        assert_eq!(
            operator_sources_with_inherited(&[]).unwrap(),
            OperatorSources {
                kar: None,
                mtp: None,
                inherited: None,
                kar_file: None,
            }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mtp_operator_pairs_are_distinct_closed_and_nonselecting() {
        let mtp = ["--mtp-pack", "pack", "--mtp-staging", "private"].map(String::from);
        let kar = ["--kar-archive", "archive", "--kar-staging", "kar-private"].map(String::from);
        assert_eq!(
            operator_sources(&mtp).unwrap(),
            (None, Some(("pack".into(), "private".into())))
        );
        for args in [
            mtp.iter().chain(&kar).cloned().collect::<Vec<_>>(),
            kar.iter().chain(&mtp).cloned().collect(),
        ] {
            assert_eq!(
                operator_sources(&args).unwrap(),
                (
                    Some(("archive".into(), "kar-private".into())),
                    Some(("pack".into(), "private".into()))
                )
            );
        }
        assert!(operator_sources(&mtp.iter().chain(&mtp).cloned().collect::<Vec<_>>()).is_err());
        for length in [1, 2, 3] {
            assert!(operator_sources(&mtp[..length]).is_err());
        }
        let mut wrong = mtp;
        wrong[2] = "--kar-staging".into();
        assert!(operator_sources(&wrong).is_err());
        wrong[2] = "--mtp-staging".into();
        wrong[3].clear();
        assert!(operator_sources(&wrong).is_err());
    }
    #[test]
    fn kar_operator_paths_are_paired_and_never_select_a_load_mode() {
        assert_eq!(kar_source(&[]).unwrap(), None);
        let args = ["--kar-archive", "synthetic.kar", "--kar-staging", "private"].map(String::from);
        assert_eq!(
            kar_source(&args).unwrap(),
            Some(("synthetic.kar".into(), "private".into()))
        );
        for length in [1, 2, 3] {
            assert!(kar_source(&args[..length]).is_err());
        }
        let mut wrong = args;
        wrong[2] = "--request-path".into();
        assert!(kar_source(&wrong).is_err());
        wrong[2] = "--kar-staging".into();
        wrong[3].clear();
        assert!(kar_source(&wrong).is_err());
    }
}

#[cfg(test)]
mod optimized_operator_tests {
    use super::*;
    #[test]
    fn optimized_profile_is_closed_at_tuple_boundaries_and_does_not_select_old_sources() {
        let sha = "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf";
        let tuple = [
            "--ranked-expert-profile",
            "synthetic-profile",
            "--expert-profile-sha256",
            sha,
        ]
        .map(String::from);
        let mtp = ["--mtp-pack", OPTIMIZED_FLAG, "--mtp-staging", "private"].map(String::from);
        let (selected, profile, ordinary) = operator_optimized_execution(&mtp).unwrap();
        assert!(!selected);
        assert!(profile.is_none());
        assert_eq!(ordinary, mtp);
        assert!(operator_optimized_execution(&tuple).is_err());
        let args = [String::from(OPTIMIZED_FLAG)]
            .into_iter()
            .chain(tuple.clone())
            .chain(mtp.clone())
            .collect::<Vec<_>>();
        let (selected, profile, ordinary) = operator_optimized_execution(&args).unwrap();
        assert!(selected);
        let profile = profile.unwrap();
        assert_eq!(profile.path, PathBuf::from("synthetic-profile"));
        assert_eq!(profile.sha256, sha);
        assert_eq!(ordinary, mtp);
        assert!(
            operator_optimized_execution(&[OPTIMIZED_FLAG.into(), OPTIMIZED_FLAG.into()]).is_err()
        );
        let duplicate = args.iter().chain(&tuple).cloned().collect::<Vec<_>>();
        assert!(operator_optimized_execution(&duplicate).is_err());
        for length in 1..4 {
            let incomplete = [String::from(OPTIMIZED_FLAG)]
                .into_iter()
                .chain(tuple[..length].iter().cloned())
                .collect::<Vec<_>>();
            assert!(operator_optimized_execution(&incomplete).is_err());
        }
        for wrong_sha in ["", "G", "0123", &"F".repeat(64)] {
            let mut bad = tuple.clone();
            bad[3] = wrong_sha.into();
            let invalid = [String::from(OPTIMIZED_FLAG)]
                .into_iter()
                .chain(bad)
                .collect::<Vec<_>>();
            assert!(operator_optimized_execution(&invalid).is_err());
        }
        let old = [String::from(INTEGER_WINDOWED_FLAG)]
            .into_iter()
            .chain(mtp.clone())
            .collect::<Vec<_>>();
        let (optimized, profile, ordinary) = operator_optimized_execution(&old).unwrap();
        assert!(!optimized);
        assert!(profile.is_none());
        assert_eq!(operator_execution(&ordinary).unwrap(), (true, mtp.to_vec()));
    }
}

/// New option is consumed only at tuple boundaries. Values are never scanned.
fn operator_streamed_spill_execution(args: &[String]) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == STREAMED_SPILL_FLAG {
            if selected {
                return Err("duplicate_streamed_spill_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if [QUEUED_OWNERS_FLAG, OPTIMIZED_FLAG, INTEGER_WINDOWED_FLAG]
            .contains(&args[offset].as_str())
        {
            other_selection = true;
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("invalid_operator_source_pairs")?,
            );
            offset = end;
        }
    }
    if selected {
        if other_selection {
            return Err("conflicting_experimental_execution_flags");
        }
        // Only reuse old profile/source grammar; exact observed argv is untouched.
        ordinary.push(QUEUED_OWNERS_FLAG.into());
    }
    Ok((selected, ordinary))
}
#[cfg(test)]
mod streamed_spill_operator_tests {
    use super::*;
    #[test]
    fn streamed_selection_refuses_conflicts_and_does_not_scan_source_values() {
        let args = [
            "--ranked-expert-profile",
            "/sanitized/profile",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
            STREAMED_SPILL_FLAG,
        ]
        .map(String::from);
        let (selected, ordinary) = operator_streamed_spill_execution(&args).unwrap();
        assert!(selected);
        let (queued, parsed) = operator_queued_owners_execution(&ordinary).unwrap();
        assert!(queued);
        let (optimized, profile, rest) = operator_optimized_execution(&parsed).unwrap();
        assert!(optimized && profile.is_some() && rest.is_empty());
        for flag in [
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
            STREAMED_SPILL_FLAG,
        ] {
            assert!(
                operator_streamed_spill_execution(&[STREAMED_SPILL_FLAG.into(), flag.into()])
                    .is_err()
            );
        }
        let opaque = [
            "--kar-archive",
            STREAMED_SPILL_FLAG,
            "--kar-staging",
            "/sanitized/stage",
        ]
        .map(String::from);
        let (selected, preserved) = operator_streamed_spill_execution(&opaque).unwrap();
        assert!(!selected);
        assert_eq!(preserved, opaque);
        assert!(operator_streamed_spill_execution(&["--unpaired".into()]).is_err());
    }
}

fn operator_retained_scratch_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == RETAINED_SCRATCH_FLAG {
            if selected {
                return Err("duplicate_retained_scratch_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if [
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
        ]
        .contains(&args[offset].as_str())
        {
            other_selection = true;
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("invalid_operator_source_pairs")?,
            );
            offset = end;
        }
    }
    if selected {
        if other_selection {
            return Err("conflicting_experimental_execution_flags");
        }
        // Only reuse old profile/source grammar; exact observed argv is untouched.
        ordinary.push(STREAMED_SPILL_FLAG.into());
    }
    Ok((selected, ordinary))
}

#[cfg(test)]
mod retained_scratch_operator_tests {
    use super::*;
    #[test]
    fn retained_scratch_selection_preserves_opaque_values_and_refuses_mixed_modes() {
        let args = [
            "--ranked-expert-profile",
            "sanitized",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
            RETAINED_SCRATCH_FLAG,
        ]
        .map(String::from);
        let (scratch, s) = operator_retained_scratch_execution(&args).unwrap();
        assert!(scratch);
        let (stream, s) = operator_streamed_spill_execution(&s).unwrap();
        assert!(stream);
        let (queued, s) = operator_queued_owners_execution(&s).unwrap();
        assert!(queued);
        let (optimized, profile, rest) = operator_optimized_execution(&s).unwrap();
        assert!(optimized && profile.is_some() && rest.is_empty());
        for flag in [
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
            RETAINED_SCRATCH_FLAG,
        ] {
            assert!(
                operator_retained_scratch_execution(&[RETAINED_SCRATCH_FLAG.into(), flag.into()])
                    .is_err()
            );
        }
        let opaque = [
            "--kar-archive",
            RETAINED_SCRATCH_FLAG,
            "--kar-staging",
            "sanitized",
        ]
        .map(String::from);
        let (selected, unchanged) = operator_retained_scratch_execution(&opaque).unwrap();
        assert!(!selected);
        assert_eq!(unchanged, opaque);
    }
}

fn operator_resident_owners_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == RESIDENT_OWNERS_FLAG {
            if selected {
                return Err("duplicate_retained_scratch_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if [
            RETAINED_SCRATCH_FLAG,
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
        ]
        .contains(&args[offset].as_str())
        {
            other_selection = true;
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("invalid_operator_source_pairs")?,
            );
            offset = end;
        }
    }
    if selected {
        if other_selection {
            return Err("conflicting_experimental_execution_flags");
        }
        // Only reuse old profile/source grammar; exact observed argv is untouched.
        ordinary.push(RETAINED_SCRATCH_FLAG.into());
    }
    Ok((selected, ordinary))
}

fn operator_adaptive_slots_execution(args: &[String]) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == ADAPTIVE_SLOTS_FLAG {
            if selected {
                return Err("duplicate_retained_scratch_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if [
            RESIDENT_OWNERS_FLAG,
            RETAINED_SCRATCH_FLAG,
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
        ]
        .contains(&args[offset].as_str())
        {
            other_selection = true;
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("invalid_operator_source_pairs")?,
            );
            offset = end;
        }
    }
    if selected {
        if other_selection {
            return Err("conflicting_experimental_execution_flags");
        }
        // Only reuse old profile/source grammar; exact observed argv is untouched.
        ordinary.push(RESIDENT_OWNERS_FLAG.into());
    }
    Ok((selected, ordinary))
}

/// The Original-serve options. Consumed first, at tuple boundaries only: the known one-item execution
/// flags and the fixture output pair are skipped as the later parsers read them, every other group is an
/// opaque four-item source tuple, so no operand is ever scanned for a flag.
fn operator_original_serve(
    args: &[String],
) -> Result<(Option<OriginalServeMode>, OriginalServeOptions, Vec<String>), &'static str> {
    let mut mode = None;
    let mut options = OriginalServeOptions::default();
    let (mut capacity, mut directory, mut floor) = (false, false, false);
    let (mut kv, mut kv_resident) = (false, false);
    let (mut cache, mut every, mut root, mut turn) = (false, false, false, false);
    let mut expert_source = false;
    let (mut prefix_mib, mut prefix_block, mut prefix_tail) = (false, false, false);
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0usize;
    while offset < args.len() {
        let flag = args[offset].as_str();
        let value = || {
            args.get(offset + 1)
                .map(String::as_str)
                .ok_or("original_serve_option_value_required")
        };
        if flag == BACKEND_MODE_FLAG {
            if mode.is_some() {
                return Err("duplicate_backend_mode");
            }
            mode = Some(OriginalServeMode::parse(value()?).ok_or("invalid_backend_mode")?);
            offset += 2;
        } else if flag == ORIGINAL_PREFILL_CAPACITY_FLAG {
            if std::mem::replace(&mut capacity, true) {
                return Err("duplicate_original_prefill_capacity");
            }
            options.prefill_capacity = Some(
                value()?
                    .parse()
                    .map_err(|_| "invalid_original_prefill_capacity")?,
            );
            offset += 2;
        } else if flag == MTP_RT_DIR_FLAG {
            if std::mem::replace(&mut directory, true) {
                return Err("duplicate_mtp_rt_dir");
            }
            options.mtp_rt_directory = Some(PathBuf::from(value()?));
            offset += 2;
        } else if flag == SPEC_MIN_P_FLAG {
            if std::mem::replace(&mut floor, true) {
                return Err("duplicate_spec_min_p");
            }
            options.spec_min_p = value()?.parse().map_err(|_| "invalid_spec_min_p")?;
            offset += 2;
        } else if flag == KV_FLAG {
            if std::mem::replace(&mut kv, true) {
                return Err("duplicate_kv");
            }
            options.kv_format = Some(
                leleka_runtime::memory_plan::KvFormat::parse_cli(value()?).ok_or("invalid_kv")?,
            );
            offset += 2;
        } else if flag == KV_RESIDENT_FLAG {
            if std::mem::replace(&mut kv_resident, true) {
                return Err("duplicate_kv_resident");
            }
            options.kv_resident = Some(value()?.parse().map_err(|_| "invalid_kv_resident")?);
            offset += 2;
        } else if flag == PROMPT_CACHE_FLAG {
            if std::mem::replace(&mut cache, true) {
                return Err("duplicate_prompt_cache");
            }
            options.prompt_cache = value()?.parse().map_err(|_| "invalid_prompt_cache")?;
            offset += 2;
        } else if flag == PROMPT_CACHE_EVERY_FLAG {
            if std::mem::replace(&mut every, true) {
                return Err("duplicate_prompt_cache_every");
            }
            options.prompt_cache_every =
                value()?.parse().map_err(|_| "invalid_prompt_cache_every")?;
            offset += 2;
        } else if flag == PROMPT_CACHE_ROOT_FLAG {
            if std::mem::replace(&mut root, true) {
                return Err("duplicate_prompt_cache_root");
            }
            options.prompt_cache_root =
                value()?.parse().map_err(|_| "invalid_prompt_cache_root")?;
            offset += 2;
        } else if flag == TURN_TOKEN_FLAG {
            if std::mem::replace(&mut turn, true) {
                return Err("duplicate_turn_token");
            }
            let id: i64 = value()?.parse().map_err(|_| "invalid_turn_token")?;
            options.turn_token = if id < 0 {
                None
            } else {
                Some(u32::try_from(id).map_err(|_| "invalid_turn_token")?)
            };
            offset += 2;
        } else if flag == PREFIX_CACHE_MIB_FLAG {
            if std::mem::replace(&mut prefix_mib, true) {
                return Err("duplicate_prefix_cache_mib");
            }
            let budget = leleka_runtime::prefix_cache::budget::parse_mib(value()?)?;
            options
                .prefix_cache
                .get_or_insert_with(Default::default)
                .budget_bytes = budget;
            offset += 2;
        } else if flag == PREFIX_CACHE_TAIL_FLAG {
            if std::mem::replace(&mut prefix_tail, true) {
                return Err("duplicate_prefix_cache_tail");
            }
            options
                .prefix_cache
                .get_or_insert_with(Default::default)
                .tail = leleka_runtime::backend::PrefixTail::parse(value()?)
                .ok_or("invalid_prefix_cache_tail")?;
            offset += 2;
        } else if flag == PREFIX_CACHE_BLOCK_FLAG {
            if std::mem::replace(&mut prefix_block, true) {
                return Err("duplicate_prefix_cache_block");
            }
            options
                .prefix_cache
                .get_or_insert_with(Default::default)
                .block_tokens = value()?.parse().map_err(|_| "invalid_prefix_cache_block")?;
            offset += 2;
        } else if flag == EXPERT_SOURCE_FLAG {
            if std::mem::replace(&mut expert_source, true) {
                return Err("duplicate_expert_source");
            }
            options.expert_source = leleka_runtime::backend::ExpertSource::parse(value()?)
                .ok_or("invalid_expert_source")?;
            offset += 2;
        } else if flag == PUBLIC_EVALUATION_OUTPUT_FLAG {
            let end = offset
                .checked_add(2)
                .ok_or("public_evaluation_output_required")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("public_evaluation_output_required")?,
            );
            offset = end;
        } else if EXECUTION_FLAGS.contains(&flag) {
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("invalid_operator_source_pairs")?,
            );
            offset = end;
        }
    }
    if let Some(mode) = mode {
        options.mode = mode;
    }
    Ok((mode, options, ordinary))
}
#[cfg(test)]
mod original_serve_operator_tests {
    use super::*;
    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn expert_source_is_resident_by_default_and_mapped_on_request() {
        let (_, options, rest) = operator_original_serve(&args(&[])).unwrap();
        // Windows offers only the mapped form, so it is also the default there.
        assert_eq!(
            options.expert_source,
            if cfg!(windows) {
                leleka_runtime::backend::ExpertSource::Mapped
            } else {
                leleka_runtime::backend::ExpertSource::Resident
            }
        );
        assert!(rest.is_empty());
        let (_, options, rest) = operator_original_serve(&args(&[
            "--expert-source",
            "mapped",
            "--kar-archive-file",
            "/a.kar",
            "--kar-provenance",
            "/a.json",
        ]))
        .unwrap();
        assert_eq!(
            options.expert_source,
            leleka_runtime::backend::ExpertSource::Mapped
        );
        assert_eq!(
            rest,
            args(&[
                "--kar-archive-file",
                "/a.kar",
                "--kar-provenance",
                "/a.json"
            ])
        );
        for bad in [
            args(&["--expert-source"]),
            args(&["--expert-source", "copy"]),
            args(&["--expert-source", "mapped", "--expert-source", "resident"]),
        ] {
            assert!(operator_original_serve(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_four_options_are_consumed_and_everything_else_passes_through_unchanged() {
        let input = args(&[
            "--backend-mode",
            "original",
            "--original-prefill-capacity",
            "1024",
            "--mtp-rt-dir",
            "/sanitized/mtp",
            "--spec-min-p",
            "0.25",
            "--prompt-cache",
            "6",
            "--prompt-cache-every",
            "4096",
            "--prompt-cache-root",
            "1024",
            "--turn-token",
            "-1",
            OPTIMIZED_FLAG,
            "--kar-archive",
            "/sanitized/a",
            "--kar-staging",
            "/sanitized/s",
            PUBLIC_EVALUATION_OUTPUT_FLAG,
            "/sanitized/out",
        ]);
        let (mode, options, rest) = operator_original_serve(&input).unwrap();
        assert_eq!(mode, Some(OriginalServeMode::Original));
        assert_eq!(options.mode, OriginalServeMode::Original);
        assert_eq!(options.prefill_capacity, Some(1024));
        assert_eq!(
            options.mtp_rt_directory,
            Some(PathBuf::from("/sanitized/mtp"))
        );
        assert_eq!(options.spec_min_p, 0.25);
        assert_eq!(
            (
                options.prompt_cache,
                options.prompt_cache_every,
                options.prompt_cache_root,
                options.turn_token
            ),
            (6, 4096, 1024, None)
        );
        assert_eq!(
            rest,
            args(&[
                OPTIMIZED_FLAG,
                "--kar-archive",
                "/sanitized/a",
                "--kar-staging",
                "/sanitized/s",
                PUBLIC_EVALUATION_OUTPUT_FLAG,
                "/sanitized/out"
            ])
        );
    }

    #[test]
    fn kv_format_and_resident_window_are_consumed() {
        let (_, options, rest) =
            operator_original_serve(&args(&["--kv", "int8", "--kv-resident", "20480"])).unwrap();
        assert_eq!(
            options.kv_format,
            Some(leleka_runtime::memory_plan::KvFormat::Int8)
        );
        assert_eq!(options.kv_resident, Some(20_480));
        assert!(rest.is_empty());
        // parsed here, refused by the stack (no sealed owner): the Original spellings
        let (_, options, _) = operator_original_serve(&args(&["--kv", "q4"])).unwrap();
        assert_eq!(
            options.kv_format,
            Some(leleka_runtime::memory_plan::KvFormat::Q4_0)
        );
    }

    #[test]
    fn nothing_given_means_no_mode_and_default_options() {
        let (mode, options, rest) = operator_original_serve(&[]).unwrap();
        assert_eq!(mode, None);
        assert_eq!(options.mode, OriginalServeMode::Auto);
        assert!(options.prefill_capacity.is_none() && options.mtp_rt_directory.is_none());
        assert!(rest.is_empty());
    }

    #[test]
    fn operands_are_never_scanned_for_options() {
        // a source operand that spells an option stays an operand of its tuple
        let opaque = args(&[
            "--kar-archive",
            BACKEND_MODE_FLAG,
            "--kar-staging",
            "/sanitized/s",
        ]);
        let (mode, _, rest) = operator_original_serve(&opaque).unwrap();
        assert_eq!(mode, None);
        assert_eq!(rest, opaque);
    }

    #[test]
    fn malformed_and_duplicate_options_are_refused() {
        for bad in [
            args(&["--backend-mode"]),
            args(&["--backend-mode", "fast"]),
            args(&["--backend-mode", "auto", "--backend-mode", "auto"]),
            args(&["--original-prefill-capacity", "many"]),
            args(&[
                "--original-prefill-capacity",
                "1",
                "--original-prefill-capacity",
                "2",
            ]),
            args(&["--spec-min-p", "x"]),
            args(&["--prompt-cache", "-1"]),
            args(&["--prompt-cache", "6", "--prompt-cache", "6"]),
            args(&["--turn-token", "x"]),
            args(&["--mtp-rt-dir"]),
            args(&["--kv", "int4"]),
            args(&["--kv", "int8", "--kv", "int8"]),
            args(&["--kv-resident", "-1"]),
            args(&["--kv-resident", "1", "--kv-resident", "2"]),
            args(&["--unpaired"]),
        ] {
            assert!(operator_original_serve(&bad).is_err(), "{bad:?}");
        }
    }
}

/// Extract only the explicit fixture output pair. Existing source/profile pairs
/// remain opaque four-item tuples; no operand can be interpreted as a flag.
fn operator_public_evaluation_output(
    args: &[String],
) -> Result<(Option<PathBuf>, Vec<String>), &'static str> {
    let mut output = None;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0usize;
    while offset < args.len() {
        if args[offset] == PUBLIC_EVALUATION_OUTPUT_FLAG {
            if output.is_some() {
                return Err("duplicate_public_evaluation_output");
            }
            let path = args
                .get(offset + 1)
                .ok_or("public_evaluation_output_required")?;
            output = Some(PathBuf::from(path));
            offset += 2;
        } else if [
            ADAPTIVE_SLOTS_FLAG,
            RESIDENT_OWNERS_FLAG,
            RETAINED_SCRATCH_FLAG,
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
        ]
        .contains(&args[offset].as_str())
        {
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("invalid_operator_source_pairs")?,
            );
            offset = end;
        }
    }
    Ok((output, ordinary))
}
