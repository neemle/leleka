//! Linux CUDA inference process. Operator-owned artifact paths never enter RPCs.
mod arguments;
use arguments::*;
mod execution;
use execution::*;
mod sources;
use sources::*;
mod streamed_spill;
use streamed_spill::*;
mod retained_scratch;
use retained_scratch::*;
mod resident_owners;
use resident_owners::*;
mod adaptive_slots;
use adaptive_slots::*;
mod original_serve;
use original_serve::*;
mod evaluation_output;
use evaluation_output::*;

use leleka_engine_core::family::spawn;
use leleka_runtime::backend::{
    InheritedKarArchive, NativeBackendConfig, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, Qwen35Cuda, Qwen35CudaStart, RankedExpertProfileSource,
    original_serve_choice, set_archive_attested, set_verify_stamps,
    spawn_backend_experimental_native_integer_iq3_windowed256_retained_gr,
    spawn_backend_experimental_optimized_windowed256,
    spawn_backend_experimental_optimized_windowed256_adaptive_slots,
    spawn_backend_experimental_optimized_windowed256_queued_owners,
    spawn_backend_experimental_optimized_windowed256_resident_owners,
    spawn_backend_experimental_optimized_windowed256_retained_scratch,
    spawn_backend_experimental_optimized_windowed256_streamed_spill,
    spawn_backend_observed_experimental_optimized_windowed256_adaptive_slots, verify_sources_only,
};
use std::{net::SocketAddr, path::PathBuf};
use strata_desktop_core::runtime_rpc::RuntimeServer;
#[path = "../../evaluation_measurement.rs"]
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
