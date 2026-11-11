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
mod original_serve_parser;
use original_serve_parser::*;
mod backend_choice;
use backend_choice::*;
mod help;
use help::HELP;
mod selection;
use selection::*;
mod startup;
use startup::*;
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

type Failure = Box<dyn std::error::Error>;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let (verify_only, sparse_extents) = take_verification_flags(&mut args)?;
    if args.as_slice() == ["--help"] {
        println!("{HELP}");
        return Ok(());
    }
    let operator = parse_operator(&args, sparse_extents)?;
    if verify_only {
        return verify_sources(operator.config);
    }
    let (address, token) = (operator.address, operator.token.clone());
    serve(start_backend(operator)?, token, address).await
}

fn verify_sources(config: NativeBackendConfig) -> Result<(), Failure> {
    verify_sources_only(config).map_err(|error| {
        eprintln!("leleka-inference: {}", error.message);
        "source_verification_failed".into()
    })
}

async fn serve(
    backend: Box<dyn leleka_backend_api::Backend>,
    token: String,
    address: SocketAddr,
) -> Result<(), Failure> {
    let server = RuntimeServer::new(backend, token)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    // Transport starts closed for model admission. Loading is an explicit typed
    // lifecycle command; successful configuration parsing is never model ready.
    server.serve(listener, stop_signal()).await?;
    Ok(())
}
