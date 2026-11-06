//! Native and explicitly selected experimental CUDA owner actor.
//! CUDA owners and borrowed buffers remain ordinary locals on that thread.
pub(crate) use leleka_engine_core::prompt as original_prompt;
#[path = "backend_original_serve.rs"]
mod original_serve;
use crate::experimental::{self as experimental_modes, ExperimentalConfig};
use crate::model_binding::kar_expert_source::KarExpertSource;
pub use crate::model_binding::kar_expert_source::{
    KarArchiveRef, KarExpertLevels, KarExpertSourceConfig,
};
pub use crate::model_binding::qwen4exp_kar_ple::InheritedKarArchive;
pub use original_serve::{
    ExpertSource, OriginalServeChoice, OriginalServeMode, OriginalServeOptions, PrefixCacheOptions,
    PrefixTail,
};
#[path = "backend_measurement.rs"]
mod measurement;
use crate::{
    conversation::resident::{ResidentConversations, ResidentPolicy},
    model_binding::qwen4exp_input::{InputBindingError, InputConstants, ModelBinding},
    qwen_forward::{
        contract::{Dimension, Position, TokenId},
        dense_weight_cache::DenseWeightCache,
        executor::{QwenForward, TargetStepProduct},
        kar_ple_cache::KarPleCache,
        moe_weight_cache::MoeWeightCache,
        mtp_decode::{MtpDecoder, MtpWindowError, MtpWindowSpec},
        output::OutputStage,
        session::QwenSession,
    },
};
use leleka_backend_api::{
    BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    ContractError, ErrorCode, FinishReason, GenerationEvent, GenerationRequest, GenerationSink,
    GenerationStream, GenerationTerminal, InferenceMode, LOAD_CONFIG_VERSION, LoadedModel,
    ModelDescriptor, RecentIds, RuntimeConfig, SupportedModelTuple, Usage,
};
use leleka_cuda_driver::Driver;
use leleka_obs::time::{Clock, SystemClock};
use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
use leleka_tokenizer::Tokenizer;
pub use measurement::{
    CacheCounts, EvaluationMeasurement, EvaluationObserver, MeasurementFailure, WindowWitness,
};
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};
mod config;
pub use config::*;
mod spawn;
pub use spawn::*;
mod spawn_optimized;
pub use spawn_optimized::*;
mod spawn_original;
pub use spawn_original::*;
mod family;
pub use family::{Qwen35Cuda, Qwen35CudaStart};
mod sources;
pub use sources::*;
mod proxy;
use proxy::*;
mod owner;
use owner::*;
mod load;
use load::*;
mod load_admit;
use load_admit::*;
mod load_sources;
use load_sources::*;
mod load_identity;
use load_identity::*;
mod load_bind;
use load_bind::*;
mod load_cuda;
use load_cuda::*;
mod load_weights;
use load_weights::*;
mod load_moe;
use load_moe::*;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod load_moe_gates;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use load_moe_gates::*;
mod serve_loop;
use serve_loop::*;
mod serve_generate;
use serve_generate::*;
mod serve_report;
use serve_report::*;
mod serve_run;
use serve_run::*;
mod serve_close;
use serve_close::*;
mod validate;
use validate::*;
mod digests;
use digests::*;
mod probes;
use probes::*;
mod request;
use request::*;
mod session;
use session::*;
mod generate;
use generate::*;
mod generate_mtp;
use generate_mtp::*;
mod utf8;
use utf8::*;
mod errors;
use errors::*;

#[cfg(test)]
mod clock_tests;
#[cfg(test)]
mod lifecycle_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "gpu_proofs/backend_measurement_sdet.rs"]
mod backend_measurement_sdet;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/combined_prefix_numeric.rs"]
mod combined_prefix_numeric;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/combined_prefix_numeric_sdet.rs"]
mod combined_prefix_numeric_sdet;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/backend_original_serve_arms.rs"]
mod original_serve_arms;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/backend_original_serve_laptop.rs"]
mod original_serve_laptop;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/backend_original_serve_memory_smoke.rs"]
mod original_serve_memory_smoke;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/backend_original_serve_prefix_smoke.rs"]
mod original_serve_prefix_smoke;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "backend_original_serve_replay.rs"]
mod original_serve_replay;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/backend_original_serve_smoke.rs"]
mod original_serve_smoke;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/backend_original_serve_ttft.rs"]
mod original_serve_ttft;
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/singleload_proof.rs"]
mod singleload_proof;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/resident_mmq_model_proof.rs"]
mod resident_mmq_model_proof;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/native_resident_mmq_model_proof.rs"]
mod native_resident_mmq_model_proof;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/layer0_native_mmq_proof.rs"]
mod layer0_native_mmq_proof;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gpu_proofs/combined_changed_boundary_proof.rs"]
mod combined_changed_boundary_proof;

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "gpu_proofs/native_down_public_pair.rs"]
mod native_down_public_pair;

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "gpu_proofs/native_down_candidate_only.rs"]
mod native_down_candidate_only;

#[cfg(test)]
mod digests_golden;
#[cfg(test)]
mod load_tests;
#[cfg(test)]
mod profile_tests;

#[cfg(test)]
mod streamed_spill_policy_tests {
    use super::*;
    #[test]
    fn streamed_spill_identity_is_distinct_and_binds_actual_mode_and_profile() {
        let old = queued_owners_execution_digest("sanitized-bound-mode", RANKED_EXPERT_PROFILE_SHA);
        let new =
            streamed_spill_execution_digest("sanitized-bound-mode", RANKED_EXPERT_PROFILE_SHA);
        assert_ne!(old, new);
        assert_ne!(
            new,
            streamed_spill_execution_digest("different-bound-mode", RANKED_EXPERT_PROFILE_SHA)
        );
        assert_ne!(
            new,
            streamed_spill_execution_digest("sanitized-bound-mode", "different-profile")
        );
        assert_eq!(
            new,
            streamed_spill_execution_digest("sanitized-bound-mode", RANKED_EXPERT_PROFILE_SHA)
        );
        assert_ne!(STREAMED_SPILL_EXECUTION, QUEUED_OWNERS_EXECUTION);
    }
}

#[cfg(test)]
mod retained_scratch_policy_tests {
    use super::*;
    #[test]
    fn retained_scratch_identity_distinctly_binds_bound_mode_profile_and_eager_owners() {
        let new = retained_scratch_execution_digest("sanitized", RANKED_EXPERT_PROFILE_SHA);
        assert_ne!(
            new,
            streamed_spill_execution_digest("sanitized", RANKED_EXPERT_PROFILE_SHA)
        );
        assert_ne!(
            new,
            retained_scratch_execution_digest("other", RANKED_EXPERT_PROFILE_SHA)
        );
        assert_ne!(new, retained_scratch_execution_digest("sanitized", "other"));
        assert_eq!(
            new,
            retained_scratch_execution_digest("sanitized", RANKED_EXPERT_PROFILE_SHA)
        );
    }
}
