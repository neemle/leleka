//! Provisional transport: deliberately no byte accessor, source certificate,
//! Clone, or model view. Only the genuine model's bank boundary consumes it.
use super::{
    BANKS, BTreeMap, BTreeSet, Bank, BankDescriptor, BindingError, Cell, Error, FUTURE_HEADROOM, LayerRole,
    PINNED_IDENTITIES, Qwen4ExpArtifact, Rc, ResidentExpertBank, ResidentExpertSourceError, ResidentExpertSourceReport,
    ResolvedTensor, SOURCE_CAP, TensorIndex, TensorRole, VerifiedGgufFile, checked_descriptor, expert_roles, gguf,
    retention_metadata_bytes, size_of, slot,
};
#[cfg(any(target_os="linux", windows, not(any(target_os="linux",windows))))]
use super::memory_available;
#[cfg(target_os="linux")]
use super::Read;
use std::{fs::File, path::Path};

const RETAINED_KAR_BYTES: u64 = 55_295_529_472;
const FUTURE_MTP_BYTES: usize = 823_889_723;
const FUTURE_PROFILE_BYTES: usize = 196_632;
const FUTURE_METADATA_BYTES: usize = 16 * 1024 * 1024;
const FUTURE_OWNERS: usize = FUTURE_MTP_BYTES + FUTURE_PROFILE_BYTES + FUTURE_METADATA_BYTES;

struct CapturedTensor {
    descriptor: BankDescriptor,
    bytes: Box<[u8]>,
    charged_bytes: usize,
    covered: usize,
}

/// No bytes are available through this type. Drop discards provisional owners.
/// Adoption must be called at the existing bank boundary, AFTER the caller's
/// unchanged KAR/provenance/MTP/profile gates; it does not certify those gates.
pub struct ProvisionalExpertSource {
    cells: Vec<CapturedTensor>,
    banks: Vec<Bank>,
    error: Option<ResidentExpertSourceError>,
    source: Option<u64>,
    charged: usize,
    source_bytes: usize,
    observed: usize,
    incremental: Option<IncrementalCapture>,
}

struct IncrementalTensor {
    descriptor: BankDescriptor,
    bytes: Vec<u8>,
    charged_bytes: usize,
    covered: usize,
}
struct IncrementalCapture {
    cells: Vec<IncrementalTensor>,
    #[cfg(test)]
    test_available: Option<usize>,
}
#[cfg(test)]
#[path = "qwen4exp_digest_capture_incremental_sdet.rs"]
mod incremental_sdet;

#[path = "qwen4exp_digest_capture/capture_admit.rs"]
mod capture_admit;
#[allow(unused_imports)]
pub use capture_admit::*;
#[path = "qwen4exp_digest_capture/provisional_expert_source.rs"]
mod provisional_expert_source;
#[allow(unused_imports)]
pub use provisional_expert_source::*;
#[path = "qwen4exp_digest_capture/qwen4_exp_artifact.rs"]
mod qwen4_exp_artifact;
#[allow(unused_imports)]
pub use qwen4_exp_artifact::*;
#[path = "qwen4exp_digest_capture/provisional_expert_source_incremental.rs"]
mod provisional_expert_source_incremental;
#[allow(unused_imports)]
pub use provisional_expert_source_incremental::*;
#[path = "qwen4exp_digest_capture/provisional_expert_source_test_hooks.rs"]
mod provisional_expert_source_test_hooks;
#[allow(unused_imports)]
pub use provisional_expert_source_test_hooks::*;
