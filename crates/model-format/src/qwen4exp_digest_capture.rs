//! Provisional transport: deliberately no byte accessor, source certificate,
//! Clone, or model view. Only the genuine model's bank boundary consumes it.
use super::*;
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
#[path = "qwen4exp_digest_capture/impl_provisionalexpertsource.rs"]
mod impl_provisionalexpertsource;
#[allow(unused_imports)]
pub use impl_provisionalexpertsource::*;
#[path = "qwen4exp_digest_capture/impl_qwen4expartifact.rs"]
mod impl_qwen4expartifact;
#[allow(unused_imports)]
pub use impl_qwen4expartifact::*;
#[path = "qwen4exp_digest_capture/impl_provisionalexpertsource_2.rs"]
mod impl_provisionalexpertsource_2;
#[allow(unused_imports)]
pub use impl_provisionalexpertsource_2::*;
#[path = "qwen4exp_digest_capture/impl_provisionalexpertsource_3.rs"]
mod impl_provisionalexpertsource_3;
#[allow(unused_imports)]
pub use impl_provisionalexpertsource_3::*;
