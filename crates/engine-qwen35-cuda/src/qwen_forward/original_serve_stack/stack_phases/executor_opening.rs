//! How the prompt executor and its MTP drafter are opened.

use super::{MTP_RESIDENT_CELLS, OriginalMtpRequest, StackConfig};

/// How the prompt executor and its MTP drafter are opened: the stack config, the verifier's widest window and the
/// drafter request derived from them.
pub(super) struct ExecutorOpening<'a> {
    pub(super) config: &'a StackConfig,
    pub(super) verifier_max_t: usize,
    pub(super) request: OriginalMtpRequest,
}
impl<'a> ExecutorOpening<'a> {
    /// The opening for a verifier of window width `verifier_max_t`; `coupled` is whether the policy is coupled.
    pub(super) fn new(config: &'a StackConfig, verifier_max_t: usize, coupled: bool) -> Self {
        let request = OriginalMtpRequest::ring_int8(verifier_max_t, config.capacity, coupled, MTP_RESIDENT_CELLS);
        Self { config, verifier_max_t, request }
    }
}
