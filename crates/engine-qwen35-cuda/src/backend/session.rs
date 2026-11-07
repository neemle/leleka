//! The resident numeric prefix kept between generations.
use super::*;

/// One actual successful resident numeric prefix. Actor/model lifetime is
/// the lifecycle fence; LoadedModel adds handle/mode/config identity.
pub(super) struct PrefixSession<'driver> {
    pub(super) loaded: LoadedModel,
    pub(super) session: QwenSession<'driver>,
    pub(super) continuation: MtpContinuation,
}
pub(super) struct MtpContinuation {
    pub(super) decoder: MtpDecoder,
    pub(super) product: TargetStepProduct,
    /// Exactly target-committed IDs, never a speculative or merely emitted ID.
    pub(super) tokens: Vec<u32>,
}
pub(super) fn append_compatible(committed: &[u32], incoming: &[u32]) -> bool {
    !committed.is_empty()
        && committed.len() as u64 <= crate::qwen_forward::contract::serving_cells()
        && incoming.len() as u64 <= crate::qwen_forward::contract::serving_cells()
        && incoming.starts_with(committed)
}

/// The gates a terminal must pass before its continuation may be kept (see `terminal_admit`).
#[derive(Clone, Copy)]
pub(super) struct TerminalGates {
    pub(super) completed: bool,
    pub(super) published: bool,
    pub(super) cancelled: bool,
    pub(super) shutdown: bool,
    pub(super) closed: bool,
    pub(super) ready: bool,
}

/// Completion is the conjunction of numeric success, bounded terminal queue
/// publication and a still-live serving lifecycle. Failed gates drop ownership.
pub(super) fn terminal_admit<T>(candidate: Option<T>, gates: TerminalGates) -> Option<T> {
    let TerminalGates { completed, published, cancelled, shutdown, closed, ready } = gates;
    candidate.filter(|_| completed && published && !cancelled && !shutdown && !closed && ready)
}
