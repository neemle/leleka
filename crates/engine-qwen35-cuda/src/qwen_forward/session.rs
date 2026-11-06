//! Single-owner Qwen step transaction. State is private and only published by
//! `commit` after the executor has completed every stage successfully.
#![allow(dead_code)]

use super::contract::{Dimension, Error, LayerId, Position, Result, Stage, TokenId, TokenLayer};
pub(super) use super::gdn::GdnPrior;
use super::gdn::{GdnOwner, GdnPending};
use super::gr::InjectedResidual;
use super::input::{InputReady, PleOwner, PlePending, PlePrior};
use super::output::{FiniteLogits, greedy};
pub(super) use super::qsa_index::QsaPrior as QsaIndexPrior;
use super::qsa_index::{QsaOwner, QsaPending};
use crate::model_binding::qwen4exp_input::{BindingIdentity, BoundLayerKind, GrRole, ModelBinding};
use leleka_cuda_driver::Context;
use std::{rc::Rc, thread::ThreadId};

const STATE_CAPACITY: usize = 48;

#[path = "session_checkpoint.rs"]
mod checkpoint;
pub(in crate::qwen_forward) use checkpoint::TargetStepOrigin;

#[path = "session_chunk.rs"]
pub(in crate::qwen_forward) mod chunk;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "session_original_prompt.rs"]
pub(in crate::qwen_forward) mod original_prompt;

// Publication of a verified Original window (the native verifier's accepted-prefix commit).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "session_original_verified.rs"]
pub(in crate::qwen_forward) mod original_verified;

/// A transaction exclusively borrows its session. Dropping it is rollback:
/// no committed session field is changed until `commit`.
pub(super) struct QwenStepTxn<'session, 'driver> {
    session: &'session mut QwenSession<'driver>,
    token: TokenId,
    position: Position,
    binding: BindingIdentity,
    _owner: Rc<()>,
    // Allocated only by the experimental retained handoff, once per begin.
    residual_handoff: std::cell::OnceCell<Rc<()>>,
    owner_thread: ThreadId,
    input: Option<Rc<InputReady>>,
    ple_prior: Option<PlePrior>,
    ple_pending: Option<PlePending>,
    gdn_priors: [Option<GdnPrior>; STATE_CAPACITY],
    gdn_pending: [Option<GdnPending>; STATE_CAPACITY],
    qsa_priors: [Option<QsaIndexPrior>; STATE_CAPACITY],
    qsa_pending: [Option<QsaPending>; STATE_CAPACITY],
    completed_layers: u32,
    forward_output: Option<TokenId>,
    prefill_finished: bool,
}

pub(crate) struct QwenSession<'driver> {
    binding: BindingIdentity,
    owner: Rc<()>,
    owner_thread: ThreadId,
    predecessors: [i32; 2],
    next_position: u64,
    cuda: Option<Rc<Context<'driver>>>,
    checkpoint_generation: u64,
    cuda_failed: bool,
    layer_count: u32,
    ple_required: bool,
    ple_owner: PleOwner,
    ple_state: Option<PlePrior>,
    gdn_layers: [bool; STATE_CAPACITY],
    gdn_owner: GdnOwner,
    gdn_states: [Option<GdnPrior>; STATE_CAPACITY],
    qsa_layers: [bool; STATE_CAPACITY],
    qsa_owner: QsaOwner,
    qsa_states: [Option<QsaIndexPrior>; STATE_CAPACITY],
    /// While the native verifier owns the recurrent state of a decode phase, the session publishes only
    /// the cheap lineage (position, predecessors, resident QSA witnesses) per committed round. The GDN and
    /// PLE host priors then stay at this position until `publish_original_resident_state` reads the
    /// verifier's canonical image back once; `None` means they are in step with `next_position`.
    state_lag: Option<u64>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    resident_qsa_states:
        [Option<super::qsa_index::prompt_device::resident_device::ResidentQsaPrior<'driver>>; STATE_CAPACITY],
}

/// Test-only retained immutable numerical content, not a restore capability.
/// No Debug implementation: failed comparisons must never dump model tensors.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) struct ResetReplaySnapshot {
    binding: BindingIdentity,
    predecessors: [i32; 2],
    next_position: u64,
    layer_count: u32,
    ple_required: bool,
    ple: Option<PlePrior>,
    gdn_layers: [bool; STATE_CAPACITY],
    gdn: [Option<GdnPrior>; STATE_CAPACITY],
    qsa_layers: [bool; STATE_CAPACITY],
    qsa: [Option<QsaIndexPrior>; STATE_CAPACITY],
}

#[cfg(test)]
mod tests;

mod impl_qwensession;
mod impl_qwensteptxn;
mod impl_resetreplaysnapshot;
