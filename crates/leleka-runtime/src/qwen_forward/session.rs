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

impl<'driver> QwenStepTxn<'_, 'driver> {
    pub(super) fn token(&self) -> TokenId {
        self.token
    }

    pub(super) fn position(&self) -> Position {
        self.position
    }

    // Private actual transaction identity for a retained GR scratch handoff.
    // Numeric/token equality after rollback can never recreate this owner.
    pub(super) fn residual_handoff_owner(&self) -> Result<Rc<()>> {
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        Ok(Rc::clone(self.residual_handoff.get_or_init(|| Rc::new(()))))
    }

    pub(super) fn validate_projection_branch(&self, origin: &TargetStepOrigin) -> Result<()> {
        self.check_owner()?;
        origin.validate_projection_branch(self.session)
    }

    pub(super) fn validate_binding(&self, binding: &BindingIdentity) -> Result<()> {
        self.check_owner()?;
        if !self.binding.matches(binding) || !self.session.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Borrow the session's actual device owner after transaction identity
    /// checks. Returned buffers remain bounded by this Context borrow.
    pub(super) fn cuda_context(&self) -> Result<&Context<'driver>> {
        self.validate_binding(&self.session.binding)?;
        if self.session.cuda_failed {
            return Err(Error::CudaExecution);
        }
        self.session
            .cuda
            .as_deref()
            .ok_or(Error::Unsupported(Stage::Session))
    }

    /// Validate the complete bounded identities before any input artifact row
    /// is read. Positions are strictly sequential within a session.
    pub(super) fn validate_input(&self, token: TokenId, position: Position) -> Result<()> {
        self.check_owner()?;
        if self.token != token || self.position != position {
            return Err(Error::IdentityMismatch);
        }
        if position.get() != self.session.next_position {
            return Err(Error::InvalidPosition);
        }
        Ok(())
    }

    /// Two committed predecessors in oldest-first order, with -1 denoting a
    /// missing token. The current token is not included.
    pub(super) fn input_predecessors(&self) -> Result<[i32; 2]> {
        self.check_owner()?;
        Ok(self.session.predecessors)
    }

    /// Retain fully validated input privately until all forward stages and
    /// output checks succeed. It never updates committed history.
    pub(super) fn stage_input(&mut self, input: InputReady) -> Result<Rc<InputReady>> {
        self.check_owner()?;
        self.validate_binding(input.binding_identity())?;
        self.validate_input(input.token(), input.position())?;
        if self.input.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let input = Rc::new(input);
        self.input = Some(Rc::clone(&input));
        Ok(input)
    }

    pub(super) fn input(&self) -> Result<Rc<InputReady>> {
        self.check_owner()?;
        self.input
            .as_ref()
            .map(Rc::clone)
            .ok_or(Error::Unsupported(Stage::Input))
    }

    fn ple_layer(&self) -> Result<LayerId> {
        self.check_owner()?;
        if !self.session.ple_required {
            return Err(Error::InvalidLayer);
        }
        LayerId::new(1, Dimension::new(u64::from(self.session.layer_count))?)
    }

    /// PLE history is an immutable producer snapshot. A zero history is only
    /// allowed before the first committed token of a fresh or reset session.
    pub(super) fn ple_prior(&mut self) -> Result<PlePrior> {
        self.ple_layer()?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.ple_prior.is_none() {
            let prior = match &self.session.ple_state {
                Some(prior) => prior.clone(),
                None if self.position.get() == 0 => {
                    PlePrior::zero(self.binding.clone(), &self.session.ple_owner)?
                }
                None => return Err(Error::IdentityMismatch),
            };
            prior.validate(&self.binding, &self.session.ple_owner, self.position)?;
            self.ple_prior = Some(prior);
        }
        self.ple_prior.clone().ok_or(Error::IdentityMismatch)
    }

    pub(super) fn validate_ple_prior(&self, prior: &PlePrior) -> Result<()> {
        self.ple_layer()?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        prior.validate(&self.binding, &self.session.ple_owner, self.position)?;
        if !self
            .ple_prior
            .as_ref()
            .is_some_and(|current| current.same_state(prior))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(super) fn stage_ple(&mut self, prior: &PlePrior, pending: PlePending) -> Result<()> {
        self.validate_ple_prior(prior)?;
        pending.validate(
            prior,
            TokenLayer::new(self.token, self.position, self.ple_layer()?),
        )?;
        if self.ple_pending.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.ple_pending = Some(pending);
        Ok(())
    }

    fn gdn_slot(&self, layer: LayerId) -> Result<usize> {
        self.check_owner()?;
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(self.session.layer_count))?,
        )?;
        let index = layer.get() as usize;
        if expected != layer || index >= STATE_CAPACITY || !self.session.gdn_layers[index] {
            return Err(Error::InvalidLayer);
        }
        Ok(index)
    }

    pub(super) fn gdn_prior(&mut self, layer: LayerId) -> Result<GdnPrior> {
        let index = self.gdn_slot(layer)?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.gdn_priors[index].is_none() {
            let prior = match &self.session.gdn_states[index] {
                Some(prior) => prior.clone(),
                None if self.position.get() == 0 => {
                    GdnPrior::zero(self.binding.clone(), &self.session.gdn_owner, layer)?
                }
                None => return Err(Error::IdentityMismatch),
            };
            prior.validate(&self.binding, &self.session.gdn_owner, layer, self.position)?;
            self.gdn_priors[index] = Some(prior);
        }
        Ok(self.gdn_priors[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .clone())
    }

    pub(super) fn validate_gdn_prior(&self, prior: &GdnPrior, layer: LayerId) -> Result<()> {
        let index = self.gdn_slot(layer)?;
        self.validate_binding(&self.session.binding)?;
        prior.validate(&self.binding, &self.session.gdn_owner, layer, self.position)?;
        if !self.gdn_priors[index]
            .as_ref()
            .is_some_and(|current| current.same_state(prior))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(super) fn stage_gdn(&mut self, prior: &GdnPrior, pending: GdnPending) -> Result<()> {
        let layer = pending.layer();
        self.validate_gdn_prior(prior, layer)?;
        pending.validate(prior, TokenLayer::new(self.token, self.position, layer))?;
        let index = self.gdn_slot(layer)?;
        if self.gdn_pending[index].is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.gdn_pending[index] = Some(pending);
        Ok(())
    }

    fn qsa_slot(&self, layer: LayerId) -> Result<usize> {
        self.check_owner()?;
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(self.session.layer_count))?,
        )?;
        let index = layer.get() as usize;
        if expected != layer || index >= STATE_CAPACITY || !self.session.qsa_layers[index] {
            return Err(Error::InvalidLayer);
        }
        Ok(index)
    }

    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(super) fn native_qsa_prior(&mut self,layer:LayerId,
        kv:&leleka_cuda_driver::QsaPromptKv<'_>)->Result<QsaIndexPrior> {
        kv.validate_context(self.cuda_context()?).map_err(super::qsa_index::driver_error)?;
        let index=self.qsa_slot(layer)?;
        let prior=self.qsa_prior(layer)?;
        if !prior.has_native_kv() {
            // Only the genuine empty current session can create its initial
            // snapshot from this real KV owner. Existing FP16 state never migrates.
            if self.position.get()!=0 || prior.next_position()!=0
                || self.session.qsa_states[index].is_some() || self.qsa_pending[index].is_some()
            {return Err(Error::IdentityMismatch);}
            self.qsa_priors[index]=Some(QsaIndexPrior::empty_native(self.binding.clone(),
                &self.session.qsa_owner,layer,kv)?);
        }
        let prior=self.qsa_priors[index].as_ref().ok_or(Error::IdentityMismatch)?.clone();
        self.validate_qsa_prior(&prior,layer)?;
        prior.native_snapshot(kv)?;Ok(prior)
    }

    pub(super) fn qsa_prior(&mut self, layer: LayerId) -> Result<QsaIndexPrior> {
        let index = self.qsa_slot(layer)?;
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if self.session.resident_qsa_states[index].is_some(){return Err(Error::Unsupported(Stage::QsaIndex));}
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.qsa_priors[index].is_none() {
            let prior = match &self.session.qsa_states[index] {
                Some(prior) => prior.clone(),
                None if self.position.get() == 0 => {
                    QsaIndexPrior::empty(self.binding.clone(), &self.session.qsa_owner, layer)?
                }
                None => return Err(Error::IdentityMismatch),
            };
            prior.validate(&self.binding, &self.session.qsa_owner, layer, self.position)?;
            self.qsa_priors[index] = Some(prior);
        }
        Ok(self.qsa_priors[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .clone())
    }

    pub(super) fn validate_qsa_prior(&self, prior: &QsaIndexPrior, layer: LayerId) -> Result<()> {
        let index = self.qsa_slot(layer)?;
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if self.session.resident_qsa_states[index].is_some(){return Err(Error::Unsupported(Stage::QsaIndex));}
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        prior.validate(&self.binding, &self.session.qsa_owner, layer, self.position)?;
        if !self.qsa_priors[index]
            .as_ref()
            .is_some_and(|current| current.same_state(prior))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(super) fn stage_qsa(&mut self, prior: &QsaIndexPrior, pending: QsaPending) -> Result<()> {
        let layer = pending.layer();
        self.validate_qsa_prior(prior, layer)?;
        pending.validate(prior, TokenLayer::new(self.token, self.position, layer))?;
        let index = self.qsa_slot(layer)?;
        if self.qsa_pending[index].is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.qsa_pending[index] = Some(pending);
        Ok(())
    }

    /// Only a producer-owned completed FFN residual proves a layer complete.
    pub(super) fn mark_layer_complete(&mut self, residual: &InjectedResidual) -> Result<()> {
        self.validate_binding(&self.session.binding)?;
        let identity = residual.identity();
        residual.validate_origin(&self.binding, GrRole::Ffn(identity.layer().get()))?;
        self.validate_layer_completion(identity)?;
        self.completed_layers = self
            .completed_layers
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        Ok(())
    }

    fn validate_layer_completion(&self, identity: TokenLayer) -> Result<()> {
        self.validate_input(identity.token(), identity.position())?;
        if self.forward_output.is_some() || identity.layer().get() != self.completed_layers {
            return Err(Error::IdentityMismatch);
        }
        let layer = LayerId::new(
            u64::from(self.completed_layers),
            Dimension::new(u64::from(self.session.layer_count))?,
        )?;
        if layer != identity.layer() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Finite logits and greedy selection are required after every bound layer.
    pub(super) fn finish_forward(&mut self, logits: FiniteLogits) -> Result<TokenId> {
        self.validate_binding(&self.session.binding)?;
        if self.forward_output.is_some() || self.prefill_finished {
            return Err(Error::IdentityMismatch);
        }
        if self.completed_layers != self.session.layer_count || self.session.layer_count == 0 {
            return Err(Error::Unsupported(Stage::Executor));
        }
        logits.validate_for(&self.binding, self.token, self.position)?;
        let output = greedy(logits)?;
        self.forward_output = Some(output);
        Ok(output)
    }

    /// Known-next prefill completes all bound layers without manufacturing logits.
    /// Only the actual final FFN producer can certify this distinct completion.
    pub(super) fn finish_prefill(&mut self, residual: &InjectedResidual) -> Result<()> {
        self.validate_binding(&self.session.binding)?;
        if self.session.layer_count == 0
            || self.completed_layers != self.session.layer_count
            || self.forward_output.is_some()
            || self.prefill_finished
        {
            return Err(Error::Unsupported(Stage::Executor));
        }
        residual.validate_origin(&self.binding, GrRole::Ffn(self.session.layer_count - 1))?;
        let identity = residual.identity();
        self.validate_input(identity.token(), identity.position())?;
        if identity.layer().get() != self.session.layer_count - 1
            || residual.streams().len() != 10240
        {
            return Err(Error::IdentityMismatch);
        }
        if residual.streams().iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }
        self.prefill_finished = true;
        Ok(())
    }

    /// Publish the input token and advance exactly one position only after
    /// the session-owned executor callback has returned success. Kept private
    /// to this module so a stage cannot commit the shared transaction.
    fn commit(self, output: Option<TokenId>) -> Result<()> {
        self.check_owner()?;
        if output.is_none() && (self.session.layer_count == 0 || !self.prefill_finished) {
            return Err(Error::Unsupported(Stage::Executor));
        }
        if self.input.is_none() {
            return Err(Error::Unsupported(Stage::Input));
        }
        let next_position = self.position.get().checked_add(1).ok_or(Error::Overflow)?;
        let token = i32::try_from(self.token.get()).map_err(|_| Error::InvalidToken)?;
        let next_ple = if self.session.ple_required {
            let next = self
                .ple_pending
                .ok_or(Error::Unsupported(Stage::Input))?
                .into_prior();
            if next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            Some(next)
        } else {
            if self.ple_pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
            None
        };
        let mut next_states = self.session.gdn_states.clone();
        for (index, pending) in self.gdn_pending.into_iter().enumerate() {
            if self.session.gdn_layers[index] {
                let next = pending.ok_or(Error::Unsupported(Stage::Gdn))?.into_prior();
                if next.layer().get() as usize != index || next.next_position() != next_position {
                    return Err(Error::IdentityMismatch);
                }
                next_states[index] = Some(next);
            } else if pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        let mut next_qsa = self.session.qsa_states.clone();
        for (index, pending) in self.qsa_pending.into_iter().enumerate() {
            if self.session.qsa_layers[index] {
                let next = pending
                    .ok_or(Error::Unsupported(Stage::QsaIndex))?
                    .into_prior();
                if next.layer().get() as usize != index || next.next_position() != next_position {
                    return Err(Error::IdentityMismatch);
                }
                next_qsa[index] = Some(next);
            } else if pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        if self.session.layer_count > 0 {
            if self.completed_layers != self.session.layer_count {
                return Err(Error::Unsupported(Stage::Executor));
            }
            match output {
                // A token callback without a produced logits/argmax is a skipped
                // forward (Unsupported), distinct from a wrong callback token.
                Some(_) if !self.prefill_finished && self.forward_output.is_none() => {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                Some(value) if !self.prefill_finished && self.forward_output == Some(value) => {}
                None if self.prefill_finished && self.forward_output.is_none() => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        let session = self.session;
        session.complete_cuda()?;
        session.ple_state = next_ple;
        session.gdn_states = next_states;
        session.qsa_states = next_qsa;
        session.predecessors = [session.predecessors[1], token];
        session.next_position = next_position;
        Ok(())
    }

    fn check_owner(&self) -> Result<()> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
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
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    resident_qsa_states: [Option<super::qsa_index::prompt_device::resident_device::ResidentQsaPrior<'driver>>; STATE_CAPACITY],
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

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ResetReplaySnapshot {
    pub(crate) fn has_prefix(&self, next_position: u64, predecessors: [i32; 2]) -> bool {
        self.next_position == next_position && self.predecessors == predecessors
    }

    pub(crate) fn numeric_eq(&self, other: &Self) -> bool {
        let ple_equal = match (&self.ple, &other.ple) {
            (None, None) => true,
            (Some(a), Some(b)) => a.test_reset_replay_numeric_eq(b),
            _ => false,
        };
        self.binding.matches(&other.binding)
            && self.predecessors == other.predecessors
            && self.next_position == other.next_position
            && self.layer_count == other.layer_count
            && self.ple_required == other.ple_required
            && self.gdn_layers == other.gdn_layers
            && self.qsa_layers == other.qsa_layers
            && ple_equal
            && self
                .gdn
                .iter()
                .zip(other.gdn.iter())
                .all(|(a, b)| match (a, b) {
                    (None, None) => true,
                    (Some(a), Some(b)) => a.test_reset_replay_numeric_eq(b),
                    _ => false,
                })
            && self
                .qsa
                .iter()
                .zip(other.qsa.iter())
                .all(|(a, b)| match (a, b) {
                    (None, None) => true,
                    (Some(a), Some(b)) => a.test_reset_replay_numeric_eq(b),
                    _ => false,
                })
    }

    // Charge complete arrays even where immutable pages are physically shared.
    pub(crate) fn retained_bytes(&self) -> Option<usize> {
        let mut bytes = std::mem::size_of::<Self>();
        if let Some(ple) = &self.ple {
            bytes = bytes.checked_add(ple.test_reset_replay_payload_bytes()?)?;
        }
        for state in self.gdn.iter().flatten() {
            bytes = bytes.checked_add(state.test_reset_replay_payload_bytes()?)?;
        }
        for state in self.qsa.iter().flatten() {
            bytes = bytes.checked_add(state.test_reset_replay_payload_bytes()?)?;
        }
        Some(bytes)
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl QwenSession<'_> {
    pub(super) fn oracle_capture_committed(
        &self,
        binding: &ModelBinding,
        position: u64,
    ) -> Result<()> {
        let s = self.test_reset_replay_snapshot(binding)?;
        let prior = if position == 0 { [-1, 0] } else { [0, 1] };
        if position > 1
            || !s.has_prefix(position + 1, prior)
            || s.layer_count != 48
            || !s.ple_required
        {
            return Err(Error::IdentityMismatch);
        }
        let mut gdn = Vec::new();
        gdn.try_reserve_exact(36 * (786432 + 30720))
            .map_err(|_| Error::InputAllocation)?;
        let mut tails = Vec::new();
        let mut dead = Vec::new();
        let mut blocks = Vec::new();
        let mut gc = 0;
        let mut qc = 0;
        for index in 0..48 {
            if index % 4 != 3 {
                if !s.gdn_layers[index] || s.qsa_layers[index] {
                    return Err(Error::IdentityMismatch);
                }
                let state = s.gdn[index].as_ref().ok_or(Error::IdentityMismatch)?;
                if state.values().len() != 786432 || state.history().len() != 30720 {
                    return Err(Error::InvalidDimension);
                }
                gdn.extend_from_slice(state.values());
                gdn.extend_from_slice(state.history());
                gc += 1;
            } else {
                if !s.qsa_layers[index] || s.gdn_layers[index] {
                    return Err(Error::IdentityMismatch);
                }
                let state = s.qsa[index].as_ref().ok_or(Error::IdentityMismatch)?;
                let (k, v, pooled, tail, d) = state.oracle_capture_parts()?;
                super::oracle_capture::file_bytes(&format!("layer{index}.k.f16"), &k)?;
                super::oracle_capture::file_bytes(&format!("layer{index}.v.f16"), &v)?;
                super::oracle_capture::file_f32(&format!("layer{index}.pooled.f32"), &pooled)?;
                tails.extend_from_slice(&tail);
                dead.extend_from_slice(&d);
                // Original native append changes initialized -1 only upon completed block (pos 3).
                // Fixed prefixes 1/2 have no independent candidate block-pos storage; normalize metadata only.
                blocks.push((-1i32).to_le_bytes());
                qc += 1;
            }
        }
        if gc != 36 || qc != 12 {
            return Err(Error::InvalidDimension);
        }
        super::oracle_capture::file_f32("gdn_recurrence_conv.f32", &gdn)?;
        super::oracle_capture::file_f32(
            "ple_history.f32",
            s.ple
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .oracle_history(),
        )?;
        super::oracle_capture::file_f32("qsa_tail.f32", &tails)?;
        super::oracle_capture::file_f32("qsa_dead.f32", &dead)?;
        super::oracle_capture::file_bytes("qsa_block_pos.i32", &blocks.concat())?;
        super::oracle_capture::file_bytes("next_position.i64", &s.next_position.to_le_bytes())?;
        let tokens: [i32; 2] = [0, 1];
        super::oracle_capture::file_bytes(
            "tokens.i32",
            &tokens[..(position + 1) as usize]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        super::oracle_capture::file_bytes(
            "ple_prev.i32",
            &s.predecessors
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        Ok(())
    }
    pub(crate) fn test_reset_replay_snapshot(
        &self,
        binding: &ModelBinding,
    ) -> Result<ResetReplaySnapshot> {
        if self.owner_thread != std::thread::current().id()
            || !self.binding.matches(&binding.identity())
            || self.layer_count != binding.layer_count()
        {
            return Err(Error::IdentityMismatch);
        }
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        let position = Position::new(
            self.next_position,
            Dimension::new(u64::from(binding.input_constants().context_length()))?,
        )?;
        let layers = Dimension::new(u64::from(self.layer_count))?;
        match &self.ple_state {
            Some(state) if self.ple_required && self.next_position > 0 => {
                state.validate(&self.binding, &self.ple_owner, position)?;
            }
            None if self.next_position == 0 || !self.ple_required => {}
            _ => return Err(Error::IdentityMismatch),
        }
        for index in 0..STATE_CAPACITY {
            match &self.gdn_states[index] {
                Some(state) if self.gdn_layers[index] && self.next_position > 0 => {
                    state.validate(
                        &self.binding,
                        &self.gdn_owner,
                        LayerId::new(index as u64, layers)?,
                        position,
                    )?;
                }
                None if self.next_position == 0 || !self.gdn_layers[index] => {}
                _ => return Err(Error::IdentityMismatch),
            }
            match &self.qsa_states[index] {
                Some(state) if self.qsa_layers[index] && self.next_position > 0 => {
                    state.validate(
                        &self.binding,
                        &self.qsa_owner,
                        LayerId::new(index as u64, layers)?,
                        position,
                    )?;
                }
                None if self.next_position == 0 || !self.qsa_layers[index] => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        Ok(ResetReplaySnapshot {
            binding: self.binding.clone(),
            predecessors: self.predecessors,
            next_position: self.next_position,
            layer_count: self.layer_count,
            ple_required: self.ple_required,
            ple: self.ple_state.clone(),
            gdn_layers: self.gdn_layers,
            gdn: self.gdn_states.clone(),
            qsa_layers: self.qsa_layers,
            qsa: self.qsa_states.clone(),
        })
    }
}

impl<'driver> QwenSession<'driver> {
    pub(in crate::qwen_forward) fn note_mtp_failure(&mut self, error: &Error) {
        if *error == Error::CudaExecution {
            self.cuda_failed = true;
        }
    }

    pub(in crate::qwen_forward) fn finish_mtp_device(&mut self) -> Result<()> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        self.complete_cuda()
    }
    /// The legacy unbound constructor remains explicitly unavailable.
    pub(crate) fn new() -> Result<Self> {
        Err(Error::Unsupported(Stage::Session))
    }

    pub(crate) fn for_binding(binding: &ModelBinding) -> Self {
        Self {
            binding: binding.identity(),
            owner: Rc::new(()),
            owner_thread: std::thread::current().id(),
            predecessors: [-1, -1],
            next_position: 0,
            cuda: None,
            checkpoint_generation: 0,
            cuda_failed: false,
            layer_count: binding.layer_count(),
            ple_required: binding
                .ordered_layers()
                .get(1)
                .is_some_and(|d| d.index() == 1),
            ple_owner: PleOwner::new(),
            ple_state: None,
            gdn_layers: std::array::from_fn(|index| {
                binding
                    .ordered_layers()
                    .get(index)
                    .is_some_and(|d| d.index() as usize == index && d.kind() == BoundLayerKind::Gdn)
            }),
            gdn_owner: GdnOwner::new(),
            gdn_states: std::array::from_fn(|_| None),
            qsa_layers: std::array::from_fn(|index| {
                binding
                    .ordered_layers()
                    .get(index)
                    .is_some_and(|d| d.index() as usize == index && d.kind() == BoundLayerKind::Qsa)
            }),
            qsa_owner: QsaOwner::new(),
            qsa_states: std::array::from_fn(|_| None),
            state_lag: None,
            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
            resident_qsa_states: std::array::from_fn(|_|None),
        }
    }

    pub(in crate::qwen_forward) fn mtp_context(&self) -> Result<&Context<'driver>> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        self.cuda
            .as_deref()
            .ok_or(Error::Unsupported(Stage::Session))
    }
    /// Retain one real Context; its Driver borrow must outlive the session.
    /// This does not qualify any provider or make a full forward available.
    pub(crate) fn for_binding_on_device(binding: &ModelBinding, context: Context<'driver>) -> Self {
        Self::for_binding_on_shared_device(binding, Rc::new(context))
    }

    pub(crate) fn for_binding_on_shared_device(
        binding: &ModelBinding,
        context: Rc<Context<'driver>>,
    ) -> Self {
        let mut session = Self::for_binding(binding);
        session.cuda = Some(context);
        session
    }

    fn begin(&mut self, token: TokenId, position: Position) -> Result<QwenStepTxn<'_, 'driver>> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        if self.layer_count as usize > STATE_CAPACITY {
            return Err(Error::InvalidLayer);
        }
        if position.get() != self.next_position {
            return Err(Error::InvalidPosition);
        }
        Ok(QwenStepTxn {
            binding: self.binding.clone(),
            _owner: self.owner.clone(),
            residual_handoff: std::cell::OnceCell::new(),
            owner_thread: self.owner_thread,
            session: self,
            token,
            position,
            input: None,
            ple_prior: None,
            ple_pending: None,
            gdn_priors: std::array::from_fn(|_| None),
            gdn_pending: std::array::from_fn(|_| None),
            qsa_priors: std::array::from_fn(|_| None),
            qsa_pending: std::array::from_fn(|_| None),
            completed_layers: 0,
            forward_output: None,
            prefill_finished: false,
        })
    }

    /// The only commit path: the executor callback must finish successfully
    /// before this method publishes any session history.
    pub(super) fn transact(
        &mut self,
        token: TokenId,
        position: Position,
        binding: &BindingIdentity,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<TokenId>,
    ) -> Result<TokenId> {
        self.transact_completion(token, position, binding, |txn| execute(txn).map(Some))?
            .ok_or(Error::IdentityMismatch)
    }

    /// Private completion seam; None requires a genuine finish_prefill producer.
    pub(super) fn transact_completion(
        &mut self,
        token: TokenId,
        position: Position,
        binding: &BindingIdentity,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<Option<TokenId>>,
    ) -> Result<Option<TokenId>> {
        let mut txn = self.begin(token, position)?;
        txn.validate_binding(binding)?;
        let output = match execute(&mut txn) {
            Ok(output) => output,
            Err(error) => {
                if error == Error::CudaExecution {
                    txn.session.cuda_failed = true;
                }
                return Err(error);
            }
        };
        txn.commit(output)?;
        Ok(output)
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        let completion = self.complete_cuda();
        self.reset_after_completion(completion)
    }

    fn complete_cuda(&mut self) -> Result<()> {
        if let Some(context) = &self.cuda
            && context.synchronize().is_err()
        {
            self.cuda_failed = true;
            return Err(Error::CudaExecution);
        }
        Ok(())
    }

    fn reset_after_completion(&mut self, completion: Result<()>) -> Result<()> {
        completion?;
        self.predecessors = [-1, -1];
        self.next_position = 0;
        self.owner = Rc::new(());
        self.checkpoint_generation = 0;
        self.ple_owner = PleOwner::new();
        self.ple_state = None;
        self.gdn_owner = GdnOwner::new();
        self.gdn_states = std::array::from_fn(|_| None);
        self.qsa_owner = QsaOwner::new();
        self.qsa_states = std::array::from_fn(|_| None);
        self.state_lag = None;
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        {self.resident_qsa_states=std::array::from_fn(|_|None);}
        self.cuda_failed = false;
        Ok(())
    }
}

#[cfg(test)]
impl QwenSession<'_> {
    pub(in crate::qwen_forward) fn test_session(binding: BindingIdentity) -> Self {
        Self {
            binding,
            owner: Rc::new(()),
            owner_thread: std::thread::current().id(),
            predecessors: [-1, -1],
            next_position: 0,
            cuda: None,
            checkpoint_generation: 0,
            cuda_failed: false,
            layer_count: 0,
            ple_required: false,
            ple_owner: PleOwner::new(),
            ple_state: None,
            gdn_layers: [false; STATE_CAPACITY],
            gdn_owner: GdnOwner::new(),
            gdn_states: std::array::from_fn(|_| None),
            qsa_layers: [false; STATE_CAPACITY],
            qsa_owner: QsaOwner::new(),
            qsa_states: std::array::from_fn(|_| None),
            state_lag: None,
            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
            resident_qsa_states: std::array::from_fn(|_|None),
        }
    }
}

#[cfg(test)]
mod tests;
