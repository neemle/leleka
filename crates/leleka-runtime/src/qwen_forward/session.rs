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

/// A transaction exclusively borrows its session. Dropping it is rollback:
/// no committed session field is changed until `commit`.
pub(super) struct QwenStepTxn<'session, 'driver> {
    session: &'session mut QwenSession<'driver>,
    token: TokenId,
    position: Position,
    binding: BindingIdentity,
    _owner: Rc<()>,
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
}

impl<'driver> QwenStepTxn<'_, 'driver> {
    pub(super) fn token(&self) -> TokenId {
        self.token
    }

    pub(super) fn position(&self) -> Position {
        self.position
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

    pub(super) fn qsa_prior(&mut self, layer: LayerId) -> Result<QsaIndexPrior> {
        let index = self.qsa_slot(layer)?;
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
        if self.forward_output.is_some() {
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

    /// Publish the input token and advance exactly one position only after
    /// the session-owned executor callback has returned success. Kept private
    /// to this module so a stage cannot commit the shared transaction.
    fn commit(self, output: TokenId) -> Result<()> {
        self.check_owner()?;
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
            if self.completed_layers != self.session.layer_count || self.forward_output.is_none() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            if self.forward_output != Some(output) {
                return Err(Error::IdentityMismatch);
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
}

/// Test-only retained immutable numerical content, not a restore capability.
/// No Debug implementation: failed comparisons must never dump model tensors.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(super) struct ResetReplaySnapshot {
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

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
impl ResetReplaySnapshot {
    pub(super) fn has_prefix(&self, next_position: u64, predecessors: [i32; 2]) -> bool {
        self.next_position == next_position && self.predecessors == predecessors
    }

    pub(super) fn numeric_eq(&self, other: &Self) -> bool {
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
    pub(super) fn retained_bytes(&self) -> Option<usize> {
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

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
impl QwenSession<'_> {
    pub(super) fn test_reset_replay_snapshot(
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_binding::qwen4exp_input::BindingIdentity;
    use crate::qwen_forward::contract::Dimension;

    fn token(value: u64) -> TokenId {
        TokenId::new(value, Dimension::new(248_320).unwrap()).unwrap()
    }

    fn position(value: u64) -> Position {
        Position::new(value, Dimension::new(262_144).unwrap()).unwrap()
    }

    #[test]
    fn qsa_session_prior_is_private_and_required_state_cannot_be_skipped() {
        let binding = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(binding.clone());
        session.layer_count = 4;
        session.qsa_layers[3] = true;
        let layer = LayerId::new(3, Dimension::new(4).unwrap()).unwrap();
        {
            let mut txn = session.begin(token(3), position(0)).unwrap();
            let prior = txn.qsa_prior(layer).unwrap();
            assert!(txn.qsa_prior(layer).unwrap().same_state(&prior));
            let foreign = QsaIndexPrior::empty(binding.clone(), &QsaOwner::new(), layer).unwrap();
            assert_eq!(
                txn.validate_qsa_prior(&foreign, layer),
                Err(Error::IdentityMismatch)
            );
            assert_eq!(txn.validate_qsa_prior(&prior, layer), Ok(()));
            let gdn_layer = LayerId::new(0, Dimension::new(4).unwrap()).unwrap();
            assert!(matches!(txn.qsa_prior(gdn_layer), Err(Error::InvalidLayer)));
        }
        assert!(session.qsa_states[3].is_none());
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert_eq!(
            session.transact(token(3), position(0), &binding, |txn| {
                txn.stage_input(InputReady::test_fixture(
                    token(3),
                    position(0),
                    binding.clone(),
                ))?;
                // Completion markers isolate the state gate, not model math.
                txn.completed_layers = 4;
                txn.forward_output = Some(token(4));
                Ok(token(4))
            }),
            Err(Error::Unsupported(Stage::QsaIndex))
        );
        assert!(session.qsa_states[3].is_none());
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    }

    #[test]
    fn qsa_session_reset_invalidates_old_generation_even_at_position_zero() {
        let binding = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(binding.clone());
        session.layer_count = 4;
        session.qsa_layers[3] = true;
        let layer = LayerId::new(3, Dimension::new(4).unwrap()).unwrap();
        let prior = session
            .begin(token(3), position(0))
            .unwrap()
            .qsa_prior(layer)
            .unwrap();
        session.reset().unwrap();
        let mut txn = session.begin(token(3), position(0)).unwrap();
        let fresh = txn.qsa_prior(layer).unwrap();
        assert!(!fresh.same_state(&prior));
        assert_eq!(
            txn.validate_qsa_prior(&prior, layer),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(txn.validate_qsa_prior(&fresh, layer), Ok(()));
    }

    #[test]
    fn ple_session_candidate_is_not_published_on_late_failure_or_missing_history() {
        let binding = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(binding.clone());
        session.layer_count = 2;
        session.ple_required = true;
        let layer = LayerId::new(1, Dimension::new(2).unwrap()).unwrap();
        let identity = TokenLayer::new(token(3), position(0), layer);
        let result = session.transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(
                token(3),
                position(0),
                binding.clone(),
            ))?;
            let prior = txn.ple_prior()?;
            let foreign = PlePrior::zero(binding.clone(), &PleOwner::new())?;
            assert_eq!(
                txn.validate_ple_prior(&foreign),
                Err(Error::IdentityMismatch)
            );
            let pending = PlePending::test_next(&prior, &identity)?;
            txn.stage_ple(&prior, pending)?;
            assert_eq!(
                txn.stage_ple(&prior, PlePending::test_next(&prior, &identity)?),
                Err(Error::IdentityMismatch)
            );
            Err(Error::NonFinite)
        });
        assert_eq!(result, Err(Error::NonFinite));
        assert!(session.ple_state.is_none());
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert_eq!(
            session.transact(token(3), position(0), &binding, |txn| {
                txn.stage_input(InputReady::test_fixture(
                    token(3),
                    position(0),
                    binding.clone(),
                ))?;
                // Isolate the required PLE publication gate from full-model math.
                txn.completed_layers = 2;
                txn.forward_output = Some(token(4));
                Ok(token(4))
            }),
            Err(Error::Unsupported(Stage::Input))
        );
        assert!(session.ple_state.is_none());
        assert_eq!(session.next_position, 0);
    }

    #[test]
    fn ple_session_commit_and_reset_preserve_exact_owner_and_prior_identity() {
        let binding = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(binding.clone());
        session.layer_count = 2;
        session.ple_required = true;
        let layer = LayerId::new(1, Dimension::new(2).unwrap()).unwrap();
        session
            .transact(token(3), position(0), &binding, |txn| {
                txn.stage_input(InputReady::test_fixture(
                    token(3),
                    position(0),
                    binding.clone(),
                ))?;
                let prior = txn.ple_prior()?;
                txn.stage_ple(
                    &prior,
                    PlePending::test_next(&prior, &TokenLayer::new(token(3), position(0), layer))?,
                )?;
                // Synthetic markers test state publication, not actual model logits.
                txn.completed_layers = 2;
                txn.forward_output = Some(token(4));
                Ok(token(4))
            })
            .unwrap();
        let committed = session.ple_state.as_ref().unwrap().clone();
        assert_eq!((session.next_position, committed.next_position()), (1, 1));
        {
            let mut txn = session.begin(token(4), position(1)).unwrap();
            assert!(txn.ple_prior().unwrap().same_state(&committed));
        }
        assert_eq!(
            session.reset_after_completion(Err(Error::CudaExecution)),
            Err(Error::CudaExecution)
        );
        assert!(session.ple_state.as_ref().unwrap().same_state(&committed));
        assert_eq!(
            committed.validate(&binding, &session.ple_owner, position(1)),
            Ok(())
        );
        session.reset().unwrap();
        assert!(session.ple_state.is_none());
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert_eq!(
            committed.validate(&binding, &session.ple_owner, position(1)),
            Err(Error::IdentityMismatch)
        );
    }

    #[test]
    fn gdn_session_late_failure_discards_candidates_and_required_state_cannot_be_skipped() {
        let binding = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(binding.clone());
        session.layer_count = 48;
        session.gdn_layers[0] = true;
        let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
        let identity = TokenLayer::new(token(3), position(0), layer);
        let result = session.transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(
                token(3),
                position(0),
                binding.clone(),
            ))?;
            let prior = txn.gdn_prior(layer)?;
            let foreign = GdnPrior::zero(binding.clone(), &GdnOwner::new(), layer)?;
            assert_eq!(
                txn.validate_gdn_prior(&foreign, layer),
                Err(Error::IdentityMismatch)
            );
            let pending = GdnPending::test_next(&prior, &identity)?;
            txn.stage_gdn(&prior, pending)?;
            let duplicate = GdnPending::test_next(&prior, &identity)?;
            assert_eq!(
                txn.stage_gdn(&prior, duplicate),
                Err(Error::IdentityMismatch)
            );
            Err(Error::NonFinite)
        });
        assert_eq!(result, Err(Error::NonFinite));
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert!(session.gdn_states[0].is_none());
        assert_eq!(
            session.transact(token(3), position(0), &binding, |txn| {
                txn.stage_input(InputReady::test_fixture(
                    token(3),
                    position(0),
                    binding.clone(),
                ))?;
                Ok(token(4))
            }),
            Err(Error::Unsupported(Stage::Gdn))
        );
        assert_eq!(session.next_position, 0);
        assert!(session.gdn_states[0].is_none());
    }

    #[test]
    fn gdn_session_commit_advances_all_state_once_and_failed_reset_preserves_owner() {
        let binding = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(binding.clone());
        session.layer_count = 48;
        session.gdn_layers[0] = true;
        let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
        session
            .transact(token(3), position(0), &binding, |txn| {
                txn.stage_input(InputReady::test_fixture(
                    token(3),
                    position(0),
                    binding.clone(),
                ))?;
                let prior = txn.gdn_prior(layer)?;
                let pending =
                    GdnPending::test_next(&prior, &TokenLayer::new(token(3), position(0), layer))?;
                txn.stage_gdn(&prior, pending)?;
                // Synthetic completion markers isolate recurrent publication;
                // this test does not execute layers or produce model logits.
                txn.completed_layers = 48;
                txn.forward_output = Some(token(4));
                Ok(token(4))
            })
            .unwrap();
        let committed = session.gdn_states[0].as_ref().unwrap().clone();
        assert_eq!((session.next_position, committed.next_position()), (1, 1));
        assert_eq!(
            session.reset_after_completion(Err(Error::CudaExecution)),
            Err(Error::CudaExecution)
        );
        assert!(
            session.gdn_states[0]
                .as_ref()
                .unwrap()
                .same_state(&committed)
        );
        assert_eq!(
            committed.validate(&binding, &session.gdn_owner, layer, position(1)),
            Ok(())
        );
        session.reset().unwrap();
        assert!(session.gdn_states[0].is_none());
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert_eq!(
            committed.validate(&binding, &session.gdn_owner, layer, position(1)),
            Err(Error::IdentityMismatch)
        );
    }

    #[test]
    fn full_forward_guard_refuses_skipped_layers_missing_logits_and_wrong_callback_token() {
        let binding = BindingIdentity::test_identity();
        for (completed, proved_output, expected) in [
            (0, Some(token(4)), Error::Unsupported(Stage::Executor)),
            (1, None, Error::Unsupported(Stage::Executor)),
            (1, Some(token(5)), Error::IdentityMismatch),
        ] {
            let mut session = QwenSession::test_session(binding.clone());
            session.layer_count = 1;
            assert_eq!(
                session.transact(token(3), position(0), &binding, |txn| {
                    txn.stage_input(InputReady::test_fixture(
                        token(3),
                        position(0),
                        binding.clone(),
                    ))?;
                    txn.completed_layers = completed;
                    txn.forward_output = proved_output;
                    Ok(token(4))
                }),
                Err(expected)
            );
            assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        }
        let mut session = QwenSession::test_session(binding);
        session.layer_count = 2;
        let mut txn = session.begin(token(3), position(0)).unwrap();
        let bound = Dimension::new(2).unwrap();
        let identity =
            |layer| TokenLayer::new(token(3), position(0), LayerId::new(layer, bound).unwrap());
        assert_eq!(
            txn.validate_layer_completion(identity(1)),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(txn.validate_layer_completion(identity(0)), Ok(()));
        txn.completed_layers = 1;
        assert_eq!(
            txn.validate_layer_completion(identity(0)),
            Err(Error::IdentityMismatch)
        );
        txn.forward_output = Some(token(4));
        assert_eq!(
            txn.validate_layer_completion(identity(1)),
            Err(Error::IdentityMismatch)
        );
    }

    #[test]
    fn context_seam_missing_owner_refuses_after_identity_checks() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = session.begin(token(1), position(0)).unwrap();
        assert_eq!(
            txn.cuda_context().err(),
            Some(Error::Unsupported(Stage::Session))
        );
        txn.binding = BindingIdentity::test_identity();
        assert_eq!(txn.cuda_context().err(), Some(Error::IdentityMismatch));
    }

    #[test]
    fn context_seam_wrong_thread_refuses_before_backend_access() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = session.begin(token(1), position(0)).unwrap();
        txn.owner_thread = std::thread::spawn(|| std::thread::current().id())
            .join()
            .unwrap();
        assert_eq!(txn.cuda_context().err(), Some(Error::IdentityMismatch));
    }

    #[test]
    fn context_seam_failed_reset_keeps_committed_snapshot() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        session.predecessors = [17, 21];
        session.next_position = 2;
        session.cuda_failed = true;
        let owner = Rc::clone(&session.owner);
        assert_eq!(
            session.reset_after_completion(Err(Error::CudaExecution)),
            Err(Error::CudaExecution)
        );
        assert_eq!(session.predecessors, [17, 21]);
        assert_eq!(session.next_position, 2);
        assert!(Rc::ptr_eq(&owner, &session.owner));
        assert!(session.cuda_failed);
        session.reset_after_completion(Ok(())).unwrap();
        assert_eq!(session.predecessors, [-1, -1]);
        assert_eq!(session.next_position, 0);
        assert!(!Rc::ptr_eq(&owner, &session.owner));
        assert!(!session.cuda_failed);
    }

    #[test]
    fn context_seam_cuda_failure_blocks_new_steps_without_committing() {
        let identity = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(identity.clone());
        assert_eq!(
            session.transact(token(1), position(0), &identity, |_| Err(
                Error::CudaExecution
            )),
            Err(Error::CudaExecution)
        );
        assert_eq!(session.predecessors, [-1, -1]);
        assert_eq!(session.next_position, 0);
        assert_eq!(
            session.begin(token(1), position(0)).err(),
            Some(Error::CudaExecution)
        );
        // Contextless fixtures exercise only the local state guard. A real
        // device-backed reset additionally requires Context::synchronize.
        session.reset().unwrap();
        assert!(session.begin(token(1), position(0)).is_ok());
    }

    #[test]
    fn committed_predecessors_advance_oldest_first_and_reset() {
        let identity = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(identity.clone());

        let output = session
            .transact(token(17), position(0), &identity, |txn| {
                assert_eq!(txn.input_predecessors()?, [-1, -1]);
                txn.stage_input(InputReady::test_fixture(
                    token(17),
                    position(0),
                    identity.clone(),
                ))?;
                Ok(token(18))
            })
            .unwrap();
        assert_eq!(output, token(18));

        session
            .transact(token(21), position(1), &identity, |txn| {
                assert_eq!(txn.input_predecessors()?, [-1, 17]);
                txn.stage_input(InputReady::test_fixture(
                    token(21),
                    position(1),
                    identity.clone(),
                ))?;
                Ok(token(22))
            })
            .unwrap();

        let third = session.begin(token(22), position(2)).unwrap();
        assert_eq!(third.input_predecessors().unwrap(), [17, 21]);
        drop(third);

        session.reset().unwrap();
        let fresh = session.begin(token(9), position(0)).unwrap();
        assert_eq!(fresh.input_predecessors().unwrap(), [-1, -1]);
    }

    #[test]
    fn failed_or_dropped_transaction_does_not_advance_committed_state() {
        let identity = BindingIdentity::test_identity();
        let other = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(identity.clone());

        assert_eq!(
            session.transact(token(3), position(0), &other, |_| Ok(token(8))),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            session.transact(token(3), position(0), &identity, |txn| {
                assert_eq!(txn.input_predecessors()?, [-1, -1]);
                txn.stage_input(InputReady::test_fixture(token(3), position(0), other))?;
                Ok(token(4))
            }),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            session.transact(token(3), position(0), &identity, |_txn| {
                Err(Error::Unsupported(Stage::Input))
            }),
            Err(Error::Unsupported(Stage::Input))
        );

        let current = session.begin(token(4), position(0)).unwrap();
        assert_eq!(current.token(), token(4));
        assert_eq!(current.input_predecessors().unwrap(), [-1, -1]);
    }

    #[test]
    fn begin_rejects_skips_and_repeats_before_mutation() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        assert_eq!(
            session.begin(token(1), position(1)).err(),
            Some(Error::InvalidPosition)
        );
        let binding = session.binding.clone();
        session
            .transact(token(1), position(0), &binding, |txn| {
                txn.stage_input(InputReady::test_fixture(
                    token(1),
                    position(0),
                    binding.clone(),
                ))?;
                Ok(token(2))
            })
            .unwrap();
        assert_eq!(
            session.begin(token(1), position(0)).err(),
            Some(Error::InvalidPosition)
        );
        assert_eq!(
            session.begin(token(2), position(1)).unwrap().token(),
            token(2)
        );
    }
}
