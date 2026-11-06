//! Immutable, owner-bound recurrent candidates. Session is the sole publisher.
use super::super::contract::{Error, LayerId, Position, Result, TokenLayer};
use super::{HISTORY_ELEMENTS, STATE_ELEMENTS, validate_values};
use crate::model_binding::qwen4exp_input::BindingIdentity;
use std::rc::{Rc, Weak};

#[derive(Clone)]
pub(in crate::qwen_forward) struct GdnOwner(Rc<()>);
impl GdnOwner {
    pub(in crate::qwen_forward) fn new() -> Self {
        Self(Rc::new(()))
    }
    fn matches(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
struct State {
    binding: BindingIdentity,
    owner: GdnOwner,
    layer: LayerId,
    next_position: u64,
    values: Box<[f32]>,
    history: Box<[f32]>,
}
#[derive(Clone)]
pub(in crate::qwen_forward) struct GdnPrior(Rc<State>);
/// A weak, exact producer identity; numerical position is never a cache key.
pub(super) struct GdnStateKey(Weak<State>);
impl GdnStateKey {
    pub(super) fn matches(&self, prior: &GdnPrior) -> bool {
        Weak::ptr_eq(&self.0, &Rc::downgrade(&prior.0))
    }
}
impl GdnPrior {
    /// Host bytes of the recurrent image and its history window (prefix-cache accounting).
    pub(in crate::qwen_forward) fn host_bytes(&self) -> usize {
        (self.0.values.len() + self.0.history.len()) * 4
    }
    pub(super) fn mirror_key(&self) -> GdnStateKey {
        GdnStateKey(Rc::downgrade(&self.0))
    }
    pub(super) fn mirror_admits(&self, binding: &BindingIdentity, layer: u32) -> bool {
        self.0.binding.matches(binding) && self.layer().get() == layer
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_reset_replay_numeric_eq(&self, other: &Self) -> bool {
        self.layer() == other.layer()
            && self.next_position() == other.next_position()
            && self.0.values.len() == other.0.values.len()
            && self.0.history.len() == other.0.history.len()
            && self
                .0
                .values
                .iter()
                .zip(other.0.values.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self
                .0
                .history
                .iter()
                .zip(other.0.history.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_reset_replay_payload_bytes(&self) -> Option<usize> {
        self.0
            .values
            .len()
            .checked_add(self.0.history.len())?
            .checked_mul(4)
    }

    pub(in crate::qwen_forward) fn zero(
        binding: BindingIdentity,
        owner: &GdnOwner,
        layer: LayerId,
    ) -> Result<Self> {
        Ok(Self(Rc::new(State {
            binding,
            owner: owner.clone(),
            layer,
            next_position: 0,
            values: zeros(STATE_ELEMENTS)?,
            history: zeros(HISTORY_ELEMENTS)?,
        })))
    }
    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &BindingIdentity,
        owner: &GdnOwner,
        layer: LayerId,
        position: Position,
    ) -> Result<()> {
        if !self.0.binding.matches(binding)
            || !self.0.owner.matches(owner)
            || self.0.layer != layer
            || self.0.next_position != position.get()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn from_chunk_boundary(
        prior: &Self,
        seal: &super::super::session::chunk::GdnChunkSeal,
        values: Box<[f32]>,
        history: Box<[f32]>,
    ) -> Result<Self> {
        let next_position = seal.validate_prior(prior)?;
        validate_values(&values, STATE_ELEMENTS)?;
        validate_values(&history, HISTORY_ELEMENTS)?;
        Ok(Self(Rc::new(State {
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            layer: prior.layer(),
            next_position,
            values,
            history,
        })))
    }
    pub(super) fn from_verified_prefix(
        prior: &Self, seal: super::verification::ReplaySeal, values: Box<[f32]>, history: Box<[f32]>,
    ) -> Result<Self> {
        let next_position = seal.validate_prior(prior)?;
        validate_values(&values, STATE_ELEMENTS)?;
        validate_values(&history, HISTORY_ELEMENTS)?;
        Ok(Self(Rc::new(State { binding: prior.0.binding.clone(), owner: prior.0.owner.clone(),
            layer: prior.layer(), next_position, values, history })))
    }
    /// The recurrent state after a verifier accepted-prefix commit. The verifier journals the window and
    /// the commit graph replays exactly the accepted rows into its canonical state; `values`/`history` are
    /// that canonical layer image read back after the commit event. `rows` is the number of accepted rows
    /// (`1..=8`); the position advances by exactly that many, never by a requested future position.
    pub(in crate::qwen_forward) fn from_original_verified(
        prior: &Self,
        rows: usize,
        values: Box<[f32]>,
        history: Box<[f32]>,
    ) -> Result<Self> {
        if rows == 0 {
            return Err(Error::InvalidDimension);
        }
        validate_values(&values, STATE_ELEMENTS)?;
        validate_values(&history, HISTORY_ELEMENTS)?;
        let next_position = prior
            .next_position()
            .checked_add(rows as u64)
            .ok_or(Error::Overflow)?;
        Ok(Self(Rc::new(State {
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            layer: prior.layer(),
            next_position,
            values,
            history,
        })))
    }
    pub(in crate::qwen_forward) fn same_state(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub(in crate::qwen_forward) fn layer(&self) -> LayerId {
        self.0.layer
    }
    pub(in crate::qwen_forward) fn next_position(&self) -> u64 {
        self.0.next_position
    }
    pub(in crate::qwen_forward) fn values(&self) -> &[f32] {
        &self.0.values
    }
    pub(in crate::qwen_forward) fn history(&self) -> &[f32] {
        &self.0.history
    }
}
pub(in crate::qwen_forward) struct GdnPending {
    prior: GdnPrior,
    next: GdnPrior,
    identity: TokenLayer,
}
impl GdnPending {
    pub(super) fn mirror_next(&self, prior: &GdnPrior) -> Result<&GdnPrior> {
        self.validate(prior, self.identity)?;
        Ok(&self.next)
    }
    pub(super) fn new(
        prior: &GdnPrior,
        identity: TokenLayer,
        values: Box<[f32]>,
        history: Box<[f32]>,
    ) -> Result<Self> {
        if identity.layer() != prior.layer() || identity.position().get() != prior.next_position() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&values, STATE_ELEMENTS)?;
        validate_values(&history, HISTORY_ELEMENTS)?;
        let next_position = prior
            .next_position()
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        let next = GdnPrior(Rc::new(State {
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            layer: prior.layer(),
            next_position,
            values,
            history,
        }));
        Ok(Self {
            prior: prior.clone(),
            next,
            identity,
        })
    }
    #[cfg(test)]
    pub(in crate::qwen_forward) fn test_next(
        prior: &GdnPrior,
        identity: &TokenLayer,
    ) -> Result<Self> {
        // Explicit synthetic zero candidates for transaction tests only.
        Self::new(
            prior,
            *identity,
            zeros(STATE_ELEMENTS)?,
            zeros(HISTORY_ELEMENTS)?,
        )
    }
    pub(in crate::qwen_forward) fn validate(
        &self,
        prior: &GdnPrior,
        identity: TokenLayer,
    ) -> Result<()> {
        if !self.prior.same_state(prior) || self.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn layer(&self) -> LayerId {
        self.identity.layer()
    }
    pub(in crate::qwen_forward) fn into_prior(self) -> GdnPrior {
        self.next
    }
}
fn zeros(count: usize) -> Result<Box<[f32]>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    v.resize(count, 0.0);
    Ok(v.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::super::super::contract::{Dimension, TokenId};
    use super::*;

    #[test]
    fn pending_is_bound_to_exact_prior_owner_layer_and_position() {
        let binding = BindingIdentity::test_identity();
        let owner = GdnOwner::new();
        let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
        let pos = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
        let identity = TokenLayer::new(
            TokenId::new(0, Dimension::new(248320).unwrap()).unwrap(),
            pos,
            layer,
        );
        let prior = GdnPrior::zero(binding.clone(), &owner, layer).unwrap();
        assert_eq!(prior.validate(&binding, &owner, layer, pos), Ok(()));
        assert_eq!(
            prior.validate(&binding, &GdnOwner::new(), layer, pos),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            prior.validate(&BindingIdentity::test_identity(), &owner, layer, pos),
            Err(Error::IdentityMismatch)
        );
        let rival = GdnPrior::zero(binding.clone(), &owner, layer).unwrap();
        let pending = GdnPending::new(
            &prior,
            identity,
            zeros(STATE_ELEMENTS).unwrap(),
            zeros(HISTORY_ELEMENTS).unwrap(),
        )
        .unwrap();
        assert_eq!(
            pending.validate(&rival, identity),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(pending.validate(&prior, identity), Ok(()));
        let next = pending.into_prior();
        assert_eq!(next.next_position(), 1);
        assert_eq!(prior.next_position(), 0);
        assert!(
            prior
                .values()
                .iter()
                .chain(prior.history())
                .all(|v| v.to_bits() == 0)
        );
        assert_eq!(
            next.validate(&binding, &owner, layer, pos),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            GdnPending::new(
                &prior,
                identity,
                vec![f32::NAN; STATE_ELEMENTS].into_boxed_slice(),
                zeros(HISTORY_ELEMENTS).unwrap()
            )
            .err(),
            Some(Error::NonFinite)
        );
    }
}
