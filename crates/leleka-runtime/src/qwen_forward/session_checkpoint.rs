//! Complete immutable target state snapshots for a bounded verification window.
//! This capability never clears a CUDA failure or survives session reset.
use super::{Error, GdnPrior, PlePrior, QsaIndexPrior, QwenSession, Result, STATE_CAPACITY};
use crate::model_binding::qwen4exp_input::BindingIdentity;
use std::rc::Rc;

/// Captured only by the successful target executor. Reset or rewind invalidates
/// it even if the same token and numerical position are recomputed later.
#[derive(Clone)]
pub(in crate::qwen_forward) struct TargetStepOrigin {
    binding: BindingIdentity,
    owner: Rc<()>,
    generation: u64,
    next_position: u64,
}
impl TargetStepOrigin {
    pub(in crate::qwen_forward) fn next_position(&self) -> u64 { self.next_position }
    pub(in crate::qwen_forward) fn same_prefix(&self, other: &Self) -> bool {
        self.same_session(other)
            && self.generation == other.generation
            && self.next_position == other.next_position
    }
    pub(in crate::qwen_forward) fn same_session(&self, other: &Self) -> bool {
        self.binding.matches(&other.binding) && Rc::ptr_eq(&self.owner, &other.owner)
    }
    pub(in crate::qwen_forward) fn same_branch(&self, other: &Self) -> bool {
        self.same_session(other) && self.generation == other.generation
    }

    // Exact current branch fence for already staged linear projections. Unlike
    // validate(), a causal row view may have advanced position within the
    // still-private chunk. No TargetStepOrigin is minted from that view.
    pub(in crate::qwen_forward) fn validate_projection_branch(&self, session: &QwenSession<'_>) -> Result<()> {
        if session.owner_thread != std::thread::current().id()
            || !self.binding.matches(&session.binding)
            || !Rc::ptr_eq(&self.owner, &session.owner)
            || self.generation != session.checkpoint_generation
        {
            return Err(Error::IdentityMismatch);
        }
        if session.cuda_failed {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }

    pub(in crate::qwen_forward) fn validate(&self, session: &QwenSession<'_>) -> Result<()> {
        if session.owner_thread != std::thread::current().id()
            || !self.binding.matches(&session.binding)
            || !Rc::ptr_eq(&self.owner, &session.owner)
            || self.generation != session.checkpoint_generation
            || self.next_position != session.next_position
        {
            return Err(Error::IdentityMismatch);
        }
        if session.cuda_failed {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
}

// Parent-private infallible snapshot for the already checked joint publisher.
// Reads the ACTUAL committed position after assignment; never accepts a
// requested future position. Existing validate/current-origin gates remain.
pub(super) fn committed_origin(session: &QwenSession<'_>) -> TargetStepOrigin {
    TargetStepOrigin {
        binding: session.binding.clone(),
        owner: Rc::clone(&session.owner),
        generation: session.checkpoint_generation,
        next_position: session.next_position,
    }
}

/// The origin of the SAME branch at a later position, for lineage minted before the assignment that
/// advances the session (verified-window publication). It only names a position; it validates nothing
/// until `TargetStepOrigin::validate` runs against the session after that assignment.
pub(super) fn origin_at(session: &QwenSession<'_>, next_position: u64) -> TargetStepOrigin {
    TargetStepOrigin {
        binding: session.binding.clone(),
        owner: Rc::clone(&session.owner),
        generation: session.checkpoint_generation,
        next_position,
    }
}

pub(in crate::qwen_forward) struct SessionCheckpoint {
    binding: BindingIdentity,
    owner: Rc<()>,
    generation: u64,
    next_position: u64,
    predecessors: [i32; 2],
    ple: Option<PlePrior>,
    gdn: [Option<GdnPrior>; STATE_CAPACITY],
    qsa: [Option<QsaIndexPrior>; STATE_CAPACITY],
}

impl QwenSession<'_> {
    pub(in crate::qwen_forward) fn target_origin(&self) -> Result<TargetStepOrigin> {
        let origin = TargetStepOrigin {
            binding: self.binding.clone(),
            owner: Rc::clone(&self.owner),
            generation: self.checkpoint_generation,
            next_position: self.next_position,
        };
        origin.validate(self)?;
        Ok(origin)
    }
    /// Snapshot references to immutable producers, including convolution,
    /// recurrence, complete QSA pages/index pool/tail/dead block, and PLE.
    /// Callers retain at most the accepted prefix plus four draft checkpoints.
    pub(in crate::qwen_forward) fn checkpoint(&mut self) -> Result<SessionCheckpoint> {
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if self.resident_qsa_states.iter().any(Option::is_some){return Err(Error::Unsupported(super::Stage::Session));}
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        self.complete_cuda()?;
        Ok(SessionCheckpoint {
            binding: self.binding.clone(),
            owner: Rc::clone(&self.owner),
            generation: self.checkpoint_generation,
            next_position: self.next_position,
            predecessors: self.predecessors,
            ple: self.ple_state.clone(),
            gdn: self.gdn_states.clone(),
            qsa: self.qsa_states.clone(),
        })
    }

    /// Restore the entire accepted target prefix only after device completion.
    /// Device failure is sticky even when the checkpoint predates the failure.
    pub(in crate::qwen_forward) fn restore_checkpoint(
        &mut self,
        prior: &SessionCheckpoint,
    ) -> Result<()> {
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if self.resident_qsa_states.iter().any(Option::is_some){return Err(Error::Unsupported(super::Stage::Session));}
        if self.owner_thread != std::thread::current().id()
            || !self.binding.matches(&prior.binding)
            || !Rc::ptr_eq(&self.owner, &prior.owner)
            || self.checkpoint_generation != prior.generation
            || prior.next_position > self.next_position
        {
            return Err(Error::IdentityMismatch);
        }
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        let generation = self
            .checkpoint_generation
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        self.complete_cuda()?;
        // Fence every capability from the rejected branch before publication.
        // The next window must snapshot the restored accepted prefix anew.
        self.checkpoint_generation = generation;
        self.next_position = prior.next_position;
        self.predecessors = prior.predecessors;
        self.ple_state = prior.ple.clone();
        self.gdn_states = prior.gdn.clone();
        self.qsa_states = prior.qsa.clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, LayerId};

    #[test]
    fn checkpoint_restores_all_producer_states_and_hash_history() {
        let identity = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(identity.clone());
        let gdn_layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
        let qsa_layer = LayerId::new(3, Dimension::new(48).unwrap()).unwrap();
        session.ple_state = Some(PlePrior::zero(identity.clone(), &session.ple_owner).unwrap());
        session.gdn_states[0] =
            Some(GdnPrior::zero(identity.clone(), &session.gdn_owner, gdn_layer).unwrap());
        session.qsa_states[3] =
            Some(QsaIndexPrior::empty(identity, &session.qsa_owner, qsa_layer).unwrap());
        let snapshot = session.checkpoint().unwrap();
        // This mutates actual session fields, not a duplicate checkpoint model.
        // Numerical stage candidates themselves are covered by their own tests.
        session.next_position = 4;
        session.predecessors = [8, 9];
        session.ple_state = None;
        session.gdn_states[0] = None;
        session.qsa_states[3] = None;
        session.restore_checkpoint(&snapshot).unwrap();
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert!(
            session
                .ple_state
                .as_ref()
                .unwrap()
                .same_state(snapshot.ple.as_ref().unwrap())
        );
        assert!(
            session.gdn_states[0]
                .as_ref()
                .unwrap()
                .same_state(snapshot.gdn[0].as_ref().unwrap())
        );
        assert!(
            session.qsa_states[3]
                .as_ref()
                .unwrap()
                .same_state(snapshot.qsa[3].as_ref().unwrap())
        );
    }

    #[test]
    fn checkpoint_cannot_clear_poison_or_cross_reset_or_another_owner() {
        let identity = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(identity.clone());
        let snapshot = session.checkpoint().unwrap();
        session.cuda_failed = true;
        assert_eq!(
            session.restore_checkpoint(&snapshot),
            Err(Error::CudaExecution)
        );
        assert!(session.cuda_failed);
        session.cuda_failed = false; // synthetic test repair, never production recovery
        session.reset().unwrap();
        assert_eq!(
            session.restore_checkpoint(&snapshot),
            Err(Error::IdentityMismatch)
        );
        let mut other = QwenSession::test_session(identity);
        assert_eq!(
            other.restore_checkpoint(&snapshot),
            Err(Error::IdentityMismatch)
        );
    }

    #[test]
    fn rewind_fences_rejected_branch_snapshots_even_after_recomputation() {
        let identity = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(identity);
        let accepted = session.checkpoint().unwrap();
        session.next_position = 4;
        session.predecessors = [8, 9];
        let rejected_tail = session.checkpoint().unwrap();
        session.restore_checkpoint(&accepted).unwrap();
        let new_prefix = session.checkpoint().unwrap();
        session.next_position = 4;
        session.predecessors = [12, 13];
        assert_eq!(
            session.restore_checkpoint(&rejected_tail),
            Err(Error::IdentityMismatch)
        );
        assert_eq!((session.next_position, session.predecessors), (4, [12, 13]));
        session.restore_checkpoint(&new_prefix).unwrap();
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    }

    #[test]
    fn target_product_origin_requires_current_prefix_owner_and_branch() {
        let identity = BindingIdentity::test_identity();
        let mut session = QwenSession::test_session(identity);
        let base = session.checkpoint().unwrap();
        session.next_position = 1;
        let origin = session.target_origin().unwrap();
        assert_eq!(origin.validate(&session), Ok(()));
        session.next_position = 2;
        assert_eq!(origin.validate(&session), Err(Error::IdentityMismatch));
        session.restore_checkpoint(&base).unwrap();
        session.next_position = 1;
        assert_eq!(origin.validate(&session), Err(Error::IdentityMismatch));
        let recomputed = session.target_origin().unwrap();
        session.reset().unwrap();
        session.next_position = 1;
        assert_eq!(recomputed.validate(&session), Err(Error::IdentityMismatch));
    }
}
