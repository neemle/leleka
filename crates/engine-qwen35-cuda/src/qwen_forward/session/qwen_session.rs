//! `QwenSession` itself: the constructors (unbound, on a device), `begin` of a step transaction, the single commit
//! path `transact`, reset after CUDA completion and the MTP failure notes.

use super::{
    BindingIdentity, BoundLayerKind, Context, Error, GdnOwner, ModelBinding, PleOwner, Position, QsaOwner, QwenSession,
    QwenStepTxn, Rc, Result, STATE_CAPACITY, Stage, TokenId,
};

/// Which of the bound layers (by position) are of `kind`.
fn layers_of_kind<const N: usize>(binding: &ModelBinding, kind: BoundLayerKind) -> [bool; N] {
    std::array::from_fn(|index| {
        let layers = binding.ordered_layers();
        layers.get(index).is_some_and(|d| d.index() as usize == index && d.kind() == kind)
    })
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
            ple_required: binding.ordered_layers().get(1).is_some_and(|d| d.index() == 1),
            ple_owner: PleOwner::new(),
            ple_state: None,
            gdn_layers: layers_of_kind(binding, BoundLayerKind::Gdn),
            gdn_owner: GdnOwner::new(),
            gdn_states: std::array::from_fn(|_| None),
            qsa_layers: layers_of_kind(binding, BoundLayerKind::Qsa),
            qsa_owner: QsaOwner::new(),
            qsa_states: std::array::from_fn(|_| None),
            state_lag: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            resident_qsa_states: std::array::from_fn(|_| None),
        }
    }

    pub(in crate::qwen_forward) fn mtp_context(&self) -> Result<&Context<'driver>> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        self.cuda.as_deref().ok_or(Error::Unsupported(Stage::Session))
    }
    /// Retain one real Context; its Driver borrow must outlive the session.
    /// This does not qualify any provider or make a full forward available.
    pub(crate) fn for_binding_on_device(binding: &ModelBinding, context: Context<'driver>) -> Self {
        Self::for_binding_on_shared_device(binding, Rc::new(context))
    }

    pub(crate) fn for_binding_on_shared_device(binding: &ModelBinding, context: Rc<Context<'driver>>) -> Self {
        let mut session = Self::for_binding(binding);
        session.cuda = Some(context);
        session
    }

    /// The guards of `begin`: the owning thread, a healthy device, a bound layer count and the next position.
    fn admit_step(&self, position: Position) -> Result<()> {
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
        Ok(())
    }
    pub(super) fn begin(&mut self, token: TokenId, position: Position) -> Result<QwenStepTxn<'_, 'driver>> {
        self.admit_step(position)?;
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
    pub(in super::super) fn transact(
        &mut self,
        token: TokenId,
        position: Position,
        binding: &BindingIdentity,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<TokenId>,
    ) -> Result<TokenId> {
        self.transact_completion(token, position, binding, |txn| execute(txn).map(Some))?.ok_or(Error::IdentityMismatch)
    }

    /// Private completion seam; None requires a genuine finish_prefill producer.
    pub(in super::super) fn transact_completion(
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

    pub(in super::super) fn reset(&mut self) -> Result<()> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        let completion = self.complete_cuda();
        self.reset_after_completion(completion)
    }

    pub(super) fn complete_cuda(&mut self) -> Result<()> {
        if let Some(context) = &self.cuda
            && context.synchronize().is_err()
        {
            self.cuda_failed = true;
            return Err(Error::CudaExecution);
        }
        Ok(())
    }

    pub(super) fn reset_after_completion(&mut self, completion: Result<()>) -> Result<()> {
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
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.resident_qsa_states = std::array::from_fn(|_| None);
        }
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
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            resident_qsa_states: std::array::from_fn(|_| None),
        }
    }
}
