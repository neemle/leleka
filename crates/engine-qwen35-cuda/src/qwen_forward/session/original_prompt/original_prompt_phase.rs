//! The phase journal of an Original prompt window (which GR role may be read, injected or sealed next) and the row
//! keys that bind a source row to it. Shared only by authentic source rows and their producers.

use super::{
    BindingIdentity, DevicePhase, Dimension, Error, GrRole, InputReady, LayerId, OriginalPromptPhase,
    OriginalPromptRowKey, Rc, Result, TokenLayer,
};

impl OriginalPromptPhase {
    /// The dimension of the layer ids of the model this phase was started for.
    pub(in crate::qwen_forward) fn layer_dimension(&self) -> Dimension {
        self.binding.layer_dimension()
    }
    pub(in crate::qwen_forward) fn validate_role(
        &self,
        binding: &BindingIdentity,
        role: GrRole,
        read: bool,
    ) -> Result<()> {
        if self.failed.get() || !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        let expected = if read { DevicePhase::Read(role) } else { DevicePhase::Ready(role) };
        if self.phase.get() != expected {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn initialize(&self, rows: usize) -> Result<()> {
        if self.failed.get() || self.phase.get() != DevicePhase::Staging || rows != self.rows {
            return Err(Error::IdentityMismatch);
        }
        self.phase.set(DevicePhase::Ready(GrRole::Attention(0)));
        Ok(())
    }
    pub(in crate::qwen_forward) fn read(&self, role: GrRole) -> Result<()> {
        self.prepare_read(role)?;
        self.phase.set(DevicePhase::Read(role));
        Ok(())
    }
    pub(in crate::qwen_forward) fn prepare_read(&self, role: GrRole) -> Result<()> {
        self.validate_role(&self.binding, role, false)?;
        if role == GrRole::Attention(1) && self.ple_required && !self.ple_done.get() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn inject(&self, from: GrRole, to: GrRole) -> Result<()> {
        self.validate_role(&self.binding, from, true)?;
        let last = self.binding.layers() - 1;
        let expected = match from {
            GrRole::Attention(layer) => GrRole::Ffn(layer),
            GrRole::Ffn(layer) if layer == last => GrRole::Final,
            GrRole::Ffn(layer) if layer < last => GrRole::Attention(layer + 1),
            _ => return Err(Error::IdentityMismatch),
        };
        if to != expected {
            return Err(Error::IdentityMismatch);
        }
        self.phase.set(DevicePhase::Ready(to));
        Ok(())
    }
    pub(in crate::qwen_forward) fn ple_complete(&self) -> Result<()> {
        self.validate_role(&self.binding, GrRole::Attention(1), false)?;
        if !self.ple_required || self.ple_done.replace(true) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn seal_final(&self) -> Result<()> {
        self.validate_role(&self.binding, GrRole::Final, false)?;
        if self.ple_required && !self.ple_done.get() {
            return Err(Error::IdentityMismatch);
        }
        self.phase.set(DevicePhase::Final);
        Ok(())
    }
    pub(in crate::qwen_forward) fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.owner, &other.owner) && self.origin.same_prefix(&other.origin)
    }
    pub(in crate::qwen_forward) fn journal_owner(&self) -> Rc<()> {
        Rc::clone(&self.owner)
    }
}
impl OriginalPromptRowKey {
    pub(in crate::qwen_forward) fn validate_initial(
        &self,
        binding: &BindingIdentity,
        input: &InputReady,
    ) -> Result<()> {
        if self.phase.failed.get()
            || self.phase.phase.get() != DevicePhase::Staging
            || !self.phase.binding.matches(binding)
            || !input.binding_identity().matches(binding)
            || self.index >= self.phase.rows
            || self.token != input.token()
            || self.position != input.position()
            || self.phase.first.checked_add(self.index as u64) != Some(self.position.get())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &BindingIdentity,
        input: &InputReady,
        role: GrRole,
        read: bool,
    ) -> Result<TokenLayer> {
        self.phase.validate_role(binding, role, read)?;
        if self.index >= self.phase.rows
            || self.token != input.token()
            || self.position != input.position()
            || !input.binding_identity().matches(binding)
            || self.phase.first.checked_add(self.index as u64) != Some(self.position.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let layer = match role {
            GrRole::Attention(layer) | GrRole::Ffn(layer) => layer,
            GrRole::Final => return Err(Error::IdentityMismatch),
        };
        Ok(TokenLayer::new(self.token, self.position, LayerId::new(layer as u64, binding.layer_dimension())?))
    }
    pub(in crate::qwen_forward) fn phase(&self) -> Rc<OriginalPromptPhase> {
        Rc::clone(&self.phase)
    }
    pub(in crate::qwen_forward) fn ordinal(&self) -> usize {
        self.index
    }
}
