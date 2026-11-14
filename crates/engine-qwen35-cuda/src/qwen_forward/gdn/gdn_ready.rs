//! Accessors of `GdnReady`, the finished output of one GDN layer step: its identity, origin check and the pending
//! recurrent candidate, which can be taken once (the session is the only publisher).

use super::{BindingIdentity, Error, GdnPending, GdnReady, Result, TokenLayer};

impl GdnReady {
    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in super::super) fn output(&self) -> &[f32] {
        &self.output
    }
    pub(in super::super) fn validate_origin(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn take_pending(&mut self) -> Result<GdnPending> {
        self.pending.take().ok_or(Error::IdentityMismatch)
    }
}
