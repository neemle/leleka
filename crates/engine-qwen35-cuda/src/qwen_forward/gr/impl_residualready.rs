//! Moved out of the parent module by STRA-338: impl ResidualReady, impl InjectedResidual.

#[allow(unused_imports)]
use super::*;


impl ResidualReady {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn oracle_inject(&self) -> &[f32; 4] {
        &self.inject
    }
    pub(in super::super) fn validate_origin(&self, binding: &BindingIdentity, role: GrRole) -> Result<()> {
        if !self.binding.matches(binding) || self.role != role {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in super::super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(in super::super) fn mixed(&self) -> &[f32] {
        &self.mixed
    }
}
impl InjectedResidual {
    pub(super) fn from_candidates(
        identity: TokenLayer,
        binding: BindingIdentity,
        role: GrRole,
        streams: Box<[f32]>,
    ) -> Result<Self> {
        if !matches!(role, GrRole::Attention(layer) | GrRole::Ffn(layer) if layer == identity.layer().get())
        {
            return Err(Error::IdentityMismatch);
        }
        validate_streams(&streams)?;
        Ok(Self {
            identity,
            binding,
            role,
            streams,
        })
    }
    pub(in super::super) fn validate_origin(&self, binding: &BindingIdentity, role: GrRole) -> Result<()> {
        if !self.binding.matches(binding) || self.role != role {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in super::super) fn streams(&self) -> &[f32] {
        &self.streams
    }
}
