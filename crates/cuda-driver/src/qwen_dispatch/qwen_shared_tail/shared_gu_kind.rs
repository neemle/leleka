//! Per-kind constants of the shared-expert weights (index and byte size of each gate/up and down format),
//! the accessors of a finished shared-tail run, and the context method that creates the workspace.

use super::{
    Context, Result, SharedDownKind, SharedExpertWorkspace, SharedGuKind, SharedTailCompletion, SharedTailRefusal,
};

impl SharedGuKind {
    pub(super) fn index(self) -> usize {
        match self {
            Self::Q4K => 0,
            Self::Q5K => 1,
            Self::Q6K => 2,
            Self::Iq4Xs => 3,
        }
    }
    pub fn weight_bytes(self) -> usize {
        match self {
            Self::Q4K => 921_600,
            Self::Q5K => 1_126_400,
            Self::Q6K => 1_344_000,
            Self::Iq4Xs => 870_400,
        }
    }
}
impl SharedDownKind {
    pub(super) fn index(self) -> usize {
        match self {
            Self::Q8_0 => 0,
            Self::Iq4Nl => 1,
        }
    }
    pub fn weight_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 1_740_800,
            Self::Iq4Nl => 921_600,
        }
    }
}
impl SharedTailCompletion<'_, '_> {
    pub fn numerical_refusal(&self) -> Option<SharedTailRefusal> {
        self.refusal.map(|x| x.0)
    }
    pub fn refusal_stage(&self) -> Option<&'static str> {
        self.refusal.map(|x| x.1)
    }
    pub fn into_final_values(self) -> std::result::Result<Box<[f32]>, SharedTailRefusal> {
        if let Some((error, _)) = self.refusal {
            return Err(error);
        }
        // The immutable generation is inseparable from the exclusive workspace loan.
        debug_assert_eq!(self.generation, self.workspace.generation);
        debug_assert!(self.statuses.iter().all(|status| *status == 0));
        debug_assert!(self.scalar.is_finite() && (0.0..=1.0).contains(&self.scalar));
        Ok(self.values)
    }
}
impl Context<'_> {
    pub fn shared_expert_workspace(&self) -> Result<SharedExpertWorkspace<'_>> {
        SharedExpertWorkspace::new(self)
    }
}
