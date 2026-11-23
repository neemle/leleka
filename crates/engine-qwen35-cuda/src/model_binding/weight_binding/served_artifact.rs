//! A verified artifact together with the serving context the model is bound under.

use super::Qwen4ExpArtifact;
use leleka_cuda_driver::ServingContext;

/// What a binding is made from: the verified artifact and the serving context (cells, RoPE) it will serve. The
/// composition root of a backend makes the serving context once and every binding takes it from here; a bare
/// artifact converts to the trained serving context (tools and tests that serve the trained 262144 cells).
pub(crate) struct ServedArtifact {
    pub(super) artifact: Qwen4ExpArtifact,
    pub(super) serving: ServingContext,
}

impl ServedArtifact {
    pub(crate) fn new(artifact: Qwen4ExpArtifact, serving: ServingContext) -> Self {
        Self { artifact, serving }
    }
}

impl From<Qwen4ExpArtifact> for ServedArtifact {
    fn from(artifact: Qwen4ExpArtifact) -> Self {
        Self { artifact, serving: ServingContext::trained() }
    }
}
