//! A verified artifact together with the serving context and the settings the model is bound under.

use super::Qwen4ExpArtifact;
use crate::settings::Settings;
use leleka_cuda_driver::ServingContext;
use std::sync::Arc;

/// What a binding is made from: the verified artifact, the serving context (cells, RoPE) it will serve and the
/// operator settings of this engine. The composition root of a backend makes both once and every binding takes them
/// from here; a bare artifact converts to the trained serving context and a capture of the real environment (tools and
/// tests, which are their own roots).
pub(crate) struct ServedArtifact {
    pub(super) artifact: Qwen4ExpArtifact,
    pub(super) serving: ServingContext,
    pub(super) settings: Arc<Settings>,
}

impl ServedArtifact {
    pub(crate) fn new(artifact: Qwen4ExpArtifact, serving: ServingContext, settings: Arc<Settings>) -> Self {
        Self { artifact, serving, settings }
    }
}

#[cfg(test)]
impl From<Qwen4ExpArtifact> for ServedArtifact {
    fn from(artifact: Qwen4ExpArtifact) -> Self {
        Self { artifact, serving: ServingContext::trained(), settings: Arc::new(Settings::from_environment()) }
    }
}
