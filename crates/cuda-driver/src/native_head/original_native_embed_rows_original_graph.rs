//! Marks OriginalNativeEmbedRows as a graph resource by delegating context validation to it.

use super::{Context, OriginalGraphResources, OriginalNativeEmbedRows, Result};

impl OriginalGraphResources for OriginalNativeEmbedRows<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        OriginalNativeEmbedRows::validate_context(self, c)
    }
}
