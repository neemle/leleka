//! Implements `OriginalGraphResources for OriginalNativeEmbedRows`.
//! Split out of `native_head` to keep its files under the line limit.

use super::{Context, OriginalGraphResources, OriginalNativeEmbedRows, Result};

impl OriginalGraphResources for OriginalNativeEmbedRows<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        OriginalNativeEmbedRows::validate_context(self, c)
    }
}
