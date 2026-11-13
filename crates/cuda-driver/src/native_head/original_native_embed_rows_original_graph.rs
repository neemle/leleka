//! Implements `OriginalGraphResources for OriginalNativeEmbedRows`.
//! Split out of `native_head` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

impl OriginalGraphResources for OriginalNativeEmbedRows<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        OriginalNativeEmbedRows::validate_context(self, c)
    }
}
