//! Moved out of the parent module by STRA-338: impl OriginalGraphResources_for_OriginalNativeEmbedRows.

#[allow(unused_imports)]
use super::*;

impl OriginalGraphResources for OriginalNativeEmbedRows<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        OriginalNativeEmbedRows::validate_context(self, c)
    }
}
