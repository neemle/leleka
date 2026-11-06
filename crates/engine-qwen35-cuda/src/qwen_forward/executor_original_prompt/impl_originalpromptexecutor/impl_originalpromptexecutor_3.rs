//! Moved out of the parent module by STRA-338: impl OriginalPromptExecutor (3).

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalPromptExecutor<'ctx> {
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        let mut first = None;
        macro_rules! retire {
            ($v:expr) => {
                if let Some(owner) = $v.take() {
                    if let Err(e) = owner.close().map_err(driver_error) {
                        first.get_or_insert(e);
                    }
                }
            };
        }
        retire!(self.prompt);
        retire!(self.gdn);
        retire!(self.qsa);
        retire!(self.transport);
        retire!(self.attention);
        retire!(self.mtp_prefill);
        retire!(self.mtp_scalar);
        self.mtp_scalar_weights.take();
        self.mtp_weights.take();
        if let Some(owner) = self.mtp_full.take() {
            if let Err(error) = owner.close() {
                first.get_or_insert(error);
            }
        }
        for slot in &mut self.layers {
            if let Some(layer) = slot.take() {
                if let Err(e) = layer.close() {
                    first.get_or_insert(e);
                }
            }
        }
        self.failed = true;
        first.map_or(Ok(()), Err)
    }
}
