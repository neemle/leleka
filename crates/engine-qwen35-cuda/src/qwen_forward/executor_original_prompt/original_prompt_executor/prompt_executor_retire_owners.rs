//! Methods of `OriginalPromptExecutor`: `close_inner`, `retire_device_owners`, `retire_mtp_and_layers`.
//! Split out of `original_prompt_executor` to keep its files under the line limit.

use super::{Error, OriginalPromptExecutor, Result, driver_error};

impl<'ctx> OriginalPromptExecutor<'ctx> {
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        let mut first = None;
        self.retire_device_owners(&mut first);
        self.retire_mtp_and_layers(&mut first);
        self.failed = true;
        first.map_or(Ok(()), Err)
    }

    /// Closes the prompt device owners; the first refusal is kept, every owner is still closed.
    fn retire_device_owners(&mut self, first: &mut Option<Error>) {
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
    }

    /// Closes the full MTP owner and the twelve resident QSA layers.
    fn retire_mtp_and_layers(&mut self, first: &mut Option<Error>) {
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
    }
}
