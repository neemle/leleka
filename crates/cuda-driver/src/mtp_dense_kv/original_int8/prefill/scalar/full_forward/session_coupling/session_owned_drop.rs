//! Teardown and graph capture of the session rope: Drop of SessionOwned (module close, leak on poison), and the capture
//! of OriginalMtpSessionRopePlan into a graph, with the sealed-asset probe.

use super::{
    Context, Error, LaunchShape, OriginalCapture, OriginalGraphResources, OriginalMtpRopeForm,
    OriginalMtpSessionRopePlan, Rc, Result, SessionOwned, checked, combine, session_legacy_asset, session_native_asset,
};

impl Drop for SessionOwned<'_> {
    fn drop(&mut self) {
        if let Some(m) = self.module.take() {
            let op = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(m.close(), g.finish()),
                    Err(e) => {
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if op.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
        }
        if self.context.is_poisoned() {
            std::mem::forget(Rc::clone(&self.tables));
            if let Some(m) = &self.mrope {
                std::mem::forget(Rc::clone(m));
            }
        }
    }
}
impl crate::original_gpu_schedule::resources::Sealed for OriginalMtpSessionRopePlan<'_> {}
impl OriginalGraphResources for OriginalMtpSessionRopePlan<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.session.validate(c)?;
        checked(c, &self.data, self.data.bytes)?;
        checked(c, &self.positions, self.positions.bytes)?;
        Ok(())
    }
}
impl OriginalMtpSessionRopePlan<'_> {
    pub(crate) fn capture(&mut self, c: &mut OriginalCapture<'_, '_>) -> Result<()> {
        self.validate_context(self.session.context)?;
        let stream = c.stream_handle(self.session.context)?;
        let index = match self.session.form {
            OriginalMtpRopeForm::NativeAnalytic => 0,
            OriginalMtpRopeForm::NativeTable => 1,
            OriginalMtpRopeForm::LegacyTable => 2,
        };
        let grid = if index == 2 { [self.heads.div_ceil(128) as u32, 1, 1] } else { [1, self.heads as u32, 1] };
        let entry = if index == 2 { 0 } else { index };
        let shape = LaunchShape::new(grid, [128, 1, 1], 0);
        let op =
            self.session.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(entry, shape, stream, &mut self.args);
        if op.is_err() {
            self.session.failed.set(true);
            self.session.context.poison();
            self.session.context.retain_driver();
        }
        op
    }
}

/// Sealed-state of the two compiled MTP session assets (probe only).
pub(crate) fn session_assets_sealed() -> [(&'static str, bool); 2] {
    [("mtp_session.native", session_native_asset().is_some()), ("mtp_session.legacy", session_legacy_asset().is_some())]
}
