//! Binding of the conversation policy to a session's device state: the
//! [`SessionEngine`] over any [`StateMemory`] that can also zero a session and
//! resynchronise the drafter. Production implements `SessionDevice` on the CUDA
//! owners of the session (see the CUDA-driver conversation device); tests use
//! host memory.

use super::cache::{ConversationCheckpoint, ConversationKvReuse, SavedConversation};
use super::manager::SessionEngine;
use super::model::{ConvError, ConvResult, ModelGeometry, QsaDesc, SessionSpec, StateMemory};
use super::snapshot::{
    ConversationView, RestoreOutcome, snapshot_bytes, snapshot_capture_bytes, snapshot_restore,
    snapshot_save, snapshot_validate,
};
use super::state::{checkpoint_restore, checkpoint_save};

/// Session operations beyond raw state access.
pub trait SessionDevice: StateMemory {
    /// `session_zero` plus stream synchronisation: a fresh sequence.
    fn zero_session(&mut self) -> Result<(), String>;
    /// `mtp.kv_restore(resume)`.
    fn restore_draft(&mut self, resume: usize) -> Result<(), String>;
    /// Control-vector enable state for the next request.
    fn set_steering(&mut self, _enabled: bool) {}
    /// Available host physical memory right now; `None` when unknown. The runtime's devices read the memory governor
    /// or `/proc/meminfo` (`leleka-runtime::conversation::memory::available_memory`).
    fn available_memory(&mut self) -> Option<u64>;
}

/// [`SessionEngine`] over one session's geometry, carve and draft state.
pub struct DeviceEngine<'a, D: SessionDevice> {
    pub device: &'a mut D,
    pub geometry: &'a ModelGeometry,
    pub session: &'a SessionSpec,
    pub draft: &'a QsaDesc,
}

fn device_error(what: &str, message: String) -> ConvError {
    ConvError(format!("{what}: {message}"))
}

impl<D: SessionDevice> SessionEngine for DeviceEngine<'_, D> {
    fn snapshot_bytes(&mut self, view: &ConversationView<'_>) -> ConvResult<usize> {
        snapshot_bytes(view, self.session, self.geometry, self.draft)
    }

    fn snapshot_capture_bytes(
        &mut self,
        reuse: &ConversationKvReuse,
        view: &ConversationView<'_>,
    ) -> ConvResult<usize> {
        snapshot_capture_bytes(reuse, view, self.session, self.geometry, self.draft)
    }

    fn snapshot_save(
        &mut self,
        view: &ConversationView<'_>,
        reuse: ConversationKvReuse,
        reused_bytes: &mut usize,
    ) -> ConvResult<SavedConversation> {
        snapshot_save(
            view,
            self.session,
            self.geometry,
            self.draft,
            self.device,
            reuse,
            Some(reused_bytes),
        )
    }

    fn snapshot_validate(&mut self, image: &SavedConversation) -> ConvResult<()> {
        snapshot_validate(image, self.session, self.geometry, self.draft)
    }

    fn snapshot_restore(&mut self, image: &SavedConversation) -> RestoreOutcome {
        snapshot_restore(image, self.session, self.geometry, self.draft, self.device)
    }

    fn checkpoint_save(&mut self, c: &mut ConversationCheckpoint) -> ConvResult<()> {
        checkpoint_save(c, self.session, self.geometry, self.device)
    }

    fn checkpoint_restore(&mut self, c: &ConversationCheckpoint) -> ConvResult<()> {
        checkpoint_restore(c, self.session, self.geometry, self.device)
    }

    fn synchronize(&mut self) -> ConvResult<()> {
        self.device
            .synchronize()
            .map_err(|message| device_error("conversation snapshot synchronize", message))
    }

    fn zero_session(&mut self) -> ConvResult<()> {
        self.device
            .zero_session()
            .map_err(|message| device_error("zeroing the session", message))
    }

    fn restore_draft(&mut self, resume: usize) -> ConvResult<()> {
        self.device
            .restore_draft(resume)
            .map_err(|message| device_error("restoring the draft ring", message))
    }

    fn set_steering(&mut self, enabled: bool) {
        self.device.set_steering(enabled);
    }

    fn available_memory(&mut self) -> Option<u64> {
        self.device.available_memory()
    }
}
