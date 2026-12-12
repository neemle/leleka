//! Windows power requests (`PowerCreateRequest` / `PowerSetRequest`), listed with their reason by
//! `powercfg /requests`. Windows drops them with the handle, so a process that dies holds nothing.
//!
//! What is asked, per the `PowerSetRequest` documentation:
//! * `SystemRequired`: the system does not enter sleep after a period of user inactivity.
//! * `ExecutionRequired`: the process is not suspended by process lifetime management. Asked too because on a Modern
//!   Standby machine the screen going off starts standby, and staying out of sleep alone does not keep a process
//!   running there.
//! * `DisplayRequired` (opt-in): the screen stays on. It is only reliable together with `SystemRequired`, which the
//!   caller always holds first.
//!
//! What no request does: on battery a Modern Standby machine ends the first two 5 minutes after its sleep timeout;
//! the power button, the lid and Start > Sleep end all of them; none changes the GPU's power limit.

use leleka_engine_core::host_activity::{KeepUp, PowerRequests};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Power::{
    POWER_REQUEST_TYPE, PowerClearRequest, PowerCreateRequest, PowerRequestDisplayRequired,
    PowerRequestExecutionRequired, PowerRequestSystemRequired, PowerSetRequest,
};
use windows_sys::Win32::System::SystemServices::POWER_REQUEST_CONTEXT_VERSION;
use windows_sys::Win32::System::Threading::{
    POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT, REASON_CONTEXT_0,
};

/// What `powercfg /requests` shows next to the process.
const REASON: &str = "Leleka is running a model (load, prefill or decode)";

pub(crate) struct WindowsPowerRequests {
    /// `None`: Windows refused to create the request object.
    handle: Option<HANDLE>,
}

// SAFETY: a power request handle is a kernel object that any thread may set, clear and close.
unsafe impl Send for WindowsPowerRequests {}
unsafe impl Sync for WindowsPowerRequests {}

impl WindowsPowerRequests {
    pub(crate) fn new() -> Self {
        let mut reason: Vec<u16> = REASON.encode_utf16().chain([0]).collect();
        let context = REASON_CONTEXT {
            Version: POWER_REQUEST_CONTEXT_VERSION,
            Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
            Reason: REASON_CONTEXT_0 {
                SimpleReasonString: reason.as_mut_ptr(),
            },
        };
        // SAFETY: `context` and the NUL-terminated string it points to live across the call, which copies them.
        let handle = unsafe { PowerCreateRequest(&context) };
        let created = !handle.is_null() && handle != INVALID_HANDLE_VALUE;
        if !created {
            report("create");
        }
        Self {
            handle: created.then_some(handle),
        }
    }

    fn set(&self, kind: POWER_REQUEST_TYPE, name: &str) -> bool {
        // SAFETY: a live request handle owned by `self`.
        let set = self
            .handle
            .is_some_and(|handle| unsafe { PowerSetRequest(handle, kind) } != 0);
        if !set {
            report(name);
        }
        set
    }

    fn clear(&self, kind: POWER_REQUEST_TYPE) {
        if let Some(handle) = self.handle {
            // SAFETY: a live request handle owned by `self`; clearing a type that is not set only fails.
            unsafe { PowerClearRequest(handle, kind) };
        }
    }
}

impl PowerRequests for WindowsPowerRequests {
    fn request(&self, what: KeepUp) -> bool {
        match what {
            KeepUp::Machine => {
                let system = self.set(PowerRequestSystemRequired, "system");
                let execution = self.set(PowerRequestExecutionRequired, "execution");
                system || execution
            }
            KeepUp::Display => self.set(PowerRequestDisplayRequired, "display"),
        }
    }

    fn release(&self, what: KeepUp) {
        match what {
            KeepUp::Machine => {
                self.clear(PowerRequestExecutionRequired);
                self.clear(PowerRequestSystemRequired);
            }
            KeepUp::Display => self.clear(PowerRequestDisplayRequired),
        }
    }
}

impl Drop for WindowsPowerRequests {
    fn drop(&mut self) {
        if let Some(handle) = self.handle {
            // SAFETY: the handle this value created, closed once.
            unsafe { CloseHandle(handle) };
        }
    }
}

/// The machine may sleep during the work: worth a line, not worth failing the request.
fn report(what: &str) {
    leleka_obs::emit(
        leleka_obs::Level::Warn,
        "engine",
        "power_request_refused",
        &[("kind", leleka_obs::V::Str(what))],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs no elevation: it shows that Windows accepts the calls. What `powercfg /requests` lists is not observed.
    #[test]
    fn windows_accepts_and_releases_each_request() {
        let requests = WindowsPowerRequests::new();
        assert!(requests.handle.is_some(), "PowerCreateRequest refused");
        assert!(requests.set(PowerRequestSystemRequired, "system"));
        assert!(requests.set(PowerRequestExecutionRequired, "execution"));
        requests.release(KeepUp::Machine);
        // SAFETY: a live request handle; the release above already cleared this type, so there is nothing to clear.
        let cleared_again =
            unsafe { PowerClearRequest(requests.handle.unwrap(), PowerRequestSystemRequired) };
        assert_eq!(
            cleared_again, 0,
            "the release really cleared the system request"
        );
    }
}
