//! How one generation ends short of a terminal: cancelled by the caller, or failed with a backend error. Shared by the
//! Original serve runner and the preview generation loop.
use super::BackendError;

pub(super) enum GenerationFailure {
    Cancelled,
    Backend(BackendError),
}
impl From<BackendError> for GenerationFailure {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}
