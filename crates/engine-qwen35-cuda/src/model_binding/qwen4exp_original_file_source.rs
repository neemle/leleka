//! Original immutable file-source admission from this actual selected artifact.
use super::{InputBindingError, InputResult, ModelBinding};
use leleka_model_format::qwen4exp::FileExpertSourceLease;
impl ModelBinding {
    pub(crate) fn original_file_expert_source(&self) -> InputResult<FileExpertSourceLease> {
        let artifact = self.artifact.try_borrow().map_err(|_| InputBindingError::Busy)?;
        let lease = artifact.file_expert_source_lease().map_err(|_| InputBindingError::Read)?;
        artifact.validate_file_expert_source(&lease).map_err(|_| InputBindingError::Geometry)?;
        Ok(lease)
    }
    pub(crate) fn validate_original_file_expert_source(&self, lease: &FileExpertSourceLease) -> InputResult<()> {
        self.artifact
            .try_borrow()
            .map_err(|_| InputBindingError::Busy)?
            .validate_file_expert_source(lease)
            .map_err(|_| InputBindingError::Geometry)
    }
}
