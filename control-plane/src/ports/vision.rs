//! The resident image encoder, as the Responses handler uses it.

use std::path::PathBuf;

use super::BoxFuture;
use crate::vision::{Encoded, Keep, VisionError};

/// What `AppState` holds.
pub type SharedVisionEncoder = std::sync::Arc<dyn VisionEncoder>;

pub trait VisionEncoder: Send + Sync {
    /// Encode the pictures in turn, while the engine is idle: the engine and the encoder are separate processes that
    /// must not use the GPU at the same time.
    fn encode_all<'a>(
        &'a self,
        sources: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Encoded>, VisionError>>;

    /// The embeddings file of one request: the encoded pictures in prompt order, and the guard that removes it.
    fn combine<'a>(
        &'a self,
        images: &'a [Encoded],
    ) -> BoxFuture<'a, Result<(PathBuf, Keep), VisionError>>;
}
