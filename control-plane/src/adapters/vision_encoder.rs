//! `VisionEncoder` over the resident `strata-vision` process.

use std::path::PathBuf;

use crate::{
    ports::{BoxFuture, VisionEncoder},
    vision::{Encoded, Keep, Vision, VisionError},
};

impl VisionEncoder for Vision {
    fn encode_all<'a>(
        &'a self,
        sources: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Encoded>, VisionError>> {
        Box::pin(async move {
            // Encode only while the engine is idle: the gate is also taken for every engine generation.
            let _turn = self.gate.lock().await;
            let mut encoded = Vec::with_capacity(sources.len());
            for source in sources {
                encoded.push(self.encode(source).await?);
            }
            Ok(encoded)
        })
    }

    fn combine<'a>(
        &'a self,
        images: &'a [Encoded],
    ) -> BoxFuture<'a, Result<(PathBuf, Keep), VisionError>> {
        Box::pin(Vision::combine(self, images))
    }
}
