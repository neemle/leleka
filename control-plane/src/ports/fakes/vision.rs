use std::{
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use crate::{
    ports::{BoxFuture, VisionEncoder},
    vision::{Encoded, Keep, VisionError},
};

/// An encoder that gives every picture the same number of image tokens and writes no file.
pub struct FakeVisionEncoder {
    tokens: usize,
    encoded: Mutex<Vec<String>>,
    combined: AtomicUsize,
}

impl FakeVisionEncoder {
    pub fn new(tokens_per_image: usize) -> Self {
        Self {
            tokens: tokens_per_image,
            encoded: Mutex::new(Vec::new()),
            combined: AtomicUsize::new(0),
        }
    }

    /// The sources that were encoded, in order.
    pub fn encoded(&self) -> Vec<String> {
        self.encoded.lock().unwrap().clone()
    }

    pub fn combined(&self) -> usize {
        self.combined.load(Ordering::Relaxed)
    }
}

impl VisionEncoder for FakeVisionEncoder {
    fn encode_all<'a>(
        &'a self,
        sources: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Encoded>, VisionError>> {
        Box::pin(async move {
            let mut encoded = self.encoded.lock().unwrap();
            let mut out = Vec::new();
            for source in sources {
                if source.is_empty() {
                    return Err(VisionError::Invalid("empty image".into()));
                }
                encoded.push(source.clone());
                out.push(Encoded {
                    path: PathBuf::from(format!("fake-{}.sve", encoded.len())),
                    tokens: self.tokens,
                });
            }
            Ok(out)
        })
    }

    fn combine<'a>(
        &'a self,
        _images: &'a [Encoded],
    ) -> BoxFuture<'a, Result<(PathBuf, Keep), VisionError>> {
        Box::pin(async move {
            let n = self.combined.fetch_add(1, Ordering::Relaxed);
            let path = PathBuf::from(format!("fake-request-{n}.sve"));
            Ok((path, Keep::default()))
        })
    }
}
