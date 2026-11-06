//! The reasoning text of a stream that ends with `</think>`, cut out of the byte pieces as they arrive.

use super::utf8::drain_utf8;
use crate::think_marker;

/// Shows the reasoning of a byte stream as it arrives: the text before `</think>`, which may come across pieces.
#[derive(Default)]
pub(super) struct ReasoningPreview {
    pending: Vec<u8>,
    ended: bool,
}

impl ReasoningPreview {
    /// The reasoning text that `bytes` complete; nothing once `</think>` was seen.
    pub(super) fn push(&mut self, bytes: &[u8]) -> String {
        if self.ended {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        if let Some(at) = think_marker::find_end(&self.pending) {
            let text = String::from_utf8_lossy(&self.pending[..at]).into_owned();
            self.pending.clear();
            self.ended = true;
            return text;
        }
        self.drain_complete()
    }

    /// The complete text so far, keeping back the bytes that may start `</think>`.
    fn drain_complete(&mut self) -> String {
        let keep = think_marker::held_prefix_len(&self.pending);
        let tail = self.pending.split_off(self.pending.len() - keep);
        let text = drain_utf8(&mut self.pending, false);
        self.pending.extend_from_slice(&tail);
        text
    }

    /// What the generation left unsent when it ended.
    pub(super) fn finish(&mut self) -> String {
        drain_utf8(&mut self.pending, true)
    }
}
