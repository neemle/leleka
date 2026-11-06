//! The reasoning text of a stream that ends with `</think>`, cut out of the byte pieces as they arrive.

use super::utf8::drain_utf8;

const MARKER: &[u8] = b"</think>";

/// Splits the reasoning off a byte stream: the text before `</think>`, which may arrive across pieces.
#[derive(Default)]
pub(super) struct ReasoningSplit {
    pending: Vec<u8>,
    ended: bool,
}

impl ReasoningSplit {
    /// The reasoning text that `bytes` complete; nothing once `</think>` was seen.
    pub(super) fn push(&mut self, bytes: &[u8]) -> String {
        if self.ended {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        if let Some(at) = self
            .pending
            .windows(MARKER.len())
            .position(|part| part == MARKER)
        {
            let text = String::from_utf8_lossy(&self.pending[..at]).into_owned();
            self.pending.clear();
            self.ended = true;
            return text;
        }
        self.drain_complete()
    }

    /// The complete text so far, keeping back the bytes that may start `</think>`.
    fn drain_complete(&mut self) -> String {
        let keep = (1..MARKER.len())
            .rev()
            .find(|n| self.pending.ends_with(&MARKER[..*n]))
            .unwrap_or(0);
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
