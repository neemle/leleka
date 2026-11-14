//! Streaming UTF-8 decoder for token bytes: returns the longest valid text so far (bad bytes become U+FFFD) and holds
//! back an incomplete trailing character until the next push, so a character is never split across tokens.

use super::Utf8Stream;

impl Utf8Stream {
    /// Add bytes; returns the longest valid prefix of everything pending (invalid sequences become
    /// U+FFFD) and keeps an incomplete trailing character for the next call.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest = &self.pending[..];
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    out.push_str(s);
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let (good, bad) = rest.split_at(e.valid_up_to());
                    out.push_str(std::str::from_utf8(good).expect("validated prefix"));
                    match e.error_len() {
                        Some(len) => {
                            out.push('\u{FFFD}');
                            rest = &bad[len..];
                        }
                        None => {
                            rest = bad; // incomplete at the end: wait for more bytes
                            break;
                        }
                    }
                }
            }
        }
        self.pending = rest.to_vec();
        out
    }

    /// Flush an incomplete trailing character as U+FFFD.
    pub fn finish(&mut self) -> String {
        let out = if self.pending.is_empty() {
            String::new()
        } else {
            String::from_utf8_lossy(&self.pending).into_owned()
        };
        self.pending.clear();
        out
    }
}
