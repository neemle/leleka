//! Complete UTF-8 text out of a byte stream that may end inside a character.

/// The complete UTF-8 text at the front of `pending`, removed from it. An invalid byte run becomes one U+FFFD;
/// a character that is cut at the end stays in `pending` until more bytes arrive, or, when `finish` is set,
/// becomes U+FFFD.
pub(super) fn drain_utf8(pending: &mut Vec<u8>, finish: bool) -> String {
    let mut output = String::new();
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(text) => {
                output.push_str(text);
                pending.clear();
            }
            Err(error) => {
                let valid = error.valid_up_to();
                if valid > 0 {
                    output.push_str(std::str::from_utf8(&pending[..valid]).expect("UTF-8 prefix"));
                    pending.drain(..valid);
                }
                if let Some(invalid) = error.error_len() {
                    output.push('\u{fffd}');
                    pending.drain(..invalid);
                } else if finish {
                    output.push('\u{fffd}');
                    pending.clear();
                } else {
                    break;
                }
            }
        }
    }
    output
}
