//! The `Display` and `Error` text of `TokenizerError`, and the byte-to-character alphabet (`byte_alphabet`,
//! `byte_chars`) the byte-level BPE uses.
//! Kept apart from `codec` so the messages and the fixed alphabet can be read without the encoder.

use super::{TokenizerError, fmt};

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(what) => write!(f, "tokenizer data missing: {what}"),
            Self::Invalid(what) => write!(f, "invalid tokenizer data: {what}"),
            Self::Unsupported(what) => write!(f, "unsupported tokenizer: {what}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

/// The GPT-2 byte-to-character alphabet, indexed by byte (tests and tools).
pub fn byte_alphabet() -> [char; 256] {
    byte_chars()
}

/// The GPT-2 byte-to-character map: printable bytes map to themselves, the others to 256 and up.
pub(super) fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for (b, slot) in table.iter_mut().enumerate() {
        let printable = matches!(b, 33..=126 | 161..=172 | 174..=255);
        *slot = if printable {
            char::from_u32(b as u32).expect("latin-1 scalar")
        } else {
            let c = char::from_u32(next).expect("scalar below the surrogates");
            next += 1;
            c
        };
    }
    table
}
