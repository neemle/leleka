//! Validation of the SSH profile fields and the fixed option list of every `ssh` command line.
use std::path::Path;

/// Options of every connection: batch mode, pinned host keys and no forwarding.
pub(super) const BASE_OPTIONS: [&str; 13] = [
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "PermitLocalCommand=no",
    "-o",
    "ConnectTimeout=8",
];

pub(super) fn valid_ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
}

pub(super) fn valid_host(host: &str) -> bool {
    !host.is_empty()
        && host.len() <= 253
        && host.as_bytes()[0].is_ascii_alphanumeric()
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-:".contains(&b))
}

/// `-i <path>` for an identity file reference, which must be an absolute path without control characters.
pub(super) fn identity_args(path: &str) -> Result<[String; 2], String> {
    if !Path::new(path).is_absolute() || path.len() > 4096 || path.chars().any(char::is_control) {
        return Err("SSH identity must be an absolute key-file reference".into());
    }
    Ok(["-i".into(), path.to_owned()])
}
