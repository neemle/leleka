//! Bounded build-time payload copying, shared with ordinary unit tests.
use std::io::{self, Read, Write};

use sha2::{Digest, Sha256};

pub const MAX_BYTES: u64 = 1024 * 1024 * 1024;
const BUFFER_BYTES: usize = 64 * 1024;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// On error the destination may be partial and must not be published as a payload.
pub fn copy_verified(
    source: impl Read,
    destination: impl Write,
    arch: &str,
    digest: &str,
    revision: &str,
) -> io::Result<u64> {
    let payload = ClaimedPayload {
        arch,
        digest,
        revision,
    };
    copy_with_limit(source, destination, payload, MAX_BYTES)
}

/// What the payload is claimed to be: its target architecture, SHA256 and source revision.
#[derive(Clone, Copy)]
struct ClaimedPayload<'a> {
    arch: &'a str,
    digest: &'a str,
    revision: &'a str,
}

fn copy_with_limit(
    mut source: impl Read,
    mut destination: impl Write,
    payload: ClaimedPayload<'_>,
    limit: u64,
) -> io::Result<u64> {
    let ClaimedPayload {
        arch,
        digest,
        revision,
    } = payload;
    check_provenance(digest, revision)?;
    let machine = elf_machine(arch)?;
    let header = read_header(&mut source, machine)?;
    let total = header.len() as u64;
    if total > limit {
        return Err(invalid("embedded engine exceeds size limit"));
    }
    let mut hash = Sha256::new();
    hash.update(header);
    destination.write_all(&header)?;
    let total = copy_body(&mut source, &mut destination, &mut hash, total, limit)?;
    if hex_digest(&hash.finalize()) != digest.to_ascii_lowercase() {
        return Err(invalid("embedded engine SHA256 mismatch"));
    }
    destination.flush()?;
    Ok(total)
}

fn is_hex_of_length(text: &str, length: usize) -> bool {
    text.len() == length && text.bytes().all(|b| b.is_ascii_hexdigit())
}

fn check_provenance(digest: &str, revision: &str) -> io::Result<()> {
    if !is_hex_of_length(digest, 64) {
        return Err(invalid(
            "embedded engine SHA256 must be 64 hexadecimal characters",
        ));
    }
    if !is_hex_of_length(revision, 40) {
        return Err(invalid(
            "embedded engine source revision must be a full 40-character Git SHA",
        ));
    }
    Ok(())
}

/// The ELF `e_machine` value of a supported target architecture.
fn elf_machine(arch: &str) -> io::Result<u16> {
    match arch {
        "x86_64" => Ok(62),
        "aarch64" => Ok(183),
        _ => Err(invalid(
            "embedded engines support Linux x86_64 or aarch64 only",
        )),
    }
}

fn read_header(source: &mut impl Read, machine: u16) -> io::Result<[u8; 64]> {
    let mut header = [0; 64];
    source.read_exact(&mut header)?;
    if &header[..7] != b"\x7fELF\x02\x01\x01"
        || !matches!(u16::from_le_bytes([header[16], header[17]]), 2 | 3)
        || u16::from_le_bytes([header[18], header[19]]) != machine
    {
        return Err(invalid(
            "embedded engine must be an ELF64 little-endian executable for the target architecture",
        ));
    }
    Ok(header)
}

/// Copies the rest of `source` after the header, hashing it; returns the total byte count including the header.
fn copy_body(
    source: &mut impl Read,
    destination: &mut impl Write,
    hash: &mut Sha256,
    mut total: u64,
    limit: u64,
) -> io::Result<u64> {
    let mut buffer = [0; BUFFER_BYTES];
    loop {
        // At the limit, read only one extra byte to distinguish EOF from overflow.
        let available = (limit - total + 1).min(BUFFER_BYTES as u64) as usize;
        let count = match source.read(&mut buffer[..available]) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if count == 0 {
            break;
        }
        total += count as u64;
        if total > limit {
            return Err(invalid("embedded engine exceeds size limit"));
        }
        hash.update(&buffer[..count]);
        destination.write_all(&buffer[..count])?;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(size: usize) -> Vec<u8> {
        let mut elf = vec![0x5a; size];
        elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        elf[16..18].copy_from_slice(&3u16.to_le_bytes());
        elf[18..20].copy_from_slice(&62u16.to_le_bytes());
        elf
    }

    #[test]
    fn payload_digest_architecture_and_provenance_are_required() {
        let mut elf = fixture(64);
        let digest = hex_digest(&Sha256::digest(&elf));
        let rev = "a".repeat(40);
        assert!(copy_verified(&elf[..], io::sink(), "x86_64", &digest, &rev).is_ok());
        assert!(copy_verified(&elf[..], io::sink(), "aarch64", &digest, &rev).is_err());
        assert!(copy_verified(&elf[..], io::sink(), "x86_64", &"0".repeat(64), &rev).is_err());
        assert!(copy_verified(&elf[..], io::sink(), "x86_64", &digest, "untracked").is_err());
        elf[4] = 1;
        assert!(copy_verified(&elf[..], io::sink(), "x86_64", &digest, &rev).is_err());
        assert!(copy_verified(&b"#!/bin/sh"[..], io::sink(), "x86_64", &digest, &rev).is_err());
    }

    #[test]
    fn copy_is_exact_bounded_and_rejects_overflow_without_copying_extra_bytes() {
        let elf = fixture(BUFFER_BYTES * 2 + 19);
        let digest = hex_digest(&Sha256::digest(&elf));
        let rev = "a".repeat(40);
        let mut output = Vec::new();
        let mut input = io::Cursor::new(&elf);
        let payload = ClaimedPayload {
            arch: "x86_64",
            digest: &digest,
            revision: &rev,
        };
        assert_eq!(
            copy_with_limit(&mut input, &mut output, payload, elf.len() as u64).unwrap(),
            elf.len() as u64
        );
        assert_eq!(output, elf);
        output.clear();
        input.set_position(0);
        let cap = BUFFER_BYTES as u64;
        assert!(copy_with_limit(&mut input, &mut output, payload, cap).is_err());
        assert_eq!(input.position(), cap + 1);
        assert!(output.len() as u64 <= cap);
    }

    struct BrokenWriter;
    impl Write for BrokenWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("fixture write failed"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct InterruptedOnce<'a> {
        inner: &'a mut dyn Read,
        first: &'a mut bool,
    }
    impl Read for InterruptedOnce<'_> {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            assert!(out.len() <= BUFFER_BYTES);
            if std::mem::take(self.first) {
                return Err(io::ErrorKind::Interrupted.into());
            }
            self.inner.read(out)
        }
    }

    #[test]
    fn io_errors_and_truncated_sources_do_not_pass_verification() {
        let elf = fixture(BUFFER_BYTES + 31);
        let digest = hex_digest(&Sha256::digest(&elf));
        let rev = "a".repeat(40);
        assert!(copy_verified(&elf[..], BrokenWriter, "x86_64", &digest, &rev).is_err());
        assert!(copy_verified(&elf[..elf.len() - 1], io::sink(), "x86_64", &digest, &rev).is_err());
        let mut interrupted = true;
        let mut input = io::Cursor::new(&elf);
        let source = io::Read::by_ref(&mut input);
        assert!(
            copy_verified(
                InterruptedOnce {
                    inner: source,
                    first: &mut interrupted
                },
                io::sink(),
                "x86_64",
                &digest,
                &rev
            )
            .is_ok()
        );
    }
}
