//! The WebSocket handshake of RFC 6455: the answer to the client's `Sec-WebSocket-Key`.
//!
//! No sha1 crate is in `Cargo.lock` and this task adds no dependency, so the hash is written here. It is the
//! handshake hash of the protocol and not a security primitive: it proves that both ends spoke the same
//! upgrade, and the browser refuses the socket unless the value is right. The tests carry the vectors the RFC
//! gives and the SHA-1 vectors of an independent implementation (the .NET one), so a wrong round is caught by
//! both.

/// The fixed string of RFC 6455 section 1.3, joined to the key before the hash.
const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
/// A `Sec-WebSocket-Key` is 16 bytes in base64: this many characters, the last two of them padding.
const KEY_CHARS: usize = 24;
/// The base64 of 16 bytes is 22 characters of the alphabet; the two `=` that follow are the padding.
const KEY_BODY: usize = 22;

/// The `Sec-WebSocket-Accept` value for a key, or `None` when the key is not the base64 of 16 bytes the
/// protocol asks for.
pub fn accept(key: &str) -> Option<String> {
    if !is_key(key) {
        return None;
    }
    Some(base64(&sha1(format!("{key}{GUID}").as_bytes())))
}

/// The shape a `Sec-WebSocket-Key` must have: 22 characters of the base64 alphabet and the two `=` that pad
/// them. Anything else is not the base64 of 16 bytes, and the answer to it would be meaningless.
fn is_key(key: &str) -> bool {
    key.len() == KEY_CHARS
        && key.as_bytes()[KEY_BODY..] == *b"=="
        && key.as_bytes()[..KEY_BODY].iter().all(|b| b.is_ascii_alphanumeric() || *b == b'+' || *b == b'/')
}

/// SHA-1 (RFC 3174) of `bytes`. The tests carry the vectors of an independent implementation.
pub(crate) fn sha1(bytes: &[u8]) -> [u8; 20] {
    let mut state: [u32; 5] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let mut message = bytes.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&(bytes.len() as u64 * 8).to_be_bytes());
    for block in message.chunks(64) {
        mix(&mut state, block);
    }
    let mut digest = [0u8; 20];
    for (at, word) in state.iter().enumerate() {
        digest[at * 4..at * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// The 80 rounds of one 64-byte block.
fn mix(state: &mut [u32; 5], block: &[u8]) {
    let mut word = [0u32; 80];
    for (at, slot) in word.iter_mut().take(16).enumerate() {
        *slot = u32::from_be_bytes([block[at * 4], block[at * 4 + 1], block[at * 4 + 2], block[at * 4 + 3]]);
    }
    for at in 16..80 {
        word[at] = (word[at - 3] ^ word[at - 8] ^ word[at - 14] ^ word[at - 16]).rotate_left(1);
    }
    let [mut a, mut b, mut c, mut d, mut e] = *state;
    for (at, value) in word.iter().enumerate() {
        let (f, k) = round(at, b, c, d);
        let next = a.rotate_left(5).wrapping_add(f).wrapping_add(*value).wrapping_add(k).wrapping_add(e);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = next;
    }
    for (slot, value) in state.iter_mut().zip([a, b, c, d, e]) {
        *slot = slot.wrapping_add(value);
    }
}

/// The choice and the constant of round `at`.
fn round(at: usize, b: u32, c: u32, d: u32) -> (u32, u32) {
    match at {
        0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
        20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
        40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
        _ => (b ^ c ^ d, 0xCA62_C1D6),
    }
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Base64 (RFC 4648) of `bytes`, padded.
pub(crate) fn base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let bits = (u32::from(group[0]) << 16)
            | (u32::from(group.get(1).copied().unwrap_or(0)) << 8)
            | u32::from(group.get(2).copied().unwrap_or(0));
        out.push(ALPHABET[(bits >> 18) as usize & 0x3f] as char);
        out.push(ALPHABET[(bits >> 12) as usize & 0x3f] as char);
        out.push(if group.len() > 1 { ALPHABET[(bits >> 6) as usize & 0x3f] as char } else { '=' });
        out.push(if group.len() > 2 { ALPHABET[bits as usize & 0x3f] as char } else { '=' });
    }
    out
}
