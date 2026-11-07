//! Moved out of the parent module by STRA-338: fn gate_up_row, fn down_row, impl Refusal, impl std_fmt_Display, fn
//! sha_hex, fn take_buffer ....

#[allow(unused_imports)]
use super::*;

pub(super) fn gate_up_row(id: i32) -> Option<&'static (i32, GateUpFormat, usize, usize, &'static str)> {
    GATE_UP.iter().find(|r| r.0 == id)
}
pub(super) fn down_row(id: i32) -> Option<&'static (i32, DownFormat, usize, usize, &'static str)> {
    DOWN.iter().find(|r| r.0 == id)
}
impl Refusal {
    pub(super) fn new(file: &str, reason: impl Into<String>) -> Self {
        Self { file: file.to_owned(), reason: reason.into(), incomplete: false }
    }
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.incomplete {
            write!(f, "incomplete directory: {}: {}", self.file, self.reason)
        } else {
            write!(f, "REFUSED {}: {}", self.file, self.reason)
        }
    }
}

// ------------------------------------------------------------------------------------------------ helpers

pub(super) fn sha_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The only place a buffer is taken from a length that came from a file; every caller validates the length first.
pub(super) fn take_buffer(len: usize) -> Result<Vec<u8>, String> {
    BUFFERS.with(|c| c.set(c.get() + 1));
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| format!("a buffer of {len} bytes was refused"))?;
    v.resize(len, 0);
    Ok(v)
}

/// Little-endian words of a byte slice (a trailing partial word is ignored; callers pass exact multiples).
pub(super) fn words_le(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

pub(super) fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

pub(super) fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub(super) fn utc_of(secs: u64) -> String {
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    let s = secs % 86_400;
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", s / 3600, s % 3600 / 60, s % 60)
}

pub(super) fn now_utc() -> String {
    utc_of(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()))
}

pub(super) fn is_utc(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 20
        && b.iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b'-',
            10 => *c == b'T',
            13 | 16 => *c == b':',
            19 => *c == b'Z',
            _ => c.is_ascii_digit(),
        })
}

pub(super) fn is_hex(s: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&s.len()) && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

pub(super) fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}
