//! Reads control-vector GGUF files: the byte Cursor, header, metadata and tensor-info parsing (v2/v3, little endian),
//! f32 tensor values, the default Options, and the C strtol helper the engine parses numbers with.

use super::{Cursor, Mode, Options, VectorFile, VectorTensor};

impl<'a> Cursor<'a> {
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|end| *end <= self.bytes.len())
            .ok_or("GGUF file is truncated")?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    pub(super) fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    pub(super) fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    pub(super) fn string(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.u64()?).map_err(|_| "GGUF string is too long")?;
        if len > 1 << 24 {
            return Err("GGUF string is too long".into());
        }
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }
}

/// Skip (or read, for strings) one metadata value of type `kind`.
pub(super) fn value(cursor: &mut Cursor<'_>, kind: u32) -> Result<Option<String>, String> {
    let fixed = |bytes: usize, cursor: &mut Cursor<'_>| cursor.take(bytes).map(|_| None);
    match kind {
        0 | 1 | 7 => fixed(1, cursor),
        2 | 3 => fixed(2, cursor),
        4..=6 => fixed(4, cursor),
        10..=12 => fixed(8, cursor),
        8 => cursor.string().map(Some),
        9 => skip_array(cursor).map(|()| None),
        other => Err(format!("unknown GGUF metadata type {other}")),
    }
}

fn skip_array(cursor: &mut Cursor<'_>) -> Result<(), String> {
    let element = cursor.u32()?;
    let count = cursor.u64()?;
    if count > 1 << 28 {
        return Err("GGUF array is too long".into());
    }
    for _ in 0..count {
        value(cursor, element)?;
    }
    Ok(())
}

/// One tensor-info record of the GGUF header.
struct Info {
    name: String,
    kind: u32,
    elements: u64,
    offset: u64,
}

/// Parse a GGUF v2/v3 file held in memory (little endian).
pub fn parse_gguf(bytes: &[u8]) -> Result<VectorFile, String> {
    let mut cursor = Cursor { bytes, at: 0 };
    let (tensors, entries) = read_header(&mut cursor)?;
    let mut file = VectorFile::default();
    let alignment = read_metadata(&mut cursor, entries, &mut file)?;
    let infos = read_infos(&mut cursor, tensors)?;
    let data_start = (cursor.at as u64).div_ceil(alignment) * alignment;
    for info in infos {
        let values = read_values(bytes, &info, data_start)?;
        file.tensors.push(VectorTensor {
            name: info.name,
            kind: info.kind,
            elements: info.elements,
            values,
        });
    }
    Ok(file)
}

/// Magic, version and the tensor and metadata counts.
fn read_header(cursor: &mut Cursor<'_>) -> Result<(u64, u64), String> {
    if cursor.take(4)? != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    let version = cursor.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let tensors = cursor.u64()?;
    let entries = cursor.u64()?;
    if tensors > 1 << 20 || entries > 1 << 20 {
        return Err("GGUF header counts are implausible".into());
    }
    Ok((tensors, entries))
}

/// Reads the metadata entries into `file`; returns the data alignment.
fn read_metadata(
    cursor: &mut Cursor<'_>,
    entries: u64,
    file: &mut VectorFile,
) -> Result<u64, String> {
    let mut alignment = 32u64;
    for _ in 0..entries {
        let key = cursor.string()?;
        let kind = cursor.u32()?;
        if key == "general.alignment" && kind == 4 {
            alignment = u64::from(cursor.u32()?).max(1);
            continue;
        }
        let text = value(cursor, kind)?;
        match key.as_str() {
            "general.architecture" => file.architecture = text,
            "controlvector.model_hint" => file.model_hint = text,
            _ => {}
        }
    }
    Ok(alignment)
}

fn read_infos(cursor: &mut Cursor<'_>, tensors: u64) -> Result<Vec<Info>, String> {
    let mut infos = Vec::new();
    for _ in 0..tensors {
        let name = cursor.string()?;
        let dims = cursor.u32()?;
        if dims > 8 {
            return Err("GGUF tensor has too many dimensions".into());
        }
        let mut elements = 1u64;
        for _ in 0..dims {
            elements = elements
                .checked_mul(cursor.u64()?)
                .ok_or("GGUF tensor is too large")?;
        }
        let kind = cursor.u32()?;
        let offset = cursor.u64()?;
        infos.push(Info {
            name,
            kind,
            elements,
            offset,
        });
    }
    Ok(infos)
}

/// The f32 values of a tensor (empty for other kinds); the bytes must hold them.
fn read_values(bytes: &[u8], info: &Info, data_start: u64) -> Result<Vec<f32>, String> {
    if info.kind != 0 {
        return Ok(Vec::new());
    }
    let begin = data_start
        .checked_add(info.offset)
        .ok_or("GGUF tensor offset overflows")?;
    let len = info
        .elements
        .checked_mul(4)
        .ok_or("GGUF tensor is too large")?;
    let end = begin
        .checked_add(len)
        .ok_or("GGUF tensor offset overflows")?;
    let data = usize::try_from(begin)
        .ok()
        .zip(usize::try_from(end).ok())
        .and_then(|(b, e)| bytes.get(b..e))
        .ok_or("GGUF tensor data is truncated")?;
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

impl Default for Options {
    fn default() -> Self {
        Self {
            first: -1,
            last: -1,
            mode: Mode::Add,
            single: -1,
        }
    }
}

/// C `strtol(s, nullptr, 10)`: whitespace, sign, digits; no digits is 0.
pub(super) fn strtol(text: &str) -> i64 {
    let trimmed = text.trim_start();
    let (negative, digits) = match trimmed.as_bytes().first() {
        Some(b'-') => (true, &trimmed[1..]),
        Some(b'+') => (false, &trimmed[1..]),
        _ => (false, trimmed),
    };
    let mut value: i64 = 0;
    for byte in digits.bytes().take_while(u8::is_ascii_digit) {
        value = value
            .saturating_mul(10)
            .saturating_add(i64::from(byte - b'0'));
    }
    if negative { -value } else { value }
}
