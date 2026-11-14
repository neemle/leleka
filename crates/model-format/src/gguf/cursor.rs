//! Cursor: the bounded, buffered GGUF header reader. Reads little-endian scalars, strings, arrays and metadata values
//! with truncation, overflow and duplicate-key checks, and skips values without reading them.

use super::{
    BufRead, BufReader, Cursor, HashSet, MetadataValue, Read, Result, STREAM_BUFFER_BYTES, Seek, SeekFrom, value_width,
};

impl<R: Read + Seek> Cursor<R> {
    // Both parser entrypoints have already sought the same descriptor to zero.
    pub(super) fn new(file: R, size: u64) -> Self {
        Self { file: BufReader::with_capacity(STREAM_BUFFER_BYTES, file), size, position: 0 }
    }

    #[cfg(test)]
    pub(super) fn with_test_capacity(file: R, size: u64, capacity: usize) -> Self {
        assert!(capacity > 0 && capacity <= STREAM_BUFFER_BYTES);
        Self { file: BufReader::with_capacity(capacity, file), size, position: 0 }
    }

    pub(super) fn position(&mut self) -> Result<u64> {
        Ok(self.position)
    }

    pub(super) fn skip(&mut self, bytes: u64) -> Result<()> {
        let end = self.position()?.checked_add(bytes).ok_or("GGUF offset overflow")?;
        if end > self.size {
            return Err("truncated GGUF header".into());
        }
        if bytes <= self.file.buffer().len() as u64 {
            self.file.consume(bytes as usize);
        } else {
            self.file.seek(SeekFrom::Start(end))?;
        }
        self.position = end;
        Ok(())
    }

    pub(super) fn take(&mut self, size: usize) -> Result<Vec<u8>> {
        let end =
            self.position()?.checked_add(size as u64).filter(|end| *end <= self.size).ok_or("truncated GGUF header")?;
        let mut data = Vec::new();
        data.try_reserve_exact(size)?;
        data.resize(size, 0);
        self.file.read_exact(&mut data)?;
        self.position = end;
        Ok(data)
    }

    pub(super) fn u16(&mut self) -> Result<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    pub(super) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(super) fn u64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]]))
    }

    pub(super) fn string(&mut self) -> Result<String> {
        let size = self.u64()?;
        if size > 1_048_576 {
            return Err("GGUF header string is too large".into());
        }
        Ok(String::from_utf8(self.take(size as usize)?)?)
    }

    pub(super) fn string_array(&mut self, kind: u32) -> Result<Vec<String>> {
        if kind != 9 || self.u32()? != 8 {
            return Err("expected a GGUF string array".into());
        }
        let count = self.u64()?;
        if count > 1_000_000 {
            return Err("unreasonable GGUF tokenizer array count".into());
        }
        self.strings(count, "GGUF tokenizer array size overflow", "GGUF tokenizer array exceeds 512 MiB")
    }

    /// `count` strings whose total length stays below 512 MiB; the messages name the array kind that failed.
    fn strings(&mut self, count: u64, overflow: &'static str, exceeds: &'static str) -> Result<Vec<String>> {
        let mut total = 0u64;
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let value = self.string()?;
            total = total.checked_add(value.len() as u64).ok_or(overflow)?;
            if total > 512 * 1024 * 1024 {
                return Err(exceeds.into());
            }
            values.push(value);
        }
        Ok(values)
    }

    pub(super) fn integer_array(&mut self, kind: u32) -> Result<Vec<u32>> {
        if kind != 9 {
            return Err("expected a GGUF integer array".into());
        }
        let (element, count) = self.array_header("unreasonable GGUF tokenizer array count")?;
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            values.push(self.integer(element)?);
        }
        Ok(values)
    }

    /// The element type and the element count of an array value; `too_many` is the refusal for more than 1M elements.
    fn array_header(&mut self, too_many: &'static str) -> Result<(u32, u64)> {
        let element = self.u32()?;
        let count = self.u64()?;
        if count > 1_000_000 {
            return Err(too_many.into());
        }
        Ok((element, count))
    }

    pub(super) fn integer(&mut self, kind: u32) -> Result<u32> {
        match kind {
            0 | 7 => Ok(u32::from(self.u8()?)),
            2 => Ok(u32::from(self.u16()?)),
            4 => self.u32(),
            1 | 3 | 5 | 11 => u32::try_from(self.signed_scalar(kind)?).map_err(Into::into),
            10 => u32::try_from(self.u64()?).map_err(Into::into),
            _ => Err(format!("GGUF metadata type {kind} is not an integer").into()),
        }
    }

    /// An unsigned scalar of kind 0, 2, 4 or 10.
    fn unsigned_scalar(&mut self, kind: u32) -> Result<u64> {
        Ok(match kind {
            0 => u64::from(self.u8()?),
            2 => u64::from(self.u16()?),
            4 => u64::from(self.u32()?),
            10 => self.u64()?,
            _ => unreachable!(),
        })
    }

    /// A signed scalar of kind 1, 3, 5 or 11.
    fn signed_scalar(&mut self, kind: u32) -> Result<i64> {
        Ok(match kind {
            1 => i64::from(self.u8()? as i8),
            3 => i64::from(self.u16()? as i16),
            5 => i64::from(self.u32()? as i32),
            11 => self.u64()? as i64,
            _ => unreachable!(),
        })
    }

    /// A float scalar of kind 6 (f32) or 12 (f64).
    fn float_scalar(&mut self, kind: u32) -> Result<f64> {
        Ok(if kind == 6 { f64::from(f32::from_bits(self.u32()?)) } else { f64::from_bits(self.u64()?) })
    }

    fn boolean(&mut self) -> Result<bool> {
        Ok(self.u8()? != 0)
    }

    pub(super) fn metadata_value(&mut self, kind: u32) -> Result<MetadataValue> {
        match kind {
            0 | 2 | 4 | 10 => self.unsigned_scalar(kind).map(MetadataValue::Unsigned),
            1 | 3 | 5 | 11 => self.signed_scalar(kind).map(MetadataValue::Signed),
            6 | 12 => self.float_scalar(kind).map(MetadataValue::Float),
            7 => self.boolean().map(MetadataValue::Boolean),
            8 => self.string().map(MetadataValue::Text),
            9 => self.metadata_array(),
            _ => Err(format!("unknown GGUF metadata type {kind}").into()),
        }
    }

    pub(super) fn metadata_array(&mut self) -> Result<MetadataValue> {
        let (element, count) = self.array_header("unreasonable GGUF metadata array count")?;
        match element {
            7 => self.repeat(count, Self::boolean).map(MetadataValue::BooleanArray),
            0 | 2 | 4 | 10 => {
                self.repeat(count, |this| this.unsigned_scalar(element)).map(MetadataValue::UnsignedArray)
            }
            1 | 3 | 5 | 11 => self.repeat(count, |this| this.signed_scalar(element)).map(MetadataValue::SignedArray),
            6 | 12 => self.repeat(count, |this| this.float_scalar(element)).map(MetadataValue::FloatArray),
            8 => self
                .strings(count, "GGUF metadata array size overflow", "GGUF metadata string array exceeds 512 MiB")
                .map(MetadataValue::TextArray),
            9 => Err("nested GGUF arrays are unsupported".into()),
            _ => Err(format!("invalid GGUF metadata array element type {element}").into()),
        }
    }

    /// `count` values, each read by `read`.
    fn repeat<T>(&mut self, count: u64, mut read: impl FnMut(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            values.push(read(self)?);
        }
        Ok(values)
    }

    pub(super) fn skip_value(&mut self, kind: u32) -> Result<()> {
        match kind {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4..=6 => self.skip(4),
            8 => {
                let size = self.u64()?;
                self.skip(size)
            }
            9 => self.skip_array(),
            10..=12 => self.skip(8),
            _ => Err(format!("unknown GGUF metadata type {kind}").into()),
        }
    }

    fn skip_array(&mut self) -> Result<()> {
        let element = self.u32()?;
        let count = self.u64()?;
        match element {
            8 => self.skip_strings(count),
            9 => Err("nested GGUF arrays are unsupported".into()),
            _ => self.skip(count.checked_mul(value_width(element)?).ok_or("GGUF array size overflow")?),
        }
    }

    fn skip_strings(&mut self, count: u64) -> Result<()> {
        if count > 10_000_000 {
            return Err("unreasonable GGUF string array count".into());
        }
        for _ in 0..count {
            let size = self.u64()?;
            self.skip(size)?;
        }
        Ok(())
    }

    /// The number of metadata entries of the header, after the magic, the version and the tensor count.
    pub(super) fn metadata_count(&mut self) -> Result<u64> {
        self.skip(16)?; // magic, version, tensor count
        let count = self.u64()?;
        if count > 1_000_000 {
            return Err("unreasonable GGUF header count".into());
        }
        Ok(count)
    }

    /// The key and the value type of the next metadata entry; a key that `seen` already holds is refused.
    pub(super) fn entry_header(&mut self, seen: &mut HashSet<String>) -> Result<(String, u32)> {
        let key = self.string()?;
        if !seen.insert(key.clone()) {
            return Err(format!("duplicate GGUF metadata key: {key}").into());
        }
        Ok((key, self.u32()?))
    }
}
