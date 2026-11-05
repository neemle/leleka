//! Moved out of the parent module by STRA-338: impl Cursor.

#[allow(unused_imports)]
use super::*;


impl<R: Read + Seek> Cursor<R> {
    // Both parser entrypoints have already sought the same descriptor to zero.
    pub(super) fn new(file: R, size: u64) -> Self {
        Self {
            file: BufReader::with_capacity(STREAM_BUFFER_BYTES, file),
            size,
            position: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn with_test_capacity(file: R, size: u64, capacity: usize) -> Self {
        assert!(capacity > 0 && capacity <= STREAM_BUFFER_BYTES);
        Self {
            file: BufReader::with_capacity(capacity, file),
            size,
            position: 0,
        }
    }

    pub(super) fn position(&mut self) -> Result<u64> {
        Ok(self.position)
    }

    pub(super) fn skip(&mut self, bytes: u64) -> Result<()> {
        let end = self
            .position()?
            .checked_add(bytes)
            .ok_or("GGUF offset overflow")?;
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
        let end = self
            .position()?
            .checked_add(size as u64)
            .filter(|end| *end <= self.size)
            .ok_or("truncated GGUF header")?;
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
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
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
        let mut total = 0u64;
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let value = self.string()?;
            total = total
                .checked_add(value.len() as u64)
                .ok_or("GGUF tokenizer array size overflow")?;
            if total > 512 * 1024 * 1024 {
                return Err("GGUF tokenizer array exceeds 512 MiB".into());
            }
            values.push(value);
        }
        Ok(values)
    }

    pub(super) fn integer_array(&mut self, kind: u32) -> Result<Vec<u32>> {
        if kind != 9 {
            return Err("expected a GGUF integer array".into());
        }
        let element = self.u32()?;
        let count = self.u64()?;
        if count > 1_000_000 {
            return Err("unreasonable GGUF tokenizer array count".into());
        }
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            values.push(self.integer(element)?);
        }
        Ok(values)
    }

    pub(super) fn integer(&mut self, kind: u32) -> Result<u32> {
        match kind {
            0 | 7 => Ok(u32::from(self.u8()?)),
            1 => u32::try_from(self.u8()? as i8).map_err(Into::into),
            2 => Ok(u32::from(self.u16()?)),
            3 => u32::try_from(self.u16()? as i16).map_err(Into::into),
            4 => self.u32(),
            5 => u32::try_from(self.u32()? as i32).map_err(Into::into),
            10 => u32::try_from(self.u64()?).map_err(Into::into),
            11 => u32::try_from(self.u64()? as i64).map_err(Into::into),
            _ => Err(format!("GGUF metadata type {kind} is not an integer").into()),
        }
    }

    pub(super) fn metadata_value(&mut self, kind: u32) -> Result<MetadataValue> {
        Ok(match kind {
            0 => MetadataValue::Unsigned(u64::from(self.u8()?)),
            7 => MetadataValue::Boolean(self.u8()? != 0),
            1 => MetadataValue::Signed(i64::from(self.u8()? as i8)),
            2 => MetadataValue::Unsigned(u64::from(self.u16()?)),
            3 => MetadataValue::Signed(i64::from(self.u16()? as i16)),
            4 => MetadataValue::Unsigned(u64::from(self.u32()?)),
            5 => MetadataValue::Signed(i64::from(self.u32()? as i32)),
            6 => MetadataValue::Float(f64::from(f32::from_bits(self.u32()?))),
            8 => MetadataValue::Text(self.string()?),
            9 => self.metadata_array()?,
            10 => MetadataValue::Unsigned(self.u64()?),
            11 => MetadataValue::Signed(self.u64()? as i64),
            12 => MetadataValue::Float(f64::from_bits(self.u64()?)),
            _ => return Err(format!("unknown GGUF metadata type {kind}").into()),
        })
    }

    pub(super) fn metadata_array(&mut self) -> Result<MetadataValue> {
        let element = self.u32()?;
        let count = self.u64()?;
        if count > 1_000_000 {
            return Err("unreasonable GGUF metadata array count".into());
        }
        let capacity = count as usize;
        match element {
            7 => {
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    values.push(self.u8()? != 0);
                }
                Ok(MetadataValue::BooleanArray(values))
            }
            0 | 2 | 4 | 10 => {
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    values.push(match element {
                        0 => u64::from(self.u8()?),
                        2 => u64::from(self.u16()?),
                        4 => u64::from(self.u32()?),
                        10 => self.u64()?,
                        _ => unreachable!(),
                    });
                }
                Ok(MetadataValue::UnsignedArray(values))
            }
            1 | 3 | 5 | 11 => {
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    values.push(match element {
                        1 => i64::from(self.u8()? as i8),
                        3 => i64::from(self.u16()? as i16),
                        5 => i64::from(self.u32()? as i32),
                        11 => self.u64()? as i64,
                        _ => unreachable!(),
                    });
                }
                Ok(MetadataValue::SignedArray(values))
            }
            6 | 12 => {
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    values.push(if element == 6 {
                        f64::from(f32::from_bits(self.u32()?))
                    } else {
                        f64::from_bits(self.u64()?)
                    });
                }
                Ok(MetadataValue::FloatArray(values))
            }
            8 => {
                let mut total = 0u64;
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    let value = self.string()?;
                    total = total
                        .checked_add(value.len() as u64)
                        .ok_or("GGUF metadata array size overflow")?;
                    if total > 512 * 1024 * 1024 {
                        return Err("GGUF metadata string array exceeds 512 MiB".into());
                    }
                    values.push(value);
                }
                Ok(MetadataValue::TextArray(values))
            }
            9 => Err("nested GGUF arrays are unsupported".into()),
            _ => Err(format!("invalid GGUF metadata array element type {element}").into()),
        }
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
            9 => {
                let element = self.u32()?;
                let count = self.u64()?;
                match element {
                    8 => {
                        if count > 10_000_000 {
                            return Err("unreasonable GGUF string array count".into());
                        }
                        for _ in 0..count {
                            let size = self.u64()?;
                            self.skip(size)?;
                        }
                        Ok(())
                    }
                    9 => Err("nested GGUF arrays are unsupported".into()),
                    _ => self.skip(
                        count
                            .checked_mul(value_width(element)?)
                            .ok_or("GGUF array size overflow")?,
                    ),
                }
            }
            10..=12 => self.skip(8),
            _ => Err(format!("unknown GGUF metadata type {kind}").into()),
        }
    }
}
