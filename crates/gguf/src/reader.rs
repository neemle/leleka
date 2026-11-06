//! The bounded reader that parses the bytes of a GGUF file.

#[allow(unused_imports)]
use super::*;

pub(super) struct Reader<R> {
    pub(super) inner: R,
    pub(super) pos: u64,
    pub(super) size: u64,
}

impl<R: Read> Reader<R> {
    pub(super) fn fill(&mut self, buf: &mut [u8], what: &'static str) -> Result<(), GgufError> {
        let end = self
            .pos
            .checked_add(buf.len() as u64)
            .ok_or(GgufError::Truncated(what))?;
        if end > self.size {
            return Err(GgufError::Truncated(what));
        }
        self.inner.read_exact(buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                GgufError::Truncated(what)
            } else {
                GgufError::Io(e.to_string())
            }
        })?;
        self.pos = end;
        Ok(())
    }

    pub(super) fn array<const N: usize>(&mut self, what: &'static str) -> Result<[u8; N], GgufError> {
        let mut buf = [0u8; N];
        self.fill(&mut buf, what)?;
        Ok(buf)
    }

    pub(super) fn u32(&mut self, what: &'static str) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.array(what)?))
    }

    pub(super) fn u64(&mut self, what: &'static str) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.array(what)?))
    }

    pub(super) fn string(&mut self, limits: &Limits, what: &'static str) -> Result<String, GgufError> {
        let len = self.u64(what)?;
        if len > limits.max_string_bytes {
            return Err(GgufError::LimitExceeded("string length"));
        }
        if self.pos.checked_add(len).is_none_or(|end| end > self.size) {
            return Err(GgufError::Truncated(what));
        }
        let mut bytes = vec![0u8; len as usize];
        self.fill(&mut bytes, what)?;
        String::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8)
    }

    pub(super) fn value(&mut self, code: u32, limits: &Limits, depth: u32) -> Result<Value, GgufError> {
        Ok(match code {
            0 => Value::U8(u8::from_le_bytes(self.array("u8")?)),
            1 => Value::I8(i8::from_le_bytes(self.array("i8")?)),
            2 => Value::U16(u16::from_le_bytes(self.array("u16")?)),
            3 => Value::I16(i16::from_le_bytes(self.array("i16")?)),
            4 => Value::U32(u32::from_le_bytes(self.array("u32")?)),
            5 => Value::I32(i32::from_le_bytes(self.array("i32")?)),
            6 => Value::F32(f32::from_le_bytes(self.array("f32")?)),
            7 => match u8::from_le_bytes(self.array("bool")?) {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                _ => return Err(GgufError::InvalidValueType(7)),
            },
            8 => Value::String(self.string(limits, "string value")?),
            9 => {
                if depth >= limits.max_array_depth {
                    return Err(GgufError::LimitExceeded("array nesting"));
                }
                let element = self.u32("array element type")?;
                let len = self.u64("array length")?;
                if len > limits.max_array_len {
                    return Err(GgufError::LimitExceeded("array length"));
                }
                // Every element takes at least one byte, so a longer array cannot fit in the file.
                if self.pos.checked_add(len).is_none_or(|end| end > self.size) {
                    return Err(GgufError::Truncated("array"));
                }
                let mut items = Vec::with_capacity(len.min(1 << 16) as usize);
                for _ in 0..len {
                    items.push(self.value(element, limits, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(u64::from_le_bytes(self.array("u64")?)),
            11 => Value::I64(i64::from_le_bytes(self.array("i64")?)),
            12 => Value::F64(f64::from_le_bytes(self.array("f64")?)),
            other => return Err(GgufError::InvalidValueType(other)),
        })
    }
}
