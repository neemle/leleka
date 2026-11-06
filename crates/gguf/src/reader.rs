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

    pub(super) fn array<const N: usize>(
        &mut self,
        what: &'static str,
    ) -> Result<[u8; N], GgufError> {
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

    pub(super) fn string(
        &mut self,
        limits: &Limits,
        what: &'static str,
    ) -> Result<String, GgufError> {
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

    pub(super) fn value(
        &mut self,
        code: u32,
        limits: &Limits,
        depth: u32,
    ) -> Result<Value, GgufError> {
        match code {
            7 => match u8::from_le_bytes(self.array("bool")?) {
                0 => Ok(Value::Bool(false)),
                1 => Ok(Value::Bool(true)),
                _ => Err(GgufError::InvalidValueType(7)),
            },
            8 => Ok(Value::String(self.string(limits, "string value")?)),
            9 => {
                check_array_depth(limits, depth)?;
                self.array_value(limits, depth)
            }
            _ => self.number(code),
        }
    }

    fn array_value(&mut self, limits: &Limits, depth: u32) -> Result<Value, GgufError> {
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
        Ok(Value::Array(items))
    }

    /// The fixed-width numbers of codes 0..=6 (the 8-byte ones go on to `wide_number`).
    fn number(&mut self, code: u32) -> Result<Value, GgufError> {
        match code {
            0 => self.array("u8").map(|b| Value::U8(u8::from_le_bytes(b))),
            1 => self.array("i8").map(|b| Value::I8(i8::from_le_bytes(b))),
            2 => self.array("u16").map(|b| Value::U16(u16::from_le_bytes(b))),
            3 => self.array("i16").map(|b| Value::I16(i16::from_le_bytes(b))),
            4 => self.array("u32").map(|b| Value::U32(u32::from_le_bytes(b))),
            5 => self.array("i32").map(|b| Value::I32(i32::from_le_bytes(b))),
            6 => self.array("f32").map(|b| Value::F32(f32::from_le_bytes(b))),
            _ => self.wide_number(code),
        }
    }

    fn wide_number(&mut self, code: u32) -> Result<Value, GgufError> {
        match code {
            10 => self.array("u64").map(|b| Value::U64(u64::from_le_bytes(b))),
            11 => self.array("i64").map(|b| Value::I64(i64::from_le_bytes(b))),
            12 => self.array("f64").map(|b| Value::F64(f64::from_le_bytes(b))),
            other => Err(GgufError::InvalidValueType(other)),
        }
    }
}

/// The depth check that opens an array value.
fn check_array_depth(limits: &Limits, depth: u32) -> Result<(), GgufError> {
    if depth >= limits.max_array_depth {
        return Err(GgufError::LimitExceeded("array nesting"));
    }
    Ok(())
}
