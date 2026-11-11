//! Little-endian reader over the mapped GGUF bytes (offline benchmark loader).
pub(super) struct Cursor<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) at: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).ok_or("GGUF cursor overflow")?;
        let b = self.bytes.get(self.at..end).ok_or("truncated GGUF")?;
        self.at = end;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    pub(super) fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub(super) fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub(super) fn string(&mut self) -> Result<Vec<u8>, String> {
        let n = usize::try_from(self.u64()?).map_err(|_| "GGUF string too large")?;
        copy(self.take(n)?)
    }
    pub(super) fn value(&mut self, kind: u32, depth: u32) -> Result<u64, String> {
        if depth > 2 {
            return Err("GGUF nested array too deep".into());
        }
        match kind {
            0..=3 => self.small_int(kind),
            4 | 5 => self.int32(kind),
            6 | 7 | 8 | 12 => self.flag_or_skipped(kind),
            9 => self.array(depth),
            10 | 11 => self.u64(),
            _ => Err("unknown GGUF metadata type".into()),
        }
    }
    /// Kinds 0..=3: u8, i8, u16, i16.
    fn small_int(&mut self, kind: u32) -> Result<u64, String> {
        Ok(match kind {
            0 => self.u8()? as u64,
            1 => (self.u8()? as i8 as i64) as u64,
            2 => self.u16()? as u64,
            _ => (self.u16()? as i16 as i64) as u64,
        })
    }
    /// Kinds 4 and 5: u32, i32.
    fn int32(&mut self, kind: u32) -> Result<u64, String> {
        Ok(match kind {
            4 => self.u32()? as u64,
            _ => (self.u32()? as i32 as i64) as u64,
        })
    }
    /// Kinds 6 (f32, skipped), 7 (bool), 8 (string, skipped) and 12 (f64, skipped).
    fn flag_or_skipped(&mut self, kind: u32) -> Result<u64, String> {
        Ok(match kind {
            6 => {
                self.take(4)?;
                0
            }
            7 => u64::from(self.u8()? != 0),
            8 => {
                self.string()?;
                0
            }
            _ => {
                self.take(8)?;
                0
            }
        })
    }
    fn array(&mut self, depth: u32) -> Result<u64, String> {
        if depth > 2 {
            return Err("GGUF nested array too deep".into());
        }
        let ty = self.u32()?;
        let count = self.u64()?;
        if count > 1 << 24 {
            return Err("GGUF array too large".into());
        }
        for _ in 0..count {
            self.value(ty, depth + 1)?;
        }
        Ok(0)
    }
}
pub(super) fn copy(b: &[u8]) -> Result<Vec<u8>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(b.len()).map_err(|_| "GGUF allocation")?;
    v.extend_from_slice(b);
    Ok(v)
}
