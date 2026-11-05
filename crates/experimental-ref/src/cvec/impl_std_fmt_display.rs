//! Moved out of the parent module by STRA-338: impl std_fmt_Display, impl std_error_Error, impl GgufTensor, impl Cursor, fn read_value, fn parse_gguf ....

#[allow(unused_imports)]
use super::*;


impl std::fmt::Display for CvecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gguf(m) => write!(f, "{m}"),
            Self::NotAControlVector(p) => {
                write!(f, "{p}: not a control vector GGUF (general.architecture is not 'controlvector')")
            }
            Self::BadTensor { file, tensor, n_embd } => write!(f, "{file}: {tensor} must be {n_embd} f32"),
            Self::NoDirections(p) => write!(f, "{p}: no direction.<layer> tensors"),
            Self::NoSingleDirection(l) => write!(f, "--cvec-dir single:{l}: the vector has no direction for that layer"),
            Self::NothingSteered { first, last } => {
                write!(f, "the control vector has no direction in layers {first}..{last}")
            }
            Self::UnsupportedEmbd => f.write_str("control vector: unsupported n_embd"),
            Self::BadTables => f.write_str("control vector: bad table sizes"),
        }
    }
}
impl std::error::Error for CvecError {}

impl GgufTensor {
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }
}
impl Cursor<'_> {
    pub(super) fn need(&self, n: usize) -> Result<(), CvecError> {
        if self.at.checked_add(n).is_none_or(|e| e > self.b.len()) {
            return Err(CvecError::Gguf("GGUF: unexpected end of file in header".into()));
        }
        Ok(())
    }
    pub(super) fn take(&mut self, n: usize) -> Result<&[u8], CvecError> {
        self.need(n)?;
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    pub(super) fn u32(&mut self) -> Result<u32, CvecError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4")))
    }
    pub(super) fn u64(&mut self) -> Result<u64, CvecError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8")))
    }
    pub(super) fn string(&mut self) -> Result<String, CvecError> {
        let n = self.u64()?;
        let n = usize::try_from(n).map_err(|_| CvecError::Gguf("GGUF: unexpected end of file in header".into()))?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

pub(super) fn read_value(c: &mut Cursor<'_>, t: u32, depth: u32) -> Result<Meta, CvecError> {
    if depth > 2 {
        return Err(CvecError::Gguf("GGUF: array nesting too deep".into()));
    }
    Ok(match t {
        0 | 1 | 7 => Meta::Uint(u64::from(c.take(1)?[0])),
        2 | 3 => Meta::Uint(u64::from(u16::from_le_bytes(c.take(2)?.try_into().expect("2")))),
        4 | 5 => Meta::Uint(u64::from(c.u32()?)),
        6 => {
            c.take(4)?;
            Meta::Other
        }
        8 => Meta::Str(c.string()?),
        10 | 11 => Meta::Uint(c.u64()?),
        12 => {
            c.take(8)?;
            Meta::Other
        }
        9 => {
            let elem = c.u32()?;
            let count = c.u64()?;
            if count > (1 << 24) {
                return Err(CvecError::Gguf("GGUF: implausible array length".into()));
            }
            for _ in 0..count {
                read_value(c, elem, depth + 1)?;
            }
            Meta::Other
        }
        _ => return Err(CvecError::Gguf("GGUF: unknown metadata value type".into())),
    })
}

/// Parse a GGUF v3 file's header (`GgufFile::parse` of `gguf_reader.hpp`), plus a check the Original lacks:
/// every tensor's data range must lie inside the file.
pub fn parse_gguf(bytes: &[u8]) -> Result<GgufFile, CvecError> {
    let mut c = Cursor { b: bytes, at: 0 };
    if c.u32()? != 0x4655_4747 {
        return Err(CvecError::Gguf("not a GGUF file (bad magic)".into()));
    }
    let version = c.u32()?;
    if version != 3 {
        return Err(CvecError::Gguf(format!("GGUF v{version}, this reader handles v3")));
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    let (mut architecture, mut model_hint, mut alignment) = (None, None, 32u64);
    let mut seen_keys = std::collections::BTreeSet::new();
    for _ in 0..n_kv {
        let key = c.string()?;
        let t = c.u32()?;
        let v = read_value(&mut c, t, 0)?;
        if !seen_keys.insert(key.clone()) {
            continue; // emplace keeps the first
        }
        match (key.as_str(), v) {
            ("general.architecture", Meta::Str(s)) => architecture = Some(s),
            ("general.architecture", _) => architecture = Some(String::new()),
            ("controlvector.model_hint", Meta::Str(s)) => model_hint = Some(s),
            ("controlvector.model_hint", _) => model_hint = Some(String::new()),
            ("general.alignment", Meta::Uint(a)) if a != 0 => alignment = a,
            _ => {}
        }
    }
    let mut names = std::collections::BTreeSet::new();
    let mut infos = Vec::new();
    for _ in 0..n_tensors {
        let name = c.string()?;
        if !names.insert(name.clone()) {
            return Err(CvecError::Gguf(format!("GGUF: duplicate tensor name '{name}'")));
        }
        let nd = c.u32()?;
        if nd == 0 || nd > 4 {
            return Err(CvecError::Gguf(format!("GGUF: bad n_dims for {name}")));
        }
        let mut shape = Vec::new();
        for _ in 0..nd {
            shape.push(c.u64()?);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        infos.push((name, shape, ggml_type, offset));
    }
    let data_start = (c.at as u64).div_ceil(alignment) * alignment;
    if data_start > bytes.len() as u64 {
        return Err(CvecError::Gguf("GGUF: data section starts past EOF".into()));
    }
    let mut tensors = Vec::new();
    for (name, shape, ggml_type, offset) in infos {
        let elements = shape.iter().try_fold(1u64, |a, d| a.checked_mul(*d));
        // only F32 tensors are read; their extent is checked, others keep an empty range
        let range = match (ggml_type, elements) {
            (0, Some(n)) => {
                let start = data_start.checked_add(offset);
                let end = start.and_then(|s| n.checked_mul(4).and_then(|b| s.checked_add(b)));
                match (start, end) {
                    (Some(s), Some(e)) if e <= bytes.len() as u64 => s as usize..e as usize,
                    _ => return Err(CvecError::Gguf(format!("GGUF: tensor {name} lies outside the file"))),
                }
            }
            _ => 0..0,
        };
        tensors.push(GgufTensor { name, shape, ggml_type, data: range });
    }
    Ok(GgufFile { architecture, model_hint, tensors })
}

impl Default for CvecOptions {
    fn default() -> Self {
        Self { first: -1, last: -1, mode: CvecMode::Add, single: -1 }
    }
}

impl CvecTables {
    /// `Cvec::covers`: layer `l`'s FFN write is followed by the vector (decided at load time).
    pub fn covers(&self, l: i64) -> bool {
        l >= self.first && l <= self.last && (l as usize) < self.steered.len() && l >= 0 && self.steered[l as usize]
    }
}
