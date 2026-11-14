//! The text of `CvecError` and the bounded cursor that reads a GGUF control-vector file (`need`, `take`, integers,
//! strings, arrays).
//! Apart from `load_control_vectors`, which turns the parsed tensors into steering rows.

use super::{Cursor, CvecError, CvecMode, CvecOptions, CvecTables, GgufFile, GgufTensor, Meta};

impl std::fmt::Display for CvecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gguf(m) => write!(f, "{m}"),
            Self::NotAControlVector(p) => {
                write!(f, "{p}: not a control vector GGUF (general.architecture is not 'controlvector')")
            }
            Self::BadTensor { file, tensor, n_embd } => write!(f, "{file}: {tensor} must be {n_embd} f32"),
            Self::NoDirections(p) => write!(f, "{p}: no direction.<layer> tensors"),
            Self::NoSingleDirection(l) => {
                write!(f, "--cvec-dir single:{l}: the vector has no direction for that layer")
            }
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

/// The unsigned integer metadata types (bool, u8, i8, u16, i16, u32, i32, u64, i64); `None` for any other type.
fn read_uint(c: &mut Cursor<'_>, t: u32) -> Result<Option<Meta>, CvecError> {
    Ok(Some(match t {
        0 | 1 | 7 => Meta::Uint(u64::from(c.take(1)?[0])),
        2 | 3 => Meta::Uint(u64::from(u16::from_le_bytes(c.take(2)?.try_into().expect("2")))),
        4 | 5 => Meta::Uint(u64::from(c.u32()?)),
        10 | 11 => Meta::Uint(c.u64()?),
        _ => return Ok(None),
    }))
}

/// An array value: its elements are read and dropped.
fn read_array(c: &mut Cursor<'_>, depth: u32) -> Result<Meta, CvecError> {
    let elem = c.u32()?;
    let count = c.u64()?;
    if count > (1 << 24) {
        return Err(CvecError::Gguf("GGUF: implausible array length".into()));
    }
    for _ in 0..count {
        read_value(c, elem, depth + 1)?;
    }
    Ok(Meta::Other)
}

/// Bytes of the metadata value types that are skipped (float32 and float64).
fn skipped_width(t: u32) -> Option<usize> {
    match t {
        6 => Some(4),
        12 => Some(8),
        _ => None,
    }
}

pub(super) fn read_value(c: &mut Cursor<'_>, t: u32, depth: u32) -> Result<Meta, CvecError> {
    if depth > 2 {
        return Err(CvecError::Gguf("GGUF: array nesting too deep".into()));
    }
    if let Some(value) = read_uint(c, t)? {
        return Ok(value);
    }
    if let Some(width) = skipped_width(t) {
        c.take(width)?;
        return Ok(Meta::Other);
    }
    match t {
        8 => Ok(Meta::Str(c.string()?)),
        9 => read_array(c, depth),
        _ => Err(CvecError::Gguf("GGUF: unknown metadata value type".into())),
    }
}

/// The magic, version and counts of a GGUF v3 header: (tensor count, key/value count).
fn read_header(c: &mut Cursor<'_>) -> Result<(u64, u64), CvecError> {
    if c.u32()? != 0x4655_4747 {
        return Err(CvecError::Gguf("not a GGUF file (bad magic)".into()));
    }
    let version = c.u32()?;
    if version != 3 {
        return Err(CvecError::Gguf(format!("GGUF v{version}, this reader handles v3")));
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    Ok((n_tensors, n_kv))
}

/// The metadata the loader uses: architecture, model hint and alignment.
struct Wanted {
    architecture: Option<String>,
    model_hint: Option<String>,
    alignment: u64,
}

impl Wanted {
    /// Note one key/value pair if it is one of the wanted keys.
    fn note(&mut self, key: &str, v: Meta) {
        match (key, v) {
            ("general.architecture", Meta::Str(s)) => self.architecture = Some(s),
            ("general.architecture", _) => self.architecture = Some(String::new()),
            ("controlvector.model_hint", Meta::Str(s)) => self.model_hint = Some(s),
            ("controlvector.model_hint", _) => self.model_hint = Some(String::new()),
            ("general.alignment", Meta::Uint(a)) if a != 0 => self.alignment = a,
            _ => {}
        }
    }
}

/// The metadata the loader uses: architecture, model hint and alignment (the first of a repeated key wins).
fn read_metadata(c: &mut Cursor<'_>, n_kv: u64) -> Result<(Option<String>, Option<String>, u64), CvecError> {
    let mut wanted = Wanted { architecture: None, model_hint: None, alignment: 32 };
    let mut seen_keys = std::collections::BTreeSet::new();
    for _ in 0..n_kv {
        let key = c.string()?;
        let t = c.u32()?;
        let v = read_value(c, t, 0)?;
        if !seen_keys.insert(key.clone()) {
            continue; // emplace keeps the first
        }
        wanted.note(&key, v);
    }
    Ok((wanted.architecture, wanted.model_hint, wanted.alignment))
}

/// A tensor info as stored: name, shape, ggml type and offset into the data section.
type TensorInfo = (String, Vec<u64>, u32, u64);

/// The dimension count and sizes of a tensor.
fn read_shape(c: &mut Cursor<'_>, name: &str) -> Result<Vec<u64>, CvecError> {
    let nd = c.u32()?;
    if nd == 0 || nd > 4 {
        return Err(CvecError::Gguf(format!("GGUF: bad n_dims for {name}")));
    }
    let mut shape = Vec::new();
    for _ in 0..nd {
        shape.push(c.u64()?);
    }
    Ok(shape)
}

fn read_tensor_infos(c: &mut Cursor<'_>, n_tensors: u64) -> Result<Vec<TensorInfo>, CvecError> {
    let mut names = std::collections::BTreeSet::new();
    let mut infos = Vec::new();
    for _ in 0..n_tensors {
        let name = c.string()?;
        if !names.insert(name.clone()) {
            return Err(CvecError::Gguf(format!("GGUF: duplicate tensor name '{name}'")));
        }
        let shape = read_shape(c, &name)?;
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        infos.push((name, shape, ggml_type, offset));
    }
    Ok(infos)
}

/// The byte range of a tensor's data; only F32 tensors are read, so only their extent is checked and others keep an
/// empty range.
fn tensor_range(info: &TensorInfo, data_start: u64, file_len: u64) -> Result<std::ops::Range<usize>, CvecError> {
    let (name, shape, ggml_type, offset) = info;
    let elements = shape.iter().try_fold(1u64, |a, d| a.checked_mul(*d));
    let (0, Some(n)) = (*ggml_type, elements) else {
        return Ok(0..0);
    };
    let start = data_start.checked_add(*offset);
    let end = start.and_then(|s| n.checked_mul(4).and_then(|b| s.checked_add(b)));
    match (start, end) {
        (Some(s), Some(e)) if e <= file_len => Ok(s as usize..e as usize),
        _ => Err(CvecError::Gguf(format!("GGUF: tensor {name} lies outside the file"))),
    }
}

/// Parse a GGUF v3 file's header (`GgufFile::parse` of `gguf_reader.hpp`), plus a check the Original lacks:
/// every tensor's data range must lie inside the file.
pub fn parse_gguf(bytes: &[u8]) -> Result<GgufFile, CvecError> {
    let mut c = Cursor { b: bytes, at: 0 };
    let (n_tensors, n_kv) = read_header(&mut c)?;
    let (architecture, model_hint, alignment) = read_metadata(&mut c, n_kv)?;
    let infos = read_tensor_infos(&mut c, n_tensors)?;
    let data_start = (c.at as u64).div_ceil(alignment) * alignment;
    if data_start > bytes.len() as u64 {
        return Err(CvecError::Gguf("GGUF: data section starts past EOF".into()));
    }
    let mut tensors = Vec::new();
    for info in infos {
        let data = tensor_range(&info, data_start, bytes.len() as u64)?;
        let (name, shape, ggml_type, _) = info;
        tensors.push(GgufTensor { name, shape, ggml_type, data });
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
