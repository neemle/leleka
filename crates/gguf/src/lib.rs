//! Bounded GGUF reader for the Leleka CPU runtime.
//!
//! Reads the header (metadata and tensor directory) of a GGUF file from any `Read`, never the tensor
//! data, and validates everything the runtime later relies on: sizes against the file length, tensor
//! types against known block geometry, offsets against alignment, overlap and the end of the file.
//! Allocation is bounded by the file size and fixed limits, so a hostile header cannot ask for more
//! memory than the file could possibly contain. No dependencies and no `unsafe`.
//!
//! Format: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md> (versions 2 and 3, little endian).

use std::collections::HashSet;
use std::fmt;
use std::io::Read;

pub mod inventory;

/// Default tensor data alignment when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Limits that bound allocation while reading an untrusted header.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_metadata: u64,
    pub max_tensors: u64,
    pub max_string_bytes: u64,
    pub max_array_len: u64,
    pub max_dims: u32,
    pub max_array_depth: u32,
    /// Check that every tensor lies inside the file. Turn off only to inspect the header of a file
    /// that is still being written; the result then proves nothing about the tensor data.
    pub check_data_range: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_metadata: 1 << 20,
            max_tensors: 1 << 20,
            max_string_bytes: 1 << 24,
            max_array_len: 1 << 24,
            max_dims: 8,
            max_array_depth: 4,
            check_data_range: true,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GgufError {
    Io(String),
    BadMagic,
    UnsupportedVersion(u32),
    Truncated(&'static str),
    LimitExceeded(&'static str),
    InvalidUtf8,
    InvalidValueType(u32),
    DuplicateKey(String),
    DuplicateTensor(String),
    BadAlignment(u64),
    UnknownTensorType { tensor: String, code: u32 },
    BadShape(String),
    OffsetOutOfRange(String),
    MisalignedOffset(String),
    Overlap(String, String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::BadMagic => f.write_str("not a GGUF file (bad magic)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            Self::Truncated(what) => write!(f, "truncated GGUF header while reading {what}"),
            Self::LimitExceeded(what) => write!(f, "GGUF header exceeds the limit for {what}"),
            Self::InvalidUtf8 => f.write_str("string is not valid UTF-8"),
            Self::InvalidValueType(t) => write!(f, "invalid metadata value type {t}"),
            Self::DuplicateKey(k) => write!(f, "duplicate metadata key {k:?}"),
            Self::DuplicateTensor(n) => write!(f, "duplicate tensor name {n:?}"),
            Self::BadAlignment(a) => write!(f, "invalid tensor data alignment {a}"),
            Self::UnknownTensorType { tensor, code } => {
                write!(f, "tensor {tensor:?} has unknown type code {code}")
            }
            Self::BadShape(n) => write!(f, "tensor {n:?} has an invalid shape for its type"),
            Self::OffsetOutOfRange(n) => write!(f, "tensor {n:?} lies outside the file"),
            Self::MisalignedOffset(n) => write!(f, "tensor {n:?} offset is not aligned"),
            Self::Overlap(a, b) => write!(f, "tensors {a:?} and {b:?} overlap"),
        }
    }
}

impl std::error::Error for GgufError {}

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    /// Any non-negative integer value as `u64`.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Tensor element types, with the numeric codes of ggml (`enum ggml_type`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Mxfp4,
}

impl TensorType {
    pub fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            39 => Self::Mxfp4,
            _ => return None,
        })
    }

    /// `(elements per block, bytes per block)`, from the pinned ggml (`ggml-common.h`).
    pub fn geometry(self) -> (u64, u64) {
        match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::Bf16 | Self::I16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 | Self::Iq4Nl => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Mxfp4 => (32, 17),
            Self::Q2K => (256, 84),
            Self::Q3K | Self::Iq3S => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (256, 136),
            Self::Iq1M => (256, 56),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Mxfp4 => "MXFP4",
        }
    }
}

/// One entry of the tensor directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dimension 0 (the row length) varies fastest.
    pub dims: Vec<u64>,
    pub tensor_type: TensorType,
    /// Offset from the start of the tensor data section.
    pub offset: u64,
    pub elements: u64,
    pub bytes: u64,
}

/// A validated GGUF header.
#[derive(Clone, Debug)]
pub struct Gguf {
    pub version: u32,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute file offset where tensor data begins (aligned).
    pub data_offset: u64,
    pub file_size: u64,
}

impl Gguf {
    /// Read and validate the header from `reader`. `file_size` is the total length of the file.
    pub fn read<R: Read>(reader: R, file_size: u64) -> Result<Self, GgufError> {
        Self::read_with_limits(reader, file_size, Limits::default())
    }

    pub fn read_with_limits<R: Read>(
        reader: R,
        file_size: u64,
        limits: Limits,
    ) -> Result<Self, GgufError> {
        let mut r = Reader {
            inner: reader,
            pos: 0,
            size: file_size,
        };
        let mut magic = [0u8; 4];
        r.fill(&mut magic, "magic")?;
        if &magic != b"GGUF" {
            return Err(GgufError::BadMagic);
        }
        let version = r.u32("version")?;
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = r.u64("tensor count")?;
        let metadata_count = r.u64("metadata count")?;
        if tensor_count > limits.max_tensors {
            return Err(GgufError::LimitExceeded("tensor count"));
        }
        if metadata_count > limits.max_metadata {
            return Err(GgufError::LimitExceeded("metadata count"));
        }

        let mut metadata = Vec::new();
        let mut keys = HashSet::new();
        for _ in 0..metadata_count {
            let key = r.string(&limits, "metadata key")?;
            if !keys.insert(key.clone()) {
                return Err(GgufError::DuplicateKey(key));
            }
            let code = r.u32("metadata value type")?;
            let value = r.value(code, &limits, 0)?;
            metadata.push((key, value));
        }

        let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
            Some((_, v)) => v.as_u64().ok_or(GgufError::BadAlignment(0))?,
            None => DEFAULT_ALIGNMENT,
        };
        if alignment == 0 || !alignment.is_power_of_two() || alignment > (1 << 20) {
            return Err(GgufError::BadAlignment(alignment));
        }

        let mut tensors = Vec::new();
        let mut names = HashSet::new();
        for _ in 0..tensor_count {
            let name = r.string(&limits, "tensor name")?;
            if !names.insert(name.clone()) {
                return Err(GgufError::DuplicateTensor(name));
            }
            let n_dims = r.u32("tensor dimension count")?;
            if n_dims == 0 || n_dims > limits.max_dims {
                return Err(GgufError::BadShape(name));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.u64("tensor dimension")?);
            }
            let code = r.u32("tensor type")?;
            let offset = r.u64("tensor offset")?;
            let tensor_type =
                TensorType::from_code(code).ok_or_else(|| GgufError::UnknownTensorType {
                    tensor: name.clone(),
                    code,
                })?;
            let (block_elems, block_bytes) = tensor_type.geometry();
            let elements = dims
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(*d))
                .filter(|e| *e > 0)
                .ok_or_else(|| GgufError::BadShape(name.clone()))?;
            if dims[0] % block_elems != 0 {
                return Err(GgufError::BadShape(name));
            }
            let bytes = (elements / block_elems)
                .checked_mul(block_bytes)
                .ok_or_else(|| GgufError::BadShape(name.clone()))?;
            tensors.push(TensorInfo {
                name,
                dims,
                tensor_type,
                offset,
                elements,
                bytes,
            });
        }

        let data_offset = r
            .pos
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or(GgufError::Truncated("data offset"))?;
        if data_offset > file_size {
            return Err(GgufError::Truncated("tensor data section"));
        }
        let data_len = file_size - data_offset;
        let mut spans: Vec<(&TensorInfo, u64)> = Vec::with_capacity(tensors.len());
        for t in &tensors {
            if t.offset % alignment != 0 {
                return Err(GgufError::MisalignedOffset(t.name.clone()));
            }
            let end = t
                .offset
                .checked_add(t.bytes)
                .ok_or_else(|| GgufError::OffsetOutOfRange(t.name.clone()))?;
            if limits.check_data_range && end > data_len {
                return Err(GgufError::OffsetOutOfRange(t.name.clone()));
            }
            spans.push((t, end));
        }
        spans.sort_by_key(|(t, _)| t.offset);
        for pair in spans.windows(2) {
            if pair[0].1 > pair[1].0.offset {
                return Err(GgufError::Overlap(
                    pair[0].0.name.clone(),
                    pair[1].0.name.clone(),
                ));
            }
        }
        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            file_size,
        })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Absolute file offset of a tensor's first byte.
    pub fn absolute_offset(&self, tensor: &TensorInfo) -> u64 {
        self.data_offset + tensor.offset
    }
}

struct Reader<R> {
    inner: R,
    pos: u64,
    size: u64,
}

impl<R: Read> Reader<R> {
    fn fill(&mut self, buf: &mut [u8], what: &'static str) -> Result<(), GgufError> {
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

    fn array<const N: usize>(&mut self, what: &'static str) -> Result<[u8; N], GgufError> {
        let mut buf = [0u8; N];
        self.fill(&mut buf, what)?;
        Ok(buf)
    }

    fn u32(&mut self, what: &'static str) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.array(what)?))
    }

    fn u64(&mut self, what: &'static str) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.array(what)?))
    }

    fn string(&mut self, limits: &Limits, what: &'static str) -> Result<String, GgufError> {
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

    fn value(&mut self, code: u32, limits: &Limits, depth: u32) -> Result<Value, GgufError> {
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
