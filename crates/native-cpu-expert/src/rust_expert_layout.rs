//! Original native_experts.txt v0..v4 geometry/shard parsing. This metadata
//! is numerical layout only; actual ModelBinding/source admission stays outside.
use super::rust_ggml::{Kind, NativeFormat};
use super::{Error, FF, H, Result};
use std::{
    path::Path,
    sync::{OnceLock, RwLock},
};
#[derive(Clone)]
pub struct ExpertLayout {
    pub native: bool,
    pub n_layers: usize,
    pub n_expert: i64,
    pub format: Vec<NativeFormat>,
    pub offset: Vec<u64>,
    pub bytes: Vec<u64>,
    pub gguf_offset: Vec<u64>,
    pub gguf_file: Vec<String>,
    pub version: i32,
    pub max_blob: u64,
    pub total: u64,
}
impl ExpertLayout {
    pub fn canonical(n_layers: usize, n_expert: i64) -> Self {
        Self {
            native: false,
            n_layers,
            n_expert,
            format: Vec::new(),
            offset: Vec::new(),
            bytes: Vec::new(),
            gguf_offset: Vec::new(),
            gguf_file: Vec::new(),
            version: 0,
            max_blob: super::rust_legacy::BLOB as u64,
            total: (n_layers as u64).wrapping_mul(n_expert as u64).wrapping_mul(super::rust_legacy::BLOB as u64),
        }
    }
    pub fn blob_bytes(&self, layer: usize) -> Result<u64> {
        if layer >= self.n_layers {
            return Err(Error::Shape);
        }
        Ok(if self.native { self.bytes[layer] } else { super::rust_legacy::BLOB as u64 })
    }
    pub fn layer_offset(&self, layer: usize) -> Result<u64> {
        if layer >= self.n_layers {
            return Err(Error::Shape);
        }
        Ok(if self.native {
            self.offset[layer]
        } else {
            (layer as u64).wrapping_mul(self.n_expert as u64).wrapping_mul(super::rust_legacy::BLOB as u64)
        })
    }
    pub fn blob_offset(&self, layer: usize, expert: i64) -> Result<u64> {
        Ok(self.layer_offset(layer)?.wrapping_add((expert as u64).wrapping_mul(self.blob_bytes(layer)?)))
    }
    pub fn load(pack: &Path, n_layers: usize, n_expert: i64) -> Result<Self> {
        let data = match std::fs::read(pack.join("native_experts.txt")) {
            Ok(v) => v,
            Err(_) => return Ok(Self::canonical(n_layers, n_expert)),
        };
        let data = std::str::from_utf8(&data).map_err(|_| Error::Shape)?;
        Self::parse(data, n_layers, n_expert)
    }
    pub fn parse(data: &str, n_layers: usize, n_expert: i64) -> Result<Self> {
        let mut l = Self::canonical(n_layers, n_expert);
        l.native = true;
        l.max_blob = 0;
        let mut fmt: Vec<Option<NativeFormat>> = filled(n_layers, None)?;
        l.offset = filled(n_layers, u64::MAX)?;
        l.bytes = filled(n_layers, 0)?;
        for line in data.split('\n') {
            if line.is_empty() || line.starts_with('#') {
                if let Some(v) = line.strip_prefix("# strata native experts v") {
                    l.version = super::rust_simd::atoi(v);
                    if l.version > 4 {
                        return Err(Error::Unsupported);
                    }
                }
                if let Some(at) = line.find("(n_expert ") {
                    l.n_expert = atoll(&line[at + 10..]);
                }
                continue;
            }
            let mut fields = DecimalStream::new(line);
            let layer = fields.signed().ok_or(Error::Shape)?;
            let gu = fields.signed().ok_or(Error::Shape)?;
            let down = fields.signed().ok_or(Error::Shape)?;
            let offset = fields.unsigned().ok_or(Error::Shape)?;
            let bytes = fields.unsigned().ok_or(Error::Shape)?;
            if layer < 0 || layer as usize >= n_layers {
                return Err(Error::Shape);
            }
            let f = NativeFormat::new(Kind::from_original(gu as i32)?, Kind::from_original(down as i32)?, H, FF)?;
            if f.bytes as u64 != bytes {
                return Err(Error::Shape);
            }
            let layer = layer as usize;
            let a = fields.unsigned();
            let b = fields.unsigned();
            let c = fields.unsigned();
            if let (Some(a), Some(b), Some(c)) = (a, b, c) {
                if l.gguf_offset.is_empty() {
                    l.gguf_offset = filled(n_layers.checked_mul(3).ok_or(Error::Shape)?, 0)?;
                }
                l.gguf_offset[layer * 3..layer * 3 + 3].copy_from_slice(&[a, b, c]);
                if let Some(file) = fields.word() {
                    let parts: Vec<&str> = file.split(',').collect();
                    if (parts.len() != 1 && parts.len() != 3) || fields.word().is_some() {
                        return Err(Error::Shape);
                    }
                    if l.gguf_file.is_empty() {
                        l.gguf_file = filled(n_layers.checked_mul(3).ok_or(Error::Shape)?, String::new())?;
                    }
                    for r in 0..3 {
                        l.gguf_file[layer * 3 + r] = parts[if parts.len() == 1 { 0 } else { r }].to_string();
                    }
                }
            }
            fmt[layer] = Some(f);
            l.offset[layer] = offset;
            l.bytes[layer] = bytes;
            l.max_blob = l.max_blob.max(bytes);
        }
        let mut at = 0u64;
        for i in 0..n_layers {
            if l.offset[i] != at {
                return Err(Error::Shape);
            }
            at = at.wrapping_add(l.bytes[i].wrapping_mul(l.n_expert as u64));
        }
        l.total = at;
        l.format.try_reserve_exact(n_layers).map_err(|_| Error::Allocation)?;
        for f in fmt {
            l.format.push(f.ok_or(Error::Shape)?);
        }
        Ok(l)
    }
}
fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize(n, value);
    Ok(v)
}
fn atoll(value: &str) -> i64 {
    let b = value.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut sign = 1i64;
    if i < b.len() {
        if b[i] == b'-' {
            sign = -1;
            i += 1;
        } else if b[i] == b'+' {
            i += 1;
        }
    }
    let mut out = 0i64;
    while i < b.len() && b[i].is_ascii_digit() {
        out = out.wrapping_mul(10).wrapping_add((b[i] - b'0') as i64);
        i += 1;
    }
    out.wrapping_mul(sign)
}
static LAYOUT: OnceLock<RwLock<ExpertLayout>> = OnceLock::new();
pub fn install_layout(layout: ExpertLayout) {
    *LAYOUT.get_or_init(|| RwLock::new(ExpertLayout::canonical(0, 512))).write().unwrap_or_else(|p| p.into_inner()) =
        layout;
}
pub fn expert_layout() -> ExpertLayout {
    LAYOUT
        .get_or_init(|| RwLock::new(ExpertLayout::canonical(0, 512)))
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
}
pub fn cpu_name() -> String {
    /* SAFETY: CPUID is architectural on x86_64; leaves 0x80000002..=4 are queried only after leaf 0x80000000 reported them. */
    unsafe {
        use std::arch::x86_64::__cpuid;
        if __cpuid(0x80000000).eax < 0x80000004 {
            return "unknown".into();
        }
        let mut bytes = [0u8; 48];
        for i in 0..3 {
            let q = __cpuid(0x80000002 + i);
            for (j, v) in [q.eax, q.ebx, q.ecx, q.edx].into_iter().enumerate() {
                bytes[(i as usize) * 16 + j * 4..(i as usize) * 16 + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let end = bytes.iter().position(|&x| x == 0).unwrap_or(48);
        {
            let name = String::from_utf8_lossy(&bytes[..end]);
            let trimmed = name.trim_matches(' ');
            if trimmed.is_empty() { "unknown".to_owned() } else { trimmed.to_owned() }
        }
    }
}

// Decimal istringstream extraction: consume prefixes, preserve optional failure,
// and allow the standard unsigned negation rather than parsing whole tokens.
struct DecimalStream<'a> {
    text: &'a str,
    at: usize,
    failed: bool,
}
impl<'a> DecimalStream<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, at: 0, failed: false }
    }
    fn number(&mut self) -> Option<(bool, u64)> {
        if self.failed {
            return None;
        }
        let b = self.text.as_bytes();
        while self.at < b.len() && b[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
        let mut neg = false;
        if self.at < b.len() && matches!(b[self.at], b'+' | b'-') {
            neg = b[self.at] == b'-';
            self.at += 1;
        }
        let start = self.at;
        let mut n = Some(0u64);
        while self.at < b.len() && b[self.at].is_ascii_digit() {
            n = n.and_then(|n| n.checked_mul(10)?.checked_add((b[self.at] - b'0') as u64));
            self.at += 1;
        }
        if self.at == start || n.is_none() {
            self.failed = true;
            return None;
        }
        Some((neg, n.unwrap()))
    }
    fn signed(&mut self) -> Option<i64> {
        let (neg, n) = self.number()?;
        let limit = if neg { 1u64 << 63 } else { i64::MAX as u64 };
        if n > limit {
            self.failed = true;
            return None;
        }
        Some(if neg { (n as i64).wrapping_neg() } else { n as i64 })
    }
    fn unsigned(&mut self) -> Option<u64> {
        let (neg, n) = self.number()?;
        Some(if neg { n.wrapping_neg() } else { n })
    }
    fn word(&mut self) -> Option<&'a str> {
        if self.failed {
            return None;
        }
        let b = self.text.as_bytes();
        while self.at < b.len() && b[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
        let start = self.at;
        while self.at < b.len() && !b[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
        if start == self.at {
            self.failed = true;
            None
        } else {
            Some(&self.text[start..self.at])
        }
    }
}
