//! Actual read-only mapped GGUF v3 shards for the benchmark's E=7 copy.
//! This is an offline loader, not a serving ModelBinding/certificate.
use crate::rust_ggml::NativeFormat;
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
};
#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        address: *mut std::ffi::c_void,
        bytes: usize,
        protection: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(address: *mut std::ffi::c_void, bytes: usize) -> i32;
}
struct Mapping {
    file: File,
    address: *mut std::ffi::c_void,
    bytes: usize,
}
impl Mapping {
    fn open(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        let bytes = usize::try_from(len).map_err(|_| "GGUF file too large")?;
        if bytes == 0 {
            return Err("empty GGUF file".into());
        }
        // Actual retained FD, PROT_READ | MAP_PRIVATE. No detached data handle.
        // SAFETY: a null hint, non-zero length and a live fd; the result is checked against MAP_FAILED before use and
        // unmapped in Drop.
        #[cfg(unix)]
        let address = unsafe { mmap(std::ptr::null_mut(), bytes, 1, 2, file.as_raw_fd(), 0) };
        #[cfg(unix)]
        if address as isize == -1 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        // Windows: a read-only view of the whole retained handle (CreateFileMapping + MapViewOfFile).
        #[cfg(windows)]
        let address = {
            use std::os::windows::io::AsRawHandle;
            // SAFETY: a live file handle; the view is unmapped in Drop.
            let view = unsafe { leleka_libc_shim::map_file_readonly(file.as_raw_handle().cast(), 0, bytes) };
            if view.is_null() {
                return Err(std::io::Error::last_os_error().to_string());
            }
            view
        };
        Ok(Self { file, address, bytes })
    }
    // SAFETY: `address`/`bytes` are the live PROT_READ mapping owned by `self` (unmapped only in Drop); the slice
    // borrows &self. Residual (benchmark-only offline loader): truncating the file underneath raises SIGBUS and a
    // concurrent writer is visible through the shared pages; stable_length() brackets the copies in Model::expert.
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.address.cast(), self.bytes) }
    }
    fn stable_length(&self) -> Result<(), String> {
        if self.file.metadata().map_err(|e| e.to_string())?.len() != self.bytes as u64 {
            return Err("GGUF mapped source length changed".into());
        }
        Ok(())
    }
}
// SAFETY (Drop): `address`/`bytes` are exactly the mmap result; no slice from bytes() outlives `self`.
#[cfg(unix)]
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            munmap(self.address, self.bytes);
        }
    }
}
#[cfg(windows)]
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            leleka_libc_shim::unmap_file(self.address);
        }
    }
}
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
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
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<Vec<u8>, String> {
        let n = usize::try_from(self.u64()?).map_err(|_| "GGUF string too large")?;
        copy(self.take(n)?)
    }
    /// Even kinds 0, 2, 4 are the unsigned 8/16/32-bit integers.
    fn unsigned_scalar(&mut self, kind: u32) -> Result<u64, String> {
        Ok(match kind {
            0 => self.u8()? as u64,
            2 => self.u16()? as u64,
            _ => self.u32()? as u64,
        })
    }
    /// Odd kinds 1, 3, 5 are the signed 8/16/32-bit integers, sign-extended.
    fn signed_scalar(&mut self, kind: u32) -> Result<u64, String> {
        Ok(match kind {
            1 => (self.u8()? as i8 as i64) as u64,
            3 => (self.u16()? as i16 as i64) as u64,
            _ => (self.u32()? as i32 as i64) as u64,
        })
    }
    /// Skips an array of `count` values of one element type; the value is 0.
    fn skip_array(&mut self, depth: u32) -> Result<u64, String> {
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
    fn value(&mut self, kind: u32, depth: u32) -> Result<u64, String> {
        if depth > 2 {
            return Err("GGUF nested array too deep".into());
        }
        match kind {
            0 | 2 | 4 => self.unsigned_scalar(kind),
            1 | 3 | 5 => self.signed_scalar(kind),
            6 => self.take(4).map(|_| 0),
            7 => self.u8().map(|v| u64::from(v != 0)),
            8 => self.string().map(|_| 0),
            9 => self.skip_array(depth),
            10 | 11 => self.u64(),
            12 => self.take(8).map(|_| 0),
            _ => Err("unknown GGUF metadata type".into()),
        }
    }
}
fn copy(b: &[u8]) -> Result<Vec<u8>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(b.len()).map_err(|_| "GGUF allocation")?;
    v.extend_from_slice(b);
    Ok(v)
}
/// Checks the magic and version; returns the tensor count and the metadata entry count.
fn read_header(c: &mut Cursor) -> Result<(usize, u64), String> {
    if c.u32()? != 0x46554747 || c.u32()? != 3 {
        return Err("GGUF magic/version mismatch".into());
    }
    let nt = usize::try_from(c.u64()?).map_err(|_| "GGUF tensor count")?;
    let nk = c.u64()?;
    Ok((nt, nk))
}
/// Reads the `nk` key/value entries; only the first value of a repeated key is kept.
fn read_metadata(c: &mut Cursor, nk: u64) -> Result<HashMap<Vec<u8>, u64>, String> {
    let mut metadata = HashMap::new();
    for _ in 0..nk {
        let key = c.string()?;
        let ty = c.u32()?;
        let value = c.value(ty, 0)?;
        metadata.try_reserve(1).map_err(|_| "GGUF allocation")?;
        metadata.entry(key).or_insert(value);
    }
    Ok(metadata)
}
/// Reads one tensor header; its name must not be in `names` yet.
fn read_tensor(c: &mut Cursor, names: &mut HashSet<Vec<u8>>) -> Result<Tensor, String> {
    let name = c.string()?;
    if !names.insert(copy(&name)?) {
        return Err("duplicate GGUF tensor".into());
    }
    let nd = c.u32()?;
    if !(1..=4).contains(&nd) {
        return Err("GGUF tensor dimension".into());
    }
    for _ in 0..nd {
        c.u64()?;
    }
    let kind = c.u32()?;
    let offset = c.u64()?;
    Ok(Tensor { name, kind, offset })
}
fn read_tensors(c: &mut Cursor, nt: usize) -> Result<Vec<Tensor>, String> {
    let mut tensors = Vec::new();
    let mut names = HashSet::new();
    tensors.try_reserve_exact(nt).map_err(|_| "GGUF allocation")?;
    names.try_reserve(nt).map_err(|_| "GGUF allocation")?;
    for _ in 0..nt {
        tensors.push(read_tensor(c, &mut names)?);
    }
    Ok(tensors)
}
/// The tensor data starts at the end of the tensor table rounded up to the declared alignment (default 32).
fn data_start(table_end: usize, metadata: &HashMap<Vec<u8>, u64>, file_len: usize) -> Result<usize, String> {
    let alignment = metadata.get(b"general.alignment".as_slice()).copied().filter(|n| *n != 0).unwrap_or(32);
    let a = usize::try_from(alignment).map_err(|_| "GGUF alignment overflow")?;
    let start = table_end
        .checked_add(a - 1)
        .and_then(|n| n.checked_div(a))
        .and_then(|n| n.checked_mul(a))
        .ok_or("GGUF alignment overflow")?;
    if start > file_len {
        return Err("GGUF data start beyond file".into());
    }
    Ok(start)
}
struct Tensor {
    name: Vec<u8>,
    kind: u32,
    offset: u64,
}
struct Shard {
    map: Mapping,
    metadata: HashMap<Vec<u8>, u64>,
    tensors: Vec<Tensor>,
    data_start: usize,
}
impl Shard {
    fn open(path: &str) -> Result<Self, String> {
        let map = Mapping::open(path)?;
        let mut c = Cursor { bytes: map.bytes(), at: 0 };
        let (nt, nk) = read_header(&mut c)?;
        let metadata = read_metadata(&mut c, nk)?;
        // A valid tensor header cannot be shorter than name length+nd+one dim+type+offset.
        if nt > (map.bytes.saturating_sub(c.at)) / 32 {
            return Err("truncated GGUF tensor table".into());
        }
        let tensors = read_tensors(&mut c, nt)?;
        let data_start = data_start(c.at, &metadata, map.bytes)?;
        Ok(Self { map, metadata, tensors, data_start })
    }
    fn meta(&self, key: &[u8]) -> Option<u64> {
        self.metadata.get(key).copied()
    }
}
pub(super) struct Model {
    shards: Vec<Shard>,
    index: HashMap<Vec<u8>, (usize, usize)>,
}
impl Model {
    pub(super) fn open(any: &str) -> Result<Self, String> {
        let paths = split_paths(any)?;
        let mut shards = Vec::new();
        shards.try_reserve_exact(paths.len()).map_err(|_| "GGUF allocation")?;
        for path in paths {
            shards.push(Shard::open(&path)?);
        }
        validate_split(&shards)?;
        let index = index_tensors(&shards)?;
        Ok(Self { shards, index })
    }
    pub(super) fn kinds(&self, layer: i32) -> Option<(i32, i32)> {
        let gate = self.find(layer, "gate")?;
        self.find(layer, "up")?;
        let down = self.find(layer, "down")?;
        Some((gate.1.kind as i32, down.1.kind as i32))
    }
    fn find(&self, layer: i32, role: &str) -> Option<(&Shard, &Tensor)> {
        let name = format!("blk.{layer}.ffn_{role}_exps.weight");
        let (s, t) = *self.index.get(name.as_bytes())?;
        Some((&self.shards[s], &self.shards[s].tensors[t]))
    }
    pub(super) fn expert(&self, layer: i32, f: &NativeFormat) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        out.try_reserve_exact(f.bytes).map_err(|_| "expert allocation")?;
        for (role, n) in [("gate", f.up_offset), ("up", f.up_offset), ("down", f.bytes - f.down_offset)] {
            let (s, t) = self.find(layer, role).ok_or("missing expert tensor")?;
            s.map.stable_length()?;
            let at = usize::try_from(t.offset)
                .ok()
                .and_then(|v| v.checked_add(s.data_start))
                .and_then(|v| 7usize.checked_mul(n).and_then(|e| v.checked_add(e)))
                .ok_or("expert offset overflow")?;
            let end = at.checked_add(n).ok_or("expert extent overflow")?;
            let bytes = s.map.bytes().get(at..end).ok_or("expert E=7 beyond GGUF mapping")?;
            out.extend_from_slice(bytes);
            s.map.stable_length()?;
        }
        Ok(out)
    }
}
/// A single shard must not declare a split; several shards must declare the same split in order.
fn validate_split(shards: &[Shard]) -> Result<(), String> {
    let n = shards.len();
    let first = &shards[0];
    if n == 1 && first.meta(b"split.count").unwrap_or(0) > 1 {
        return Err("split GGUF requires all shards".into());
    }
    if n > 1 {
        if !first.metadata.contains_key(b"general.architecture".as_slice()) {
            return Err("first split shard lacks architecture".into());
        }
        let declared = first.meta(b"split.tensors.count");
        let total = validate_split_shards(shards, declared)?;
        if declared.is_some_and(|v| v != total as u64) {
            return Err("split GGUF tensor count mismatch".into());
        }
    }
    Ok(())
}
/// Checks every shard's split number and tensor-count metadata; returns the tensors across all shards.
fn validate_split_shards(shards: &[Shard], declared: Option<u64>) -> Result<usize, String> {
    let mut total = 0usize;
    for (i, s) in shards.iter().enumerate() {
        if s.meta(b"split.count") != Some(shards.len() as u64) || s.meta(b"split.no") != Some(i as u64) {
            return Err("split GGUF count/order mismatch".into());
        }
        if declared.is_some_and(|v| s.meta(b"split.tensors.count") != Some(v)) {
            return Err("split GGUF tensor count metadata mismatch".into());
        }
        total = total.checked_add(s.tensors.len()).ok_or("tensor count overflow")?;
    }
    Ok(total)
}
/// Maps every tensor name to its shard and position; a name may occur once across the shards.
fn index_tensors(shards: &[Shard]) -> Result<HashMap<Vec<u8>, (usize, usize)>, String> {
    let mut index = HashMap::new();
    for (s, shard) in shards.iter().enumerate() {
        index.try_reserve(shard.tensors.len()).map_err(|_| "GGUF allocation")?;
        for (t, tensor) in shard.tensors.iter().enumerate() {
            if index.insert(copy(&tensor.name)?, (s, t)).is_some() {
                return Err("duplicate tensor across GGUF shards".into());
            }
        }
    }
    Ok(index)
}
/// Whether `b` has the `-NNNNN-of-NNNNN.gguf` shape with `-of-` at `at`.
fn has_split_shape(b: &[u8], at: usize) -> bool {
    at >= 6
        && b[at - 6] == b'-'
        && b.len() == at + 14
        && &b[at + 9..] == b".gguf"
        && b[at - 5..at].iter().chain(&b[at + 4..at + 9]).all(u8::is_ascii_digit)
}
/// The position of `-of-` and the shard count `n` of a name ending `-NNNNN-of-NNNNN.gguf` whose shard number is within
/// 1..=n; `None` for any other name.
fn split_pattern(any: &str) -> Result<Option<(usize, usize)>, String> {
    let Some(at) = any.rfind("-of-") else {
        return Ok(None);
    };
    if !has_split_shape(any.as_bytes(), at) {
        return Ok(None);
    }
    let no = any[at - 5..at].parse::<usize>().map_err(|e| e.to_string())?;
    let n = any[at + 4..at + 9].parse::<usize>().map_err(|e| e.to_string())?;
    if n < 1 || no < 1 || no > n {
        return Ok(None);
    }
    Ok(Some((at, n)))
}
fn split_paths(any: &str) -> Result<Vec<String>, String> {
    let Some((at, n)) = split_pattern(any)? else {
        return Ok(vec![any.into()]);
    };
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| "shard allocation")?;
    for i in 1..=n {
        let mut path = any.to_owned();
        path.replace_range(at - 5..at, &format!("{i:05}"));
        if File::open(&path).is_err() {
            return Err(format!("missing model shard {path} (shard {i} of {n}; is the download complete?)"));
        }
        out.push(path);
    }
    Ok(out)
}
