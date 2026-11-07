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
        let bytes =
            usize::try_from(file.metadata().map_err(|e| e.to_string())?.len()).map_err(|_| "GGUF file too large")?;
        if bytes == 0 {
            return Err("empty GGUF file".into());
        }
        // Actual retained FD, PROT_READ | MAP_PRIVATE. No detached data handle.
        // SAFETY: a null hint, non-zero length and a live fd; the result is checked against MAP_FAILED before use
        // and unmapped in Drop.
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
    // borrows &self.
    // Residual (benchmark-only offline loader): truncating the file underneath raises SIGBUS and a concurrent writer
    // is visible through the shared pages; stable_length() brackets the copies in Model::expert.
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
#[path = "rust_bench_model/cursor.rs"]
mod cursor;
use cursor::{Cursor, copy};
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
        let tensors = read_tensors(&mut c, nt)?;
        let data_start = aligned_data_start(&metadata, c.at, map.bytes)?;
        Ok(Self { map, metadata, tensors, data_start })
    }
    fn meta(&self, key: &[u8]) -> Option<u64> {
        self.metadata.get(key).copied()
    }
}
/// Magic and version, then the tensor count and the metadata key count.
fn read_header(c: &mut Cursor) -> Result<(usize, u64), String> {
    if c.u32()? != 0x46554747 || c.u32()? != 3 {
        return Err("GGUF magic/version mismatch".into());
    }
    let nt = usize::try_from(c.u64()?).map_err(|_| "GGUF tensor count")?;
    let nk = c.u64()?;
    Ok((nt, nk))
}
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
fn read_tensors(c: &mut Cursor, nt: usize) -> Result<Vec<Tensor>, String> {
    let mut tensors = Vec::new();
    let mut names = HashSet::new();
    // A valid tensor header cannot be shorter than name length+nd+one dim+type+offset.
    if nt > (c.bytes.len().saturating_sub(c.at)) / 32 {
        return Err("truncated GGUF tensor table".into());
    }
    tensors.try_reserve_exact(nt).map_err(|_| "GGUF allocation")?;
    names.try_reserve(nt).map_err(|_| "GGUF allocation")?;
    for _ in 0..nt {
        tensors.push(read_tensor(c, &mut names)?);
    }
    Ok(tensors)
}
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
/// Start of the tensor data: the end of the tensor table rounded up to `general.alignment` (default 32).
fn aligned_data_start(metadata: &HashMap<Vec<u8>, u64>, at: usize, file_bytes: usize) -> Result<usize, String> {
    let alignment = metadata.get(b"general.alignment".as_slice()).copied().filter(|n| *n != 0).unwrap_or(32);
    let a = usize::try_from(alignment).map_err(|_| "GGUF alignment overflow")?;
    let data_start = at
        .checked_add(a - 1)
        .and_then(|n| n.checked_div(a))
        .and_then(|n| n.checked_mul(a))
        .ok_or("GGUF alignment overflow")?;
    if data_start > file_bytes {
        return Err("GGUF data start beyond file".into());
    }
    Ok(data_start)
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
        check_split(&shards)?;
        let index = build_index(&shards)?;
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
fn check_split(shards: &[Shard]) -> Result<(), String> {
    let n = shards.len();
    let first = &shards[0];
    if n == 1 && first.meta(b"split.count").unwrap_or(0) > 1 {
        return Err("split GGUF requires all shards".into());
    }
    if n > 1 {
        check_split_set(shards)?;
    }
    Ok(())
}
fn check_split_set(shards: &[Shard]) -> Result<(), String> {
    let n = shards.len();
    let first = &shards[0];
    if !first.metadata.contains_key(b"general.architecture".as_slice()) {
        return Err("first split shard lacks architecture".into());
    }
    let declared = first.meta(b"split.tensors.count");
    let mut total = 0usize;
    for (i, s) in shards.iter().enumerate() {
        check_split_member(s, (i, n), declared)?;
        total = total.checked_add(s.tensors.len()).ok_or("tensor count overflow")?;
    }
    if declared.is_some_and(|v| v != total as u64) {
        return Err("split GGUF tensor count mismatch".into());
    }
    Ok(())
}
/// `place` is the shard's (index, shard count).
fn check_split_member(s: &Shard, place: (usize, usize), declared: Option<u64>) -> Result<(), String> {
    let (i, n) = place;
    if s.meta(b"split.count") != Some(n as u64) || s.meta(b"split.no") != Some(i as u64) {
        return Err("split GGUF count/order mismatch".into());
    }
    if let Some(v) = declared {
        if s.meta(b"split.tensors.count") != Some(v) {
            return Err("split GGUF tensor count metadata mismatch".into());
        }
    }
    Ok(())
}
fn build_index(shards: &[Shard]) -> Result<HashMap<Vec<u8>, (usize, usize)>, String> {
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
fn split_paths(any: &str) -> Result<Vec<String>, String> {
    let Some((at, n)) = shard_layout(any)? else {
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
/// `Some((position of "-of-", shard count))` when `any` is `<name>-NNNNN-of-MMMMM.gguf` with a valid shard number.
fn shard_layout(any: &str) -> Result<Option<(usize, usize)>, String> {
    let Some(at) = any.rfind("-of-") else {
        return Ok(None);
    };
    if !is_shard_name(any.as_bytes(), at) {
        return Ok(None);
    }
    let no = any[at - 5..at].parse::<usize>().map_err(|e| e.to_string())?;
    let n = any[at + 4..at + 9].parse::<usize>().map_err(|e| e.to_string())?;
    if n < 1 || no < 1 || no > n {
        return Ok(None);
    }
    Ok(Some((at, n)))
}
fn is_shard_name(b: &[u8], at: usize) -> bool {
    at >= 6
        && b[at - 6] == b'-'
        && b.len() == at + 14
        && &b[at + 9..] == b".gguf"
        && b[at - 5..at].iter().chain(&b[at + 4..at + 9]).all(u8::is_ascii_digit)
}
