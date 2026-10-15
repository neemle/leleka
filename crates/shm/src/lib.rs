//! File mappings: a read-only view of a model file, and a read-write region that two processes map from the
//! same file to exchange activations (the NPU service protocol, `docs/npu-service.md`).
//!
//! The safe API of [`Shared`] copies bytes in and out (`write`, `read`) instead of lending references, because
//! another process may write the same memory at any time: protocol rounds decide who owns which range when,
//! and a copy is the only access that is sound regardless.

use std::io;
use std::path::Path;

/// A read-only view of a whole file. Model files are treated as immutable while mapped.
pub struct ReadMap {
    ptr: *const u8,
    len: usize,
    imp: imp::Handle,
}

// SAFETY: read-only, never mutated through this type; the pointer is valid for the value's lifetime.
unsafe impl Send for ReadMap {}
// SAFETY: see above; only shared reads exist.
unsafe impl Sync for ReadMap {}

impl ReadMap {
    pub fn open(path: &Path) -> io::Result<Self> {
        imp::open_read(path)
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `ptr` points to `len` readable bytes that live until drop.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ReadMap {
    fn drop(&mut self) {
        imp::close(self.ptr, self.len, &self.imp);
    }
}

/// A read-write region backed by a file, mapped by every process that opens the same path.
pub struct Shared {
    ptr: *mut u8,
    len: usize,
    imp: imp::Handle,
}

// SAFETY: access goes through byte copies (`write`/`read`); the pointer is valid for the value's lifetime.
// Concurrent access by other processes is the caller's protocol.
unsafe impl Send for Shared {}
// SAFETY: see above.
unsafe impl Sync for Shared {}

impl Shared {
    /// Create (or truncate) the file at `path` with `len` bytes and map it read-write.
    pub fn create(path: &Path, len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::other("a shared region cannot be empty"));
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.set_len(len as u64)?;
        imp::map_shared(&file, len)
    }

    /// Map an existing region file created by [`Shared::create`].
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::other("region too large"))?;
        if len == 0 {
            return Err(io::Error::other("a shared region cannot be empty"));
        }
        imp::map_shared(&file, len)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    fn check(&self, offset: usize, bytes: usize) -> io::Result<()> {
        match offset.checked_add(bytes) {
            Some(end) if end <= self.len => Ok(()),
            _ => Err(io::Error::other(format!(
                "range {offset}+{bytes} is outside the {}-byte region",
                self.len
            ))),
        }
    }

    /// Copy `data` into the region at `offset`.
    pub fn write(&self, offset: usize, data: &[u8]) -> io::Result<()> {
        self.check(offset, data.len())?;
        // SAFETY: the range was checked against the mapping; `data` is a Rust slice the caller owns and the
        // mapping is separate memory, so the two cannot overlap.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(offset), data.len()) };
        Ok(())
    }

    /// Copy `out.len()` bytes at `offset` out of the region.
    pub fn read(&self, offset: usize, out: &mut [u8]) -> io::Result<()> {
        self.check(offset, out.len())?;
        // SAFETY: as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(offset), out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    /// The address of the byte at `offset`, for handing the memory to a library as a host buffer (the
    /// OpenVINO tensors of the NPU service). Using the pointer is the caller's `unsafe`.
    pub fn address_of(&self, offset: usize, bytes: usize) -> io::Result<*mut u8> {
        self.check(offset, bytes)?;
        // SAFETY: in range (checked), so the offset pointer stays inside the allocation.
        Ok(unsafe { self.ptr.add(offset) })
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        imp::close(self.ptr, self.len, &self.imp);
    }
}

#[cfg(windows)]
mod imp {
    use super::{ReadMap, Shared};
    use std::fs::File;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    pub struct Handle {
        mapping: isize,
    }

    unsafe extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            security: *mut u8,
            disposition: u32,
            flags: u32,
            template: isize,
        ) -> isize;
        fn GetFileSizeEx(file: isize, size: *mut i64) -> i32;
        fn CreateFileMappingW(
            file: isize,
            attrs: *mut u8,
            protect: u32,
            hi: u32,
            lo: u32,
            name: *const u16,
        ) -> isize;
        fn MapViewOfFile(mapping: isize, access: u32, hi: u32, lo: u32, bytes: usize) -> *mut u8;
        fn UnmapViewOfFile(base: *const u8) -> i32;
        fn CloseHandle(handle: isize) -> i32;
    }

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    const PAGE_READONLY: u32 = 2;
    const PAGE_READWRITE: u32 = 4;
    const FILE_MAP_READ: u32 = 4;
    const FILE_MAP_WRITE: u32 = 2;
    const INVALID_HANDLE_VALUE: isize = -1;

    pub fn open_read(path: &Path) -> io::Result<ReadMap> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 string; other arguments are plain values.
        let file = unsafe {
            CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                0,
            )
        };
        if file == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let result = (|| {
            let mut size: i64 = 0;
            // SAFETY: `file` is a valid handle and `size` is writable.
            if unsafe { GetFileSizeEx(file, &mut size) } == 0 {
                return Err(io::Error::last_os_error());
            }
            let len = usize::try_from(size).map_err(|_| io::Error::other("file too large"))?;
            if len == 0 {
                return Ok(ReadMap {
                    ptr: std::ptr::NonNull::dangling().as_ptr(),
                    len: 0,
                    imp: Handle { mapping: 0 },
                });
            }
            // SAFETY: `file` is a valid handle; a null name creates an anonymous mapping object.
            let mapping = unsafe {
                CreateFileMappingW(
                    file,
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping == 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `mapping` is a valid mapping handle; length 0 maps the whole file.
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
            if ptr.is_null() {
                let e = io::Error::last_os_error();
                // SAFETY: closing the handle created above.
                unsafe { CloseHandle(mapping) };
                return Err(e);
            }
            Ok(ReadMap {
                ptr,
                len,
                imp: Handle { mapping },
            })
        })();
        // SAFETY: closing the handle created above; the mapping object keeps the file alive.
        unsafe { CloseHandle(file) };
        result
    }

    pub fn map_shared(file: &File, len: usize) -> io::Result<Shared> {
        let handle = file.as_raw_handle() as isize;
        // SAFETY: `handle` is a valid open file handle for the duration of the call.
        let mapping = unsafe {
            CreateFileMappingW(
                handle,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `mapping` is a valid read-write mapping handle; length 0 maps the whole file.
        let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0) };
        if ptr.is_null() {
            let e = io::Error::last_os_error();
            // SAFETY: closing the handle created above.
            unsafe { CloseHandle(mapping) };
            return Err(e);
        }
        Ok(Shared {
            ptr,
            len,
            imp: Handle { mapping },
        })
    }

    pub fn close(ptr: *const u8, len: usize, handle: &Handle) {
        if len == 0 {
            return;
        }
        // SAFETY: `ptr` is the base returned by MapViewOfFile and `handle.mapping` the mapping handle.
        unsafe {
            UnmapViewOfFile(ptr);
            CloseHandle(handle.mapping);
        }
    }
}

#[cfg(unix)]
mod imp {
    use super::{ReadMap, Shared};
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::Path;

    pub struct Handle;

    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_SHARED: i32 = 1;
    const MAP_PRIVATE: i32 = 2;

    pub fn open_read(path: &Path) -> io::Result<ReadMap> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::other("file too large"))?;
        if len == 0 {
            return Ok(ReadMap {
                ptr: std::ptr::NonNull::dangling().as_ptr(),
                len: 0,
                imp: Handle,
            });
        }
        // SAFETY: valid descriptor and length; a failed call returns MAP_FAILED (all bits set).
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(ReadMap {
            ptr,
            len,
            imp: Handle,
        })
    }

    pub fn map_shared(file: &File, len: usize) -> io::Result<Shared> {
        // SAFETY: valid descriptor and length; a failed call returns MAP_FAILED (all bits set).
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Shared {
            ptr,
            len,
            imp: Handle,
        })
    }

    pub fn close(ptr: *const u8, len: usize, _handle: &Handle) {
        if len > 0 {
            // SAFETY: `ptr` and `len` are exactly the values returned by and passed to mmap.
            unsafe { munmap(ptr as *mut u8, len) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("leleka-shm-{name}-{}", std::process::id()))
    }

    #[test]
    fn a_read_map_shows_the_file() {
        let path = temp("read");
        std::fs::write(&path, b"hello mapping").unwrap();
        let map = ReadMap::open(&path).unwrap();
        assert_eq!(map.as_bytes(), b"hello mapping");
        drop(map);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn two_mappings_of_one_region_see_each_others_writes() {
        let path = temp("shared");
        let a = Shared::create(&path, 4096).unwrap();
        let b = Shared::open(&path).unwrap();
        assert_eq!(b.len(), 4096);
        a.write(100, b"from a").unwrap();
        let mut got = [0u8; 6];
        b.read(100, &mut got).unwrap();
        assert_eq!(&got, b"from a");
        b.write(4090, b"tail!!").unwrap();
        let mut tail = [0u8; 6];
        a.read(4090, &mut tail).unwrap();
        assert_eq!(&tail, b"tail!!");
        drop((a, b));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn out_of_range_access_is_an_error() {
        let path = temp("range");
        let a = Shared::create(&path, 64).unwrap();
        assert!(a.write(60, &[0u8; 8]).is_err());
        assert!(a.read(usize::MAX, &mut [0u8; 1]).is_err());
        assert!(a.address_of(0, 65).is_err());
        assert!(a.address_of(0, 64).is_ok());
        drop(a);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn an_empty_region_is_refused() {
        assert!(Shared::create(&temp("empty"), 0).is_err());
    }
}
