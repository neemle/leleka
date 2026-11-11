//! The Windows mapping calls (`CreateFileMappingW`, `MapViewOfFile`) behind the module `imp`.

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
    fn CreateFileMappingW(file: isize, attrs: *mut u8, protect: u32, hi: u32, lo: u32, name: *const u16) -> isize;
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
    let result = map_read_only(file);
    // SAFETY: closing the handle created above; the mapping object keeps the file alive.
    unsafe { CloseHandle(file) };
    result
}

/// Map the whole file behind the open handle `file` read-only (an empty file maps nothing).
fn map_read_only(file: isize) -> io::Result<ReadMap> {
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
    view_whole_file(file, len)
}

/// An anonymous read-only mapping object over `file` and a view of all `len` bytes of it.
fn view_whole_file(file: isize, len: usize) -> io::Result<ReadMap> {
    // SAFETY: `file` is a valid handle; a null name creates an anonymous mapping object.
    let mapping = unsafe { CreateFileMappingW(file, std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null()) };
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
}

pub fn map_shared(file: &File, len: usize) -> io::Result<Shared> {
    let handle = file.as_raw_handle() as isize;
    // SAFETY: `handle` is a valid open file handle for the duration of the call.
    let mapping = unsafe { CreateFileMappingW(handle, std::ptr::null_mut(), PAGE_READWRITE, 0, 0, std::ptr::null()) };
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
