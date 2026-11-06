//! The POSIX mapping calls (`mmap`) behind the module `imp`.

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
    let len = usize::try_from(file.metadata()?.len()).map_err(|_| io::Error::other("file too large"))?;
    if len == 0 {
        return Ok(ReadMap {
            ptr: std::ptr::NonNull::dangling().as_ptr(),
            len: 0,
            imp: Handle,
        });
    }
    // SAFETY: valid descriptor and length; a failed call returns MAP_FAILED (all bits set).
    let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
    if ptr as isize == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(ReadMap { ptr, len, imp: Handle })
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
    Ok(Shared { ptr, len, imp: Handle })
}

pub fn close(ptr: *const u8, len: usize, _handle: &Handle) {
    if len > 0 {
        // SAFETY: `ptr` and `len` are exactly the values returned by and passed to mmap.
        unsafe { munmap(ptr as *mut u8, len) };
    }
}
