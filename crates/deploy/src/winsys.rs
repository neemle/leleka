//! The few Win32 calls the deployment tool makes: kernel random bytes, "is this pid alive", and the free space of a
//! volume. Everything else on Windows is plain `std`. The only module of this crate that contains `unsafe`.
#![allow(unsafe_code)]

use std::{os::windows::ffi::OsStrExt, path::Path};
use windows_sys::Win32::{
    Foundation::{CloseHandle, STILL_ACTIVE},
    Security::Cryptography::{BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom},
    Storage::FileSystem::GetDiskFreeSpaceExW,
    System::{
        Console::{CTRL_BREAK_EVENT, GenerateConsoleCtrlEvent, GetConsoleWindow},
        SystemInformation::{
            GetLogicalProcessorInformation, RelationProcessorCore,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
        },
        Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION},
    },
    UI::WindowsAndMessaging::{SW_HIDE, ShowWindow},
};

/// Physical cores of this machine (SMT siblings counted once), `None` when Windows does not say.
pub fn physical_cores() -> Option<u32> {
    let mut bytes = 0u32;
    // SAFETY: a size query: a null buffer with a zero length; the call reports the length it needs.
    unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes) };
    let entry = std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    if bytes == 0 || bytes as usize % entry != 0 {
        return None;
    }
    // SAFETY: an all-zero SYSTEM_LOGICAL_PROCESSOR_INFORMATION is a valid value (integers and a union of integers).
    let mut buffer: Vec<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> = (0..bytes as usize / entry)
        .map(|_| unsafe { std::mem::zeroed() })
        .collect();
    // SAFETY: `buffer` has exactly `bytes` writable bytes.
    if unsafe { GetLogicalProcessorInformation(buffer.as_mut_ptr(), &mut bytes) } == 0 {
        return None;
    }
    let cores = buffer
        .iter()
        .filter(|e| e.Relationship == RelationProcessorCore)
        .count() as u32;
    (cores > 0).then_some(cores)
}

/// `n` bytes from the system-preferred CNG random number generator.
pub fn random_bytes(n: usize) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0u8; n];
    let len = u32::try_from(n).map_err(|_| "too many random bytes requested".to_owned())?;
    // SAFETY: `bytes` is a live buffer of exactly `len` bytes; a null algorithm handle with
    // BCRYPT_USE_SYSTEM_PREFERRED_RNG is the documented form that needs no provider.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            bytes.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status == 0 {
        Ok(bytes)
    } else {
        Err(format!("BCryptGenRandom failed (NTSTATUS {status:#x})"))
    }
}

/// Is a process with this id running? (`false` when it cannot be opened: gone, or not ours to query.)
pub fn process_alive(pid: u32) -> bool {
    // SAFETY: OpenProcess takes plain integers; a returned handle is closed below on every path.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return false;
    }
    let mut code: u32 = 0;
    // SAFETY: `handle` is a valid process handle with query rights; `code` is a live u32.
    let ok = unsafe { GetExitCodeProcess(handle, &mut code) };
    // SAFETY: closing the handle opened above, once.
    unsafe { CloseHandle(handle) };
    ok != 0 && code == STILL_ACTIVE as u32
}

/// Hide the console window (the process was started by the logon task and must not show a window). The console itself
/// stays: the supervisor needs it to send Ctrl-Break to its children.
pub fn hide_console() {
    // SAFETY: no arguments; a missing console window is a valid state (null handle).
    unsafe {
        let window = GetConsoleWindow();
        if !window.is_null() {
            ShowWindow(window, SW_HIDE);
        }
    }
}

/// Send Ctrl-Break to the process group `group` (a child created with CREATE_NEW_PROCESS_GROUP): what a test or a tool
/// does to ask the supervisor for its graceful shutdown. False when the call failed (for example no console).
pub fn send_ctrl_break(group: u32) -> bool {
    // SAFETY: plain integers; the call only signals processes that share this console.
    unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, group) != 0 }
}

/// Bytes available to the calling user on the volume that holds `path` (the nearest existing ancestor is used).
pub fn free_bytes(path: &Path) -> Option<u64> {
    let mut current = path.to_path_buf();
    while !current.exists() {
        if !current.pop() {
            return None;
        }
    }
    let wide: Vec<u16> = current.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut available: u64 = 0;
    // SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the call; the out-pointers are live u64s or null
    // (the two optional totals).
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(available)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_bytes_differ_and_have_the_requested_length() {
        let (a, b) = (random_bytes(24).unwrap(), random_bytes(24).unwrap());
        assert_eq!((a.len(), b.len()), (24, 24));
        assert_ne!(a, b);
    }

    #[test]
    fn this_process_is_alive_and_an_unused_pid_is_not() {
        assert!(process_alive(std::process::id()));
        assert!(!process_alive(0x7fff_fff0));
    }

    #[test]
    fn the_temp_volume_reports_free_space_even_below_a_missing_directory() {
        let missing = std::env::temp_dir()
            .join("leleka-does-not-exist")
            .join("deeper");
        assert!(free_bytes(&missing).is_some_and(|bytes| bytes > 0));
    }
}
