//! CPU core types and thread pinning (Windows; other systems report no topology and refuse to pin).
//!
//! Hybrid CPUs mix fast and slow cores, and the OS decides where threads run. A memory-bound kernel
//! can lose a lot on the slow cores or from migration, so the runtime needs to see the topology and
//! be able to choose. Only processor group 0 (at most 64 logical processors) is handled.

/// One physical core.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Core {
    /// Windows efficiency class: a higher number is a faster core type (relative on this machine).
    pub efficiency_class: u8,
    /// Whether the core runs two hardware threads.
    pub smt: bool,
    /// Affinity mask of this core's logical processors within group 0.
    pub mask: usize,
}

impl Core {
    /// Logical processor indices of this core, lowest first.
    pub fn logical_processors(&self) -> Vec<usize> {
        (0..usize::BITS as usize)
            .filter(|bit| self.mask >> bit & 1 == 1)
            .collect()
    }
}

#[cfg(windows)]
mod imp {
    use super::Core;

    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            length: *mut u32,
        ) -> i32;
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    }

    const RELATION_PROCESSOR_CORE: u32 = 0;
    const LTP_PC_SMT: u8 = 1;

    pub fn cores() -> Vec<Core> {
        let mut length: u32 = 0;
        // SAFETY: a null buffer with length 0 asks for the required size.
        unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                std::ptr::null_mut(),
                &mut length,
            )
        };
        if length == 0 {
            return Vec::new();
        }
        let mut buffer = vec![0u8; length as usize];
        // SAFETY: `buffer` holds `length` writable bytes.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                buffer.as_mut_ptr(),
                &mut length,
            )
        };
        if ok == 0 {
            return Vec::new();
        }
        parse_cores(&buffer[..length as usize])
    }

    /// The cores in the records `GetLogicalProcessorInformationEx` returned (processor group 0 only).
    fn parse_cores(buffer: &[u8]) -> Vec<Core> {
        let length = buffer.len();
        let mut cores = Vec::new();
        let mut offset = 0usize;
        while offset + 32 <= length {
            let size =
                u32::from_le_bytes(buffer[offset + 4..offset + 8].try_into().unwrap()) as usize;
            if size < 48 || offset + size > length {
                break;
            }
            let flags = buffer[offset + 8];
            let efficiency_class = buffer[offset + 9];
            let mask = group_zero_mask(&buffer[offset..offset + size]);
            if mask != 0 {
                cores.push(Core {
                    efficiency_class,
                    smt: flags & LTP_PC_SMT != 0,
                    mask,
                });
            }
            offset += size;
        }
        cores
    }

    /// The affinity mask of the record's processor group 0 (the mask is 0 when the core has no logical
    /// processor in it).
    fn group_zero_mask(record: &[u8]) -> usize {
        let size = record.len();
        let groups = u16::from_le_bytes(record[30..32].try_into().unwrap()) as usize;
        let mut mask = 0usize;
        for g in 0..groups {
            let base = 32 + g * 16;
            if base + 10 > size {
                break;
            }
            let group = u16::from_le_bytes(record[base + 8..base + 10].try_into().unwrap());
            if group == 0 {
                mask |= usize::from_le_bytes(record[base..base + 8].try_into().unwrap());
            }
        }
        mask
    }

    pub fn pin_current_thread(mask: usize) -> bool {
        if mask == 0 {
            return false;
        }
        // SAFETY: both functions only act on the calling thread; a zero return means failure.
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::Core;

    pub fn cores() -> Vec<Core> {
        Vec::new()
    }

    pub fn pin_current_thread(_mask: usize) -> bool {
        false
    }
}

/// The physical cores of processor group 0, in the order the OS reports them; empty if unknown.
pub fn cores() -> Vec<Core> {
    imp::cores()
}

/// Restrict the calling thread to the logical processors in `mask`; `false` if not possible.
pub fn pin_current_thread(mask: usize) -> bool {
    imp::pin_current_thread(mask)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn topology_is_consistent_and_pinning_works() {
        let cores = cores();
        assert!(!cores.is_empty());
        let mut seen = 0usize;
        for core in &cores {
            assert_eq!(
                seen & core.mask,
                0,
                "logical processors must not be shared between cores"
            );
            seen |= core.mask;
            assert_eq!(core.smt, core.logical_processors().len() > 1);
        }
        // Pin to the first logical processor of the first core, and back to everything.
        let first = cores[0].logical_processors()[0];
        assert!(pin_current_thread(1 << first));
        assert!(pin_current_thread(seen));
    }
}
