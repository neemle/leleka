//! Host physical-memory admission, port of `conversation_memory.{hpp,cpp}`.
//!
//! Host physical memory only: not swap/commit or a container reservation.
//! Unknown telemetry is deliberately distinct from a measured zero, and
//! every ambiguity (malformed, duplicated, wrongly-united, I/O failure)
//! reads as unknown so admission fails closed.

use std::io::BufRead;

const KEY: &[u8] = b"MemAvailable:";

fn fields(line: &[u8]) -> Vec<&[u8]> {
    // The C++ stream extraction splits on the C-locale isspace set.
    line.split(|b| matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r'))
        .filter(|field| !field.is_empty())
        .collect()
}

fn parse_kb(value: &[u8]) -> Option<u64> {
    // `std::from_chars` for an unsigned type: digits only, no sign, no
    // whitespace, whole token consumed, no overflow.
    if value.is_empty() || !value.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(value).ok()?.parse::<u64>().ok()
}

/// `MemAvailable` in bytes from `/proc/meminfo`-formatted text.
pub fn mem_available(mut meminfo: impl BufRead) -> Option<u64> {
    let mut result: Option<u64> = None;
    let mut line = Vec::new();
    loop {
        line.clear();
        match meminfo.read_until(b'\n', &mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => return None,
        }
        let parts = fields(&line);
        if parts.first().copied() != Some(KEY) {
            continue;
        }
        if result.is_some() || parts.len() != 3 || parts[2] != b"kB" {
            return None;
        }
        let kb = parse_kb(parts[1])?;
        if kb > u64::MAX / 1024 {
            return None;
        }
        result = Some(kb * 1024);
    }
    result
}

/// Whether `allocation` fits in `available` while leaving `floor` free.
pub fn memory_admit(available: Option<u64>, allocation: u64, floor: u64) -> bool {
    available.is_some_and(|available| available >= floor && allocation <= available - floor)
}

/// Available host physical memory right now; `None` when unknown (any
/// non-Linux target, unreadable or malformed `/proc/meminfo`).
pub fn available_memory() -> Option<u64> {
    // with the memory governor installed: MemAvailable limited by the cgroup headroom, the same number every guard decides on
    if let Some(governor) = leleka_memory::Governor::global() {
        return governor.available_now();
    }
    #[cfg(target_os = "linux")]
    {
        let file = std::fs::File::open("/proc/meminfo").ok()?;
        mem_available(std::io::BufReader::new(file))
    }
    // Windows: the same text, rendered from GlobalMemoryStatusEx by leleka-memory.
    #[cfg(target_os = "windows")]
    {
        use leleka_memory::ProcSource;
        let text = leleka_memory::RealProc.read("/proc/meminfo").ok()?;
        mem_available(text.as_bytes())
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Option<u64> {
        mem_available(text.as_bytes())
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_renders_the_proc_meminfo_text_the_guards_parse() {
        use leleka_memory::ProcSource;
        let text = leleka_memory::RealProc.read("/proc/meminfo").unwrap();
        let available = mem_available(text.as_bytes()).expect("MemAvailable");
        assert!(available > (64 << 20));
    }

    // Ported from conversation_memory_test.cpp, check for check.
    #[test]
    fn missing_or_malformed_telemetry_is_unknown() {
        for text in [
            "",
            "MemFree: 100 kB\n",
            "MemAvailable: -1 kB\n",
            "MemAvailable: +1 kB\n",
            "MemAvailable: 1 MB\n",
            "MemAvailable: 1\n",
            "MemAvailable: 1x kB\n",
            "MemAvailable: 18446744073709551615 kB\n",
            "MemAvailable: 18446744073709551616 kB\n",
            "MemAvailable: 1 kB trailing\n",
            "MemAvailable: 1 kB\nMemAvailable: 2 kB\n",
        ] {
            assert_eq!(parse(text), None, "{text:?}");
        }
    }

    #[test]
    fn only_mem_available_is_counted() {
        assert_eq!(
            parse("MemTotal: 999999 kB\nMemAvailable:    12345 kB\nSwapFree: 777 kB\n"),
            Some(12345 * 1024)
        );
        assert_eq!(parse("MemAvailable: 0 kB"), Some(0));
        assert_eq!(parse("MemAvailable:\t7\tkB\r\n"), Some(7 * 1024));
        // A different key sharing the prefix is not MemAvailable.
        assert_eq!(parse("MemAvailableX: 5 kB\n"), None);
        let maximal = format!("MemAvailable: {} kB\n", u64::MAX / 1024);
        assert_eq!(parse(&maximal), Some(u64::MAX / 1024 * 1024));
    }

    #[test]
    fn io_failure_declines_admission() {
        struct Broken;
        impl std::io::Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("injected"))
            }
        }
        assert_eq!(mem_available(std::io::BufReader::new(Broken)), None);
    }

    #[test]
    fn admission_arithmetic_cannot_wrap() {
        assert!(
            !memory_admit(None, 0, 0),
            "unknown fails closed even with zero floor"
        );
        assert!(
            memory_admit(Some(100), 40, 60),
            "exact allocation plus floor fits"
        );
        assert!(
            !memory_admit(Some(99), 40, 60),
            "one byte below required memory rejected"
        );
        assert!(
            !memory_admit(Some(59), 0, 60),
            "floor subtraction cannot underflow"
        );
        assert!(memory_admit(Some(60), 0, 60), "post-capture floor check");
        assert!(
            !memory_admit(Some(100), u64::MAX, 1),
            "allocation arithmetic cannot overflow"
        );
        assert!(
            memory_admit(Some(u64::MAX), u64::MAX, 0),
            "maximal exact bound"
        );
        assert!(
            !memory_admit(Some(u64::MAX), u64::MAX, 1),
            "maximal sum overflow rejected"
        );
    }

    #[test]
    fn provider_returns_bytes_or_unknown() {
        let available = available_memory();
        assert!(available.is_none() || memory_admit(available, 0, 0));
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        assert_eq!(available, None);
    }
}
