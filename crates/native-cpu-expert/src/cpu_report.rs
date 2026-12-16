//! Start-up report of the CPUs the expert kernels run on and of the kernel family chosen for them (operator log only,
//! no behaviour).
//!
//! The kernel family (AVX-512 or AVX2) is decided once per process by `rust_simd::dispatch()`. This report probes
//! every logical CPU the process may run on (a thread pinned to it, `cpuid`, `xgetbv`) and groups the identical ones,
//! so a machine with several packages or with unlike cores shows each kind on its own line, and a core that cannot run
//! the chosen family is named.
use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};

#[derive(Clone, PartialEq, Eq)]
struct Core {
    brand: String,
    avx2: bool,
    avx512: [bool; 6],
}

const AVX512_NAMES: [&str; 6] = ["F", "BW", "VL", "DQ", "VBMI", "VNNI"];

/// The CPU brand string from the extended leaves (empty when the CPU has none).
fn brand_string() -> String {
    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return String::new();
    }
    let mut raw = Vec::with_capacity(48);
    for leaf in 0x8000_0002..=0x8000_0004u32 {
        let r = __cpuid(leaf);
        for w in [r.eax, r.ebx, r.ecx, r.edx] {
            raw.extend_from_slice(&w.to_le_bytes());
        }
    }
    String::from_utf8_lossy(&raw).trim_matches(|c: char| c == '\0' || c.is_whitespace()).to_owned()
}

/// AVX2/FMA/F16C and the six AVX-512 subsets of the calling core (leaf 7 must exist).
///
/// # Safety
/// CPUID is always available on x86_64; XGETBV only after the OSXSAVE bit is seen.
unsafe fn feature_bits() -> (bool, [bool; 6]) {
    unsafe {
        let c1 = __cpuid(1).ecx;
        let osxsave = c1 & (1 << 27) != 0;
        let xcr0 = if osxsave { _xgetbv(0) } else { 0 };
        let l7 = __cpuid_count(7, 0);
        let avx2 = [12, 27, 28, 29].iter().all(|b| c1 & (1 << b) != 0) && xcr0 & 6 == 6 && l7.ebx & (1 << 5) != 0;
        let os512 = osxsave && xcr0 & 0xe6 == 0xe6;
        let bits = [
            l7.ebx & (1 << 16) != 0,
            l7.ebx & (1 << 30) != 0,
            l7.ebx & (1 << 31) != 0,
            l7.ebx & (1 << 17) != 0,
            l7.ecx & (1 << 1) != 0,
            l7.ecx & (1 << 11) != 0,
        ];
        (avx2, bits.map(|b| b && os512))
    }
}

/// The features of the core the calling thread runs on. The gates mirror `rust_simd::probe_avx2` / `probe_avx512`.
fn probe() -> Core {
    // SAFETY: CPUID is always available on x86_64; XGETBV only after the OSXSAVE bit is seen.
    unsafe {
        let max = __cpuid(0).eax;
        let brand = brand_string();
        if max < 7 {
            return Core { brand, avx2: false, avx512: [false; 6] };
        }
        let (avx2, avx512) = feature_bits();
        Core { brand, avx2, avx512 }
    }
}

fn avx512_complete(c: &Core) -> bool {
    c.avx512.iter().all(|b| *b)
}

/// `0-7,12` style list of CPU indexes.
fn ranges(cpus: &[usize]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < cpus.len() {
        let mut j = i;
        while j + 1 < cpus.len() && cpus[j + 1] == cpus[j] + 1 {
            j += 1;
        }
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(&if i == j { cpus[i].to_string() } else { format!("{}-{}", cpus[i], cpus[j]) });
        i = j + 1;
    }
    out
}

/// The logical CPUs the process may run on, grouped by identical probe result (first-seen order).
fn probe_groups() -> Vec<(Core, Vec<usize>)> {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get()).min(256);
    let mut groups: Vec<(Core, Vec<usize>)> = Vec::new();
    for cpu in 0..n {
        // a pinned probe thread per logical CPU; a refused pin probes wherever the thread runs (the line then shows
        // that CPU's kind)
        let core = std::thread::spawn(move || {
            let previous = crate::rust_topology::pin_current_thread(cpu as i32);
            let core = probe();
            crate::rust_topology::restore_thread_affinity(previous);
            core
        })
        .join();
        let Ok(core) = core else { continue };
        match groups.iter_mut().find(|(g, _)| *g == core) {
            Some((_, cpus)) => cpus.push(cpu),
            None => groups.push((core, vec![cpu])),
        }
    }
    groups
}

/// The AVX-512 part of a core line: all, none, or which subsets it has and lacks.
fn avx512_summary(core: &Core) -> String {
    let have: Vec<&str> = AVX512_NAMES.iter().zip(core.avx512).filter(|(_, b)| *b).map(|(n, _)| *n).collect();
    let lacks: Vec<&str> = AVX512_NAMES.iter().zip(core.avx512).filter(|(_, b)| !*b).map(|(n, _)| *n).collect();
    if lacks.is_empty() {
        "AVX-512 F/BW/VL/DQ/VBMI/VNNI: all".to_owned()
    } else if have.is_empty() {
        "AVX-512: none".to_owned()
    } else {
        format!("AVX-512: has {}, lacks {}", have.join("/"), lacks.join("/"))
    }
}

/// The report line of one group of identical logical CPUs.
fn core_line(core: &Core, cpus: &[usize]) -> String {
    format!(
        "cpu: logical {} ({}): {}; AVX2/FMA/F16C: {}; {}; kernel family on this core: {}",
        ranges(cpus),
        cpus.len(),
        if core.brand.is_empty() { "unknown model" } else { &core.brand },
        if core.avx2 { "yes" } else { "no" },
        avx512_summary(core),
        if avx512_complete(core) {
            "AVX-512"
        } else if core.avx2 {
            "AVX2"
        } else {
            "none (unsupported)"
        }
    )
}

/// The line with the kernel family the process chose and the environment switches that changed it.
fn process_line(dispatch: &crate::rust_simd::Dispatch) -> String {
    let mut switches = Vec::new();
    for name in ["LELEKA_FORCE_AVX2", "LELEKA_NO_IQ512", "LELEKA_NO_IQ256", "LELEKA_NO_IQ4NL"] {
        if crate::settings::var_os(name).is_some() {
            switches.push(name);
        }
    }
    format!(
        "cpu: process kernel family {} (IQ rows: 512-bit {}, 256-bit {}; IQ4_NL {}){}",
        if dispatch.avx512 { "AVX-512" } else { "AVX2" },
        if dispatch.iq512 { "on" } else { "off" },
        if dispatch.iq256 { "on" } else { "off" },
        if dispatch.iq4nl { "on" } else { "off" },
        if switches.is_empty() { String::new() } else { format!("; overridden by {}", switches.join(", ")) }
    )
}

/// One line per kind of logical CPU, then one line with the kernel family the process chose and the switches that
/// changed it.
pub fn cpu_kernel_report() -> Vec<String> {
    let groups = probe_groups();
    let mut lines: Vec<String> = groups.iter().map(|(core, cpus)| core_line(core, cpus)).collect();
    let dispatch = crate::rust_simd::dispatch();
    lines.push(process_line(dispatch));
    if groups.len() > 1
        && groups.iter().any(|(c, _)| avx512_complete(c) != dispatch.avx512 && (dispatch.avx512 || avx512_complete(c)))
    {
        lines.push(
            concat!(
                "cpu: WARNING: the logical CPUs differ in AVX-512 support but the kernel family is chosen once per ",
                "process; a worker pinned to a core without it would fault or be refused"
            )
            .to_owned(),
        );
    }
    lines
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_report_names_every_logical_cpu_once_and_the_process_family() {
        let lines = super::cpu_kernel_report();
        eprintln!("{}", lines.join("\n"));
        assert!(lines.iter().any(|l| l.starts_with("cpu: logical ")));
        assert!(lines.iter().any(|l| l.starts_with("cpu: process kernel family ")));
        let n = std::thread::available_parallelism().map_or(1, |n| n.get()).min(256);
        let counted: usize = lines
            .iter()
            .filter(|l| l.starts_with("cpu: logical "))
            .map(|l| l.split(['(', ')']).nth(1).and_then(|c| c.parse::<usize>().ok()).unwrap_or(0))
            .sum();
        assert_eq!(counted, n, "every probed logical CPU is in exactly one group");
    }
}
