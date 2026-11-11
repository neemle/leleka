//! Pure half of the Original `src/core/device.cu`: the `poison_kernel` launch loop, the `DeviceArena` bump allocator
//! arithmetic and the compute-capability policy of `device_info`. CUDA source of the kernel: `device_poison.cu`
//! (`leleka_poison_f32`). Messages are copied verbatim from the Original so logs and tests match.

pub const POISON_BITS: u32 = 0x7fc0_0000;
pub const POISON_THREADS: u64 = 256;
/// `max_blocks` of the Original loop: gridDim.x is 32-bit.
pub const POISON_MAX_BLOCKS: u64 = 0x7FFF_FFFF;
pub const ENTRY_POISON: &str = "leleka_poison_f32";

/// One `poison_kernel<<<chunk, 256>>>(base + b * 256 floats, n - b * 256)` of the constructor's loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoisonLaunch {
    /// First float of the launch (`b * threads`).
    pub float_offset: u64,
    pub blocks: u64,
    /// The kernel's `n_floats` argument (`n - b * threads`).
    pub n_floats: u64,
}
/// The loop of `DeviceArena::DeviceArena(bytes, ordinal, poison = true)`; `max_blocks` is a parameter only so tests can
/// exercise the slicing with small numbers (the Original uses [`POISON_MAX_BLOCKS`]).
pub fn poison_launches(bytes: u64, max_blocks: u64) -> Vec<PoisonLaunch> {
    let n = bytes / 4;
    let blocks = n.div_ceil(POISON_THREADS);
    let mut out = Vec::new();
    let mut b = 0;
    while b < blocks {
        let chunk = (blocks - b).min(max_blocks);
        out.push(PoisonLaunch { float_offset: b * POISON_THREADS, blocks: chunk, n_floats: n - b * POISON_THREADS });
        b += max_blocks;
    }
    out
}
/// Literal CPU model of `poison_kernel` over every thread of one launch, into `p` (floats as raw bits).
pub fn poison_model(p: &mut [u32], launch: &PoisonLaunch) {
    for i in 0..launch.blocks * POISON_THREADS {
        if i < launch.n_floats {
            p[(launch.float_offset + i) as usize] = POISON_BITS;
        }
    }
}

/// `DeviceArena`: one allocation bump-allocated below (the cudaMalloc/poison are the driver's).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceArenaPlan {
    capacity: u64,
    used: u64,
}
impl DeviceArenaPlan {
    pub fn new(bytes: u64) -> Result<Self, String> {
        if bytes == 0 {
            return Err("DeviceArena of 0 bytes".into());
        }
        Ok(Self { capacity: bytes, used: 0 })
    }
    pub fn capacity(&self) -> u64 {
        self.capacity
    }
    pub fn used(&self) -> u64 {
        self.used
    }
    /// `alloc(bytes, align)`: `Ok(None)` is the Original's `nullptr` for zero bytes; `Ok(Some(offset))` the aligned
    /// start. Hardening over the Original: `start + bytes` is overflow-checked (the Original's wraps and would accept
    /// it).
    pub fn alloc(&mut self, bytes: u64, align: u64) -> Result<Option<u64>, String> {
        if bytes == 0 {
            return Ok(None);
        }
        if align == 0 || (align & (align - 1)) != 0 {
            return Err("DeviceArena::alloc alignment must be a power of two".into());
        }
        let start = self.used.checked_add(align - 1).map(|v| v & !(align - 1));
        let end = start.and_then(|s| s.checked_add(bytes));
        match (start, end) {
            (Some(start), Some(end)) if end <= self.capacity => {
                self.used = end;
                Ok(Some(start))
            }
            _ => Err(self.out_of_memory(bytes, align, start)),
        }
    }
    fn out_of_memory(&self, bytes: u64, align: u64, start: Option<u64>) -> String {
        format!(
            "DeviceArena out of memory: asked for {bytes} B at offset {} (align {align}) in a {} B region - \
             the plan from P1.S9 did not close",
            start.unwrap_or(u64::MAX),
            self.capacity
        )
    }
}

/// `kMinCc` and `kNeed` of `device_info`: the release engine needs 7.5; the experimental Pascal/Volta build 6.0.
pub fn min_compute_capability(experimental_sm60: bool) -> (u32, &'static str) {
    if experimental_sm60 {
        (60, "6.0 or newer (this is the experimental Pascal / Volta build)")
    } else {
        (75, "7.5 or newer (RTX 20 / 30 / 40 / 50 series)")
    }
}
/// The refusal `device_info` throws for a card below the minimum (CUDA build), `Ok` otherwise.
pub fn check_compute_capability(name: &str, major: u32, minor: u32, experimental_sm60: bool) -> Result<(), String> {
    let (min, need) = min_compute_capability(experimental_sm60);
    if major * 10 + minor < min {
        return Err(format!(
            "device {name} reports compute capability {major}.{minor}; Strata needs compute capability {need}"
        ));
    }
    Ok(())
}
/// `device_summary` detail string (CUDA build): "compute capability %d.%d, %.1f GiB".
pub fn device_summary_detail(major: u32, minor: u32, total_global_mem: u64) -> String {
    format!("compute capability {major}.{minor}, {:.1} GiB", total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poison_loop_slices_like_the_original() {
        // 12 GB of floats is 1.2e7 blocks: one launch
        let big = poison_launches(12 << 30, POISON_MAX_BLOCKS);
        assert_eq!(big.len(), 1);
        assert_eq!(big[0], PoisonLaunch { float_offset: 0, blocks: (3u64 << 30).div_ceil(256), n_floats: 3u64 << 30 });
        // the slicing with a small max: 1000 floats -> 4 blocks, max 3 -> two launches
        let l = poison_launches(4000, 3);
        assert_eq!(
            l,
            vec![
                PoisonLaunch { float_offset: 0, blocks: 3, n_floats: 1000 },
                PoisonLaunch { float_offset: 768, blocks: 1, n_floats: 232 },
            ]
        );
        assert!(poison_launches(0, 3).is_empty());
        assert!(poison_launches(3, 3).is_empty(), "less than one float is nothing to poison");
    }

    #[test]
    fn poison_model_fills_exactly_the_floats_and_nothing_else() {
        let mut mem = vec![0xdead_beefu32; 1100];
        for launch in poison_launches(4000, 3) {
            poison_model(&mut mem, &launch);
        }
        assert!(mem[..1000].iter().all(|w| *w == POISON_BITS));
        assert!(mem[1000..].iter().all(|w| *w == 0xdead_beef));
        assert!(f32::from_bits(POISON_BITS).is_nan());
    }

    #[test]
    fn golden_poison_executed_on_the_host_shim_matches_the_model() {
        let g: serde_json::Value =
            serde_json::from_str(driver_source!("oracle/fixtures/misc_kernels_golden.json")).unwrap();
        let p = &g["poison"];
        let (bytes, words, max_blocks) =
            (p["bytes"].as_u64().unwrap(), p["words"].as_u64().unwrap() as usize, p["max_blocks"].as_u64().unwrap());
        let mut mem = vec![0xdead_beefu32; words];
        for launch in poison_launches(bytes, max_blocks) {
            poison_model(&mut mem, &launch);
        }
        let raw: Vec<u8> = mem.iter().flat_map(|w| w.to_le_bytes()).collect();
        let fnv =
            raw.iter().fold(1_469_598_103_934_665_603u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(1_099_511_628_211));
        assert_eq!(format!("{fnv:x}"), p["hash"].as_str().unwrap());
    }

    #[test]
    fn arena_bump_alignment_and_exhaustion() {
        let mut a = DeviceArenaPlan::new(1000).unwrap();
        assert_eq!(a.alloc(0, 7), Ok(None));
        assert_eq!(a.alloc(10, 1), Ok(Some(0)));
        assert_eq!(a.alloc(100, 256), Ok(Some(256)));
        assert_eq!(a.used(), 356);
        assert_eq!(a.alloc(1, 16), Ok(Some(368)));
        assert!(a.alloc(8, 3).unwrap_err().contains("power of two"));
        assert!(a.alloc(8, 0).unwrap_err().contains("power of two"));
        let err = a.alloc(700, 8).unwrap_err();
        assert_eq!(
            err,
            "DeviceArena out of memory: asked for 700 B at offset 376 (align 8) in a 1000 B region - \
             the plan from P1.S9 did not close"
        );
        assert_eq!(a.used(), 369, "a refused allocation leaves the arena untouched");
        assert!(a.alloc(u64::MAX, 8).is_err());
        assert_eq!(DeviceArenaPlan::new(0).unwrap_err(), "DeviceArena of 0 bytes");
    }

    #[test]
    fn compute_capability_policy() {
        assert!(check_compute_capability("RTX 5090", 12, 0, false).is_ok());
        assert!(check_compute_capability("RTX 2080", 7, 5, false).is_ok());
        assert_eq!(
            check_compute_capability("V100", 7, 0, false).unwrap_err(),
            "device V100 reports compute capability 7.0; Strata needs compute capability 7.5 or newer \
             (RTX 20 / 30 / 40 / 50 series)"
        );
        assert!(check_compute_capability("V100", 7, 0, true).is_ok());
        assert!(check_compute_capability("GTX 1080", 6, 1, true).is_ok());
        assert!(check_compute_capability("GTX 980", 5, 2, true).is_err());
        assert_eq!(device_summary_detail(12, 0, 32 << 30), "compute capability 12.0, 32.0 GiB");
    }

    #[test]
    fn cuda_source_is_the_poison_kernel() {
        let src = driver_source!("src/device_poison.cu");
        assert!(src.contains("void leleka_poison_f32(float* p, uint64_t n_floats)"));
        assert!(src.contains("0x7fc00000"));
        assert_eq!(POISON_BITS, 0x7fc00000);
    }
}
