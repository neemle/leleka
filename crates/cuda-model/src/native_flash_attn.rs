//! Pure half of the Original `native_flash_attn.cu` (vector FlashAttention, short context): the launcher's argument
//! admission (`native_flash_attn_short_step` + `validate_spans`), the launch geometry, the device-side step validity
//! rule and an FP64 specification. CUDA source: `native_flash_attn.cu` (`leleka_native_flash_attn_short`), executed on
//! the host shim by oracle/drivers/flash_attn.cpp against the same specification.
//!
//! Explicit short-context adapter only: Q24x256, KV2x256, one query, F16 K/V, scale 1/16, no ALiBi/softcap/sink,
//! `capacity >= 256`, context 1..=256. Not a
//! 20K path. No Rust GPU owner launches it yet: `Module::launch` of the QSA prompt-attention ffi is one-dimensional
//! while this kernel needs a (32, 4) block (see [`LAUNCH`]).

pub const HEADS: usize = 24;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const MIN_CAPACITY: i64 = 256;
pub const MAX_CONTEXT: i32 = 256;
/// Padded length handed to the kernel (`ntiles_KV = ceil(256 / D) = 1`, so grid.y is 1).
pub const PADDED_LENGTH: i32 = 256;
pub const SCALE: f32 = 0.0625;
pub const STEP_COUNT: usize = 4;
pub const STEP_POS: usize = 0;
pub const STEP_NKV: usize = 1;
pub const STEP_NBID: usize = 2;
pub const STEP_WIDTH: usize = 3;
pub const STATUS_SUCCESS: i32 = 0;
pub const STATUS_UNSUPPORTED_STEP: i32 = 1;
pub const ENTRY: &str = "leleka_native_flash_attn_short";
/// Original build flag for this file (CMakeLists fast-math list).
pub const NVCC_FLAGS: &[&str] = &["-ptx", "-O3", "-arch=sm_120", "--use_fast_math"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
/// `attend<<<24, dim3(32, 4), 0, stream>>>`.
pub const LAUNCH: Launch = Launch { grid: [24, 1, 1], block: [32, 4, 1], dynamic_shared: 0 };

/// The device-side validity test at the top of the kernel.
pub fn step_is_valid(step: &[i32; STEP_COUNT], max_context: i32) -> bool {
    let width = step[STEP_WIDTH];
    width >= 1
        && width <= max_context
        && step[STEP_NKV] == width
        && step[STEP_POS] == width - 1
        && step[STEP_NBID] == width / 4
}
/// Status word the kernel writes (`valid ? Success : UnsupportedStep`).
pub fn step_status(step: &[i32; STEP_COUNT], max_context: i32) -> i32 {
    if step_is_valid(step, max_context) { STATUS_SUCCESS } else { STATUS_UNSUPPORTED_STEP }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub address: usize,
    pub bytes: usize,
    pub alignment: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    /// "native FlashAttention supports only Q24x256/KV2x256, capacity>=256 and context1..256 on an explicit stream"
    Unsupported,
    /// "native FlashAttention requires nonnull aligned bounded spans"
    SpanNotAdmitted,
    /// "native FlashAttention requires disjoint buffers"
    SpansOverlap,
}
impl AdmissionError {
    pub fn message(self) -> &'static str {
        match self {
            Self::Unsupported => {
                "native FlashAttention supports only Q24x256/KV2x256, capacity>=256 and context1..256 \
                 on an explicit stream"
            }
            Self::SpanNotAdmitted => "native FlashAttention requires nonnull aligned bounded spans",
            Self::SpansOverlap => "native FlashAttention requires disjoint buffers",
        }
    }
}
/// Everything `native_flash_attn_short_step` checks before launching. Addresses are the device pointers as integers;
/// `mask` is `Some(address)` for the optional additive mask.
#[derive(Clone, Copy, Debug)]
pub struct Arguments {
    pub n_head: i64,
    pub n_head_kv: i64,
    pub head_dim: i64,
    pub idx_block: i64,
    pub idx_top_k: i64,
    pub capacity: i64,
    pub max_context: i32,
    pub stream_present: bool,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub step: usize,
    pub output: usize,
    pub status: usize,
    pub mask: Option<usize>,
}
/// Literal `native_flash_attn_short_step` admission, including `validate_spans` (`UINTPTR_MAX` overflow, alignment,
/// pairwise disjointness in the order of the spans array).
pub fn admit(a: &Arguments) -> Result<Launch, AdmissionError> {
    if !shape_supported(a) || !limits_supported(a) {
        return Err(AdmissionError::Unsupported);
    }
    validate_spans(&argument_spans(a))?;
    Ok(LAUNCH)
}
fn shape_supported(a: &Arguments) -> bool {
    a.stream_present && a.n_head == 24 && a.n_head_kv == 2 && a.head_dim == 256 && a.idx_block == 4
}
fn limits_supported(a: &Arguments) -> bool {
    a.idx_top_k >= 256
        && a.capacity >= MIN_CAPACITY
        && (a.capacity as u64) <= (usize::MAX / 1024) as u64
        && a.max_context >= 1
        && a.max_context <= MAX_CONTEXT
}
fn argument_spans(a: &Arguments) -> Vec<Span> {
    let kv_bytes = a.capacity as usize * 1024;
    let mut spans = vec![
        Span { address: a.q, bytes: 24 * 256 * 4, alignment: 4 },
        Span { address: a.k, bytes: kv_bytes, alignment: 2 },
        Span { address: a.v, bytes: kv_bytes, alignment: 2 },
        Span { address: a.step, bytes: STEP_COUNT * 4, alignment: 4 },
        Span { address: a.output, bytes: 24 * 256 * 4, alignment: 4 },
        Span { address: a.status, bytes: 4, alignment: 4 },
    ];
    if let Some(mask) = a.mask {
        spans.push(Span { address: mask, bytes: 256 * 2, alignment: 2 });
    }
    spans
}
fn validate_spans(spans: &[Span]) -> Result<(), AdmissionError> {
    for (i, s) in spans.iter().enumerate() {
        if s.address == 0 || s.address % s.alignment != 0 || s.bytes > usize::MAX - s.address {
            return Err(AdmissionError::SpanNotAdmitted);
        }
        for p in &spans[..i] {
            if s.address < p.address + p.bytes && p.address < s.address + s.bytes {
                return Err(AdmissionError::SpansOverlap);
            }
        }
    }
    Ok(())
}

/// FP64 specification for one head: `q` is `[256]`, `k`/`v` are `[width][256]` of that head's KV head (already
/// F16-rounded values), `mask` additive logits per cell (`None` = zeros). The kernel's logit is `(q * scale) . k +
/// mask`.
pub fn reference_head(q: &[f32], k: &[Vec<f32>], v: &[Vec<f32>], mask: Option<&[f32]>) -> Vec<f32> {
    let width = k.len();
    assert!(width >= 1 && q.len() == HEAD_DIM && v.len() == width);
    let logits: Vec<f64> = (0..width)
        .map(|c| {
            let dot: f64 = (0..HEAD_DIM).map(|d| f64::from(q[d]) * f64::from(SCALE) * f64::from(k[c][d])).sum();
            dot + mask.map_or(0.0, |m| f64::from(m[c]))
        })
        .collect();
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = logits.iter().map(|x| (x - m).exp()).collect();
    let l: f64 = w.iter().sum();
    (0..HEAD_DIM).map(|d| (w.iter().zip(v).map(|(wi, row)| wi * f64::from(row[d])).sum::<f64>() / l) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn good() -> Arguments {
        Arguments {
            n_head: 24,
            n_head_kv: 2,
            head_dim: 256,
            idx_block: 4,
            idx_top_k: 2051,
            capacity: 4096,
            max_context: 256,
            stream_present: true,
            q: 0x1000_0000,
            k: 0x2000_0000,
            v: 0x3000_0000,
            step: 0x4000_0000,
            output: 0x5000_0000,
            status: 0x6000_0000,
            mask: Some(0x7000_0000),
        }
    }

    #[test]
    fn step_validity_is_the_device_rule() {
        let ok = |w: i32| [w - 1, w, w / 4, w];
        for w in [1, 2, 3, 4, 5, 100, 255, 256] {
            assert!(step_is_valid(&ok(w), 256), "{w}");
            assert_eq!(step_status(&ok(w), 256), STATUS_SUCCESS);
        }
        assert!(!step_is_valid(&ok(257), 256));
        assert!(!step_is_valid(&ok(100), 99), "context limit is the host's");
        assert!(!step_is_valid(&[0, 0, 0, 0], 256));
        assert!(!step_is_valid(&[5, 7, 1, 7], 256), "pos + 1 != width");
        assert!(!step_is_valid(&[6, 7, 2, 7], 256), "n_bid != width / 4");
        assert!(!step_is_valid(&[6, 6, 1, 7], 256), "n_kv != width");
        assert_eq!(step_status(&[6, 6, 1, 7], 256), STATUS_UNSUPPORTED_STEP);
    }

    #[test]
    fn admission_follows_the_launcher() {
        assert_eq!(admit(&good()), Ok(LAUNCH));
        assert_eq!(LAUNCH.block[0] * LAUNCH.block[1], 128);
        let mut a = good();
        a.mask = None;
        assert!(admit(&a).is_ok());
        assert_unsupported_arguments_are_refused();
        assert_span_violations_are_refused();
        assert_eq!(AdmissionError::SpansOverlap.message(), "native FlashAttention requires disjoint buffers");
    }

    fn assert_unsupported_arguments_are_refused() {
        for mutate in [
            (|a: &mut Arguments| a.stream_present = false) as fn(&mut Arguments),
            |a| a.n_head = 32,
            |a| a.n_head_kv = 4,
            |a| a.head_dim = 128,
            |a| a.idx_block = 8,
            |a| a.idx_top_k = 255,
            |a| a.capacity = 255,
            |a| a.max_context = 0,
            |a| a.max_context = 257,
        ] {
            let mut a = good();
            mutate(&mut a);
            assert_eq!(admit(&a), Err(AdmissionError::Unsupported));
        }
    }

    /// Spans: null, misaligned, overlapping (every pair order); exact adjacency is fine.
    fn assert_span_violations_are_refused() {
        let mut a = good();
        a.q = 0;
        assert_eq!(admit(&a), Err(AdmissionError::SpanNotAdmitted));
        let mut a = good();
        a.k += 1;
        assert_eq!(admit(&a), Err(AdmissionError::SpanNotAdmitted), "F16 spans need 2-byte alignment");
        let mut a = good();
        a.status = a.output + 24 * 256 * 4; // exactly adjacent to the output span: allowed
        assert!(admit(&a).is_ok());
        let mut a = good();
        a.status = a.output + 400; // inside the 24 KiB output span
        assert_eq!(admit(&a), Err(AdmissionError::SpansOverlap));
        let mut a = good();
        a.mask = Some(a.step);
        assert_eq!(admit(&a), Err(AdmissionError::SpansOverlap));
        let mut a = good();
        a.v = a.k + 4096 * 1024 - 2;
        assert_eq!(admit(&a), Err(AdmissionError::SpansOverlap));
    }

    #[test]
    fn reference_attention_basic_properties() {
        let q = vec![1.0f32; HEAD_DIM];
        let k0 = vec![0.5f32; HEAD_DIM];
        let v0: Vec<f32> = (0..HEAD_DIM).map(|d| d as f32).collect();
        // one cell: output == v
        assert_eq!(reference_head(&q, std::slice::from_ref(&k0), std::slice::from_ref(&v0), None), v0);
        // an additive -inf-like mask removes a cell
        let v1 = vec![7.0f32; HEAD_DIM];
        let masked = reference_head(&q, &[k0.clone(), k0.clone()], &[v0.clone(), v1.clone()], Some(&[0.0, -1e9]));
        assert_eq!(masked, v0);
        let even = reference_head(&q, &[k0.clone(), k0], &[v0.clone(), v1.clone()], None);
        for d in 0..HEAD_DIM {
            assert!((even[d] - 0.5 * (v0[d] + v1[d])).abs() < 1e-5);
        }
    }

    #[test]
    fn cuda_source_is_the_pinned_kernel() {
        let src = driver_source!("src/native_flash_attn.cu");
        assert!(src.contains(&format!("leleka_native_flash_attn_short")));
        assert!(src.contains("__launch_bounds__(128, 1)"));
        assert!(src.contains("kNativeFlashAttnUnsupportedStep"));
        assert!(NVCC_FLAGS.contains(&"--use_fast_math"));
    }
}
