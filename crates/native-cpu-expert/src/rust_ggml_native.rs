//! Pinned GGML native x86 compiler branches; no caller-selected ISA/math policy.
//! The integration patch keeps the original AVX2 bodies as the unselected branch.
use super::rust_ggml::Kind;
use std::arch::{asm, x86_64::*};
use std::sync::OnceLock;

// These correspond to actual GGML compiler macros, not a runtime highest-ISA
// heuristic. Root must seal compiler features together with the Original build.
const F: bool = cfg!(target_feature = "avx512f");
const BF: bool = cfg!(target_feature = "avx512bf16");
const PH: bool = cfg!(target_feature = "avx512fp16");
const V512: bool = cfg!(target_feature = "avx512vnni") && cfg!(target_feature = "avx512vl");
const V256: bool = cfg!(target_feature = "avxvnni");
const SIGNED: bool = cfg!(target_feature = "avxvnniint8");

pub(super) fn compiled_admitted() -> bool {
    static ADMITTED: OnceLock<bool> = OnceLock::new();
    *ADMITTED.get_or_init(probe)
}
fn probe() -> bool {
    // SAFETY: CPUID is available on x86_64; XGETBV follows OSXSAVE.
    // No STRATA_FORCE_AVX2 read here: that flag only controls Original explicit
    // IQ/Q2 dispatch and does not change compiled GGML type-trait arithmetic.
    unsafe { probe_cpu() }
}
/// CPUID leaf 1 ECX bits 12 (FMA), 27 (OSXSAVE), 28 (AVX) and 29 (F16C) are all set.
fn leaf1_ok(ecx: u32) -> bool {
    !([12, 27, 28, 29].iter().any(|b| ecx & (1 << b) == 0))
}
/// The compiled-in AVX-512 branches need the OS-enabled ZMM state and AVX512BW (leaf 7 EBX bit 16).
fn wide_state_ok(xcr: u64, leaf7: &CpuidResult) -> bool {
    let wide = F || BF || PH || V512;
    !(wide && (xcr & 0xe6 != 0xe6 || leaf7.ebx & (1 << 16) == 0))
}
/// The compiled-in FP16 branch needs AVX512-FP16 (leaf 7 EDX bit 23).
fn fp16_ok(leaf7: &CpuidResult) -> bool {
    !(PH && leaf7.edx & (1 << 23) == 0)
}
/// The compiled-in AVX512-VNNI branch needs AVX512VL (EBX bit 31) and AVX512-VNNI (ECX bit 11).
fn vnni512_ok(leaf7: &CpuidResult) -> bool {
    !(V512 && (leaf7.ebx & (1 << 31) == 0 || leaf7.ecx & (1 << 11) == 0))
}
/// The compiled-in BF16 / AVX-VNNI / AVX-VNNI-INT8 branches need the matching bits of leaf 7 sub-leaf 1.
fn subleaf1_ok(leaf7: &CpuidResult) -> bool {
    if !(BF || V256 || SIGNED) {
        return true;
    }
    if leaf7.eax < 1 {
        return false;
    }
    let p1 = __cpuid_count(7, 1);
    !(BF && p1.eax & (1 << 5) == 0) && !(V256 && p1.eax & (1 << 4) == 0) && !(SIGNED && p1.edx & (1 << 4) == 0)
}
/// Every CPU capability the compiled branches rely on is present and OS-enabled.
unsafe fn probe_cpu() -> bool {
    // SAFETY: CPUID is available on x86_64; XGETBV follows OSXSAVE (leaf 1 ECX bit 27, checked before it is read).
    unsafe {
        if __cpuid(0).eax < 7 {
            return false;
        }
        if !leaf1_ok(__cpuid(1).ecx) {
            return false;
        }
        let xcr = _xgetbv(0);
        if xcr & 6 != 6 {
            return false;
        }
        let leaf7 = __cpuid_count(7, 0);
        leaf7.ebx & (1 << 5) != 0
            && wide_state_ok(xcr, &leaf7)
            && fp16_ok(&leaf7)
            && vnni512_ok(&leaf7)
            && subleaf1_ok(&leaf7)
    }
}

// SAFETY contract: actual caller has admitted CPU, kind/whole row size and
// initialized activation length. The source/result creates no finite certificate.
pub(super) unsafe fn float_dot(kind: Kind, row: &[u8], f: &[f32], h: &[u16]) -> Option<f32> {
    unsafe {
        match kind {
            Kind::F32 => f32_dot_native(row, f),
            Kind::F16 => f16_dot_native(row, h),
            Kind::Bf16 => bf16_dot_native(row, h),
            _ => None,
        }
    }
}
/// F32 rows: the AVX-512F branch when it is compiled in.
unsafe fn f32_dot_native(row: &[u8], f: &[f32]) -> Option<f32> {
    // SAFETY: the contract of `float_dot` (admitted CPU, whole row, initialized activation) holds for this call too.
    unsafe { if F { Some(f32_dot(row, f)) } else { None } }
}
/// F16 rows: the AVX512-FP16 branch, else the AVX-512F one, whichever is compiled in.
unsafe fn f16_dot_native(row: &[u8], h: &[u16]) -> Option<f32> {
    // SAFETY: the contract of `float_dot` (admitted CPU, whole row, initialized activation) holds for this call too.
    unsafe {
        if F && PH {
            Some(f16_ph_dot(row, h))
        } else if F {
            Some(f16_dot(row, h))
        } else {
            None
        }
    }
}
/// BF16 rows: the AVX512-BF16 branch, else the AVX-512F one, whichever is compiled in.
unsafe fn bf16_dot_native(row: &[u8], h: &[u16]) -> Option<f32> {
    // SAFETY: the contract of `float_dot` (admitted CPU, whole row, initialized activation) holds for this call too.
    unsafe {
        if BF {
            Some(bf16_dot(row, h))
        } else if F {
            Some(bf16_f_dot(row, h))
        } else {
            None
        }
    }
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn f32_dot(row: &[u8], y: &[f32]) -> f32 {
    unsafe {
        let n = y.len();
        let np = n & !63;
        let mut a = [_mm512_setzero_ps(); 4];
        for i in (0..np).step_by(64) {
            for (j, a) in a.iter_mut().enumerate() {
                let k = i + j * 16;
                *a = _mm512_fmadd_ps(
                    _mm512_loadu_ps(row.as_ptr().add(k * 4).cast()),
                    _mm512_loadu_ps(y.as_ptr().add(k)),
                    *a,
                );
            }
        }
        let mut s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[2]), _mm512_add_ps(a[1], a[3])));
        for i in np..n {
            s += f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap()) * y[i];
        }
        s
    }
}

#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn f16_dot(row: &[u8], y: &[u16]) -> f32 {
    unsafe {
        let n = y.len();
        let np = n & !63;
        let mut a = [_mm512_setzero_ps(); 4];
        for i in (0..np).step_by(64) {
            for (j, a) in a.iter_mut().enumerate() {
                let k = i + j * 16;
                *a = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(row.as_ptr().add(k * 2).cast())),
                    _mm512_cvtph_ps(_mm256_loadu_si256(y.as_ptr().add(k).cast())),
                    *a,
                );
            }
        }
        let mut s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[2]), _mm512_add_ps(a[1], a[3]))) as f64;
        for i in np..n {
            s += (super::rust_simd::half(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]))
                * super::rust_simd::half(y[i])) as f64;
        }
        s as f32
    }
}

#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn bf16_dot(row: &[u8], y: &[u16]) -> f32 {
    unsafe {
        let mut i = 0;
        let mut a = _mm512_setzero_ps();
        let mut b = a;
        while i + 64 <= y.len() {
            a = _mm512_dpbf16_ps(
                a,
                std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(row.as_ptr().add(i * 2).cast())),
                std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(y.as_ptr().add(i).cast())),
            );
            b = _mm512_dpbf16_ps(
                b,
                std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(row.as_ptr().add((i + 32) * 2).cast())),
                std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(y.as_ptr().add(i + 32).cast())),
            );
            i += 64;
        }
        let mut s = 0.0f64;
        s += _mm512_reduce_add_ps(a) as f64;
        s += _mm512_reduce_add_ps(b) as f64;
        bf16_tail(row, y, i, s)
    }
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn bf16_load(p: *const u8) -> __m512 {
    unsafe { _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(p.cast())))) }
}
#[target_feature(enable = "avx512f,avx2")]
unsafe fn bf16_f_dot(row: &[u8], y: &[u16]) -> f32 {
    unsafe {
        let mut i = 0;
        let mut a = _mm512_setzero_ps();
        let mut b = a;
        while i + 32 <= y.len() {
            a = _mm512_add_ps(
                _mm512_mul_ps(bf16_load(row.as_ptr().add(i * 2)), bf16_load(y.as_ptr().add(i).cast())),
                a,
            );
            b = _mm512_add_ps(
                _mm512_mul_ps(bf16_load(row.as_ptr().add((i + 16) * 2)), bf16_load(y.as_ptr().add(i + 16).cast())),
                b,
            );
            i += 32;
        }
        let mut s = 0.0f64;
        s += _mm512_reduce_add_ps(a) as f64;
        s += _mm512_reduce_add_ps(b) as f64;
        bf16_tail(row, y, i, s)
    }
}
fn bf16_tail(row: &[u8], y: &[u16], i: usize, mut s: f64) -> f32 {
    for i in i..y.len() {
        let x = f32::from_bits((u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]) as u32) << 16);
        s += (x * f32::from_bits((y[i] as u32) << 16)) as f64;
    }
    s as f32
}

// Stable Rust lacks stable __m512h/f16 intrinsics. These instruction-only leaves
// keep the actual FP16 hardware accumulator rather than widening it to F32.
#[target_feature(enable = "avx512f")]
unsafe fn ph_fma(mut a: __m512i, x: __m512i, y: __m512i) -> __m512i {
    unsafe {
        asm!("vfmadd231ph {a}, {x}, {y}", a = inout(zmm_reg) a, x = in(zmm_reg) x, y = in(zmm_reg) y,
        options(pure, nomem, nostack));
        a
    }
}
#[target_feature(enable = "avx512f")]
unsafe fn ph_add(a: __m512i, b: __m512i) -> __m512i {
    unsafe {
        let c: __m512i;
        asm!("vaddph {c}, {a}, {b}", c = out(zmm_reg) c, a = in(zmm_reg) a, b = in(zmm_reg) b,
        options(pure, nomem, nostack));
        c
    }
}
#[target_feature(enable = "avx512f")]
unsafe fn ph_add_prefix(a: __m512i, b: __m512i, mask: u16) -> __m512i {
    unsafe {
        let c: __m512i;
        // The shrinking reduction only evaluates the retained lanes. kreg uses
        // kmovw, zeroing the high mask bits; no AVX512BW/VL instructions are needed.
        asm!("vaddph {c} {{{mask}}}{{z}}, {a}, {b}", c = out(zmm_reg) c,
        mask = in(kreg) mask, a = in(zmm_reg) a, b = in(zmm_reg) b,
        options(pure, nomem, nostack));
        c
    }
}
#[target_feature(enable = "avx512f,f16c")]
unsafe fn ph_reduce(mut a: __m512i) -> f32 {
    unsafe {
        // Same halve-and-add tree as _mm512_reduce_add_ph; each node is actual
        // half addition, including its rounding/overflow, not a float emulation.
        for offset in [16, 8, 4, 2, 1] {
            let words = std::mem::transmute::<__m512i, [u16; 32]>(a);
            let mut other = [0u16; 32];
            other[..offset].copy_from_slice(&words[offset..2 * offset]);
            a = ph_add_prefix(a, std::mem::transmute::<[u16; 32], __m512i>(other), ((1u32 << offset) - 1) as u16);
        }
        super::rust_simd::half(std::mem::transmute::<__m512i, [u16; 32]>(a)[0])
    }
}
#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn f16_ph_dot(row: &[u8], y: &[u16]) -> f32 {
    unsafe {
        let n = y.len();
        let np = n & !127;
        let mut a = [_mm512_setzero_si512(); 4];
        for i in (0..np).step_by(128) {
            for (j, a) in a.iter_mut().enumerate() {
                let k = i + j * 32;
                *a = ph_fma(
                    *a,
                    _mm512_loadu_si512(row.as_ptr().add(k * 2).cast()),
                    _mm512_loadu_si512(y.as_ptr().add(k).cast()),
                );
            }
        }
        let mut s = ph_reduce(ph_add(ph_add(a[0], a[2]), ph_add(a[1], a[3]))) as f64;
        for i in np..n {
            s += (super::rust_simd::half(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]))
                * super::rust_simd::half(y[i])) as f64;
        }
        s as f32
    }
}

pub(super) unsafe fn convert_bf16(x: &[f32], y: &mut [u16]) -> bool {
    // bf16_convert stores 32 u16 per step through a raw pointer; keep the destination at least as long as the source.
    assert_eq!(x.len(), y.len());
    if !BF {
        return false;
    }
    // Actual caller owns initialized length-matched destination and admitted CPU.
    unsafe {
        bf16_convert(x, y);
    }
    true
}
#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn bf16_convert(x: &[f32], y: &mut [u16]) {
    unsafe {
        let mut i = 0;
        while i + 32 <= x.len() {
            let b = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(x.as_ptr().add(i + 16)), _mm512_loadu_ps(x.as_ptr().add(i)));
            _mm512_storeu_si512(y.as_mut_ptr().add(i).cast(), std::mem::transmute::<__m512bh, __m512i>(b));
            i += 32;
        }
        // GGML scalar tail: NaNs quieted, round-to-nearest-even. The vector body
        // has hardware subnormal flushing and is deliberately not replaced by this.
        for i in i..x.len() {
            let b = x[i].to_bits();
            y[i] = if b & 0x7fff_ffff > 0x7f80_0000 {
                ((b >> 16) | 64) as u16
            } else {
                (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
            };
        }
    }
}

// Generic GGML small_dot only. Explicit Original KQ multi-row helpers retain
// their own AVX2 maddubs/madd sequence, independent of compiler VNNI macros.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unsigned_pairs(x: __m256i, y: __m256i) -> Option<__m256> {
    unsafe {
        if V512 {
            Some(unsigned_v512(x, y))
        } else if V256 {
            Some(unsigned_v256(x, y))
        } else {
            None
        }
    }
}
#[target_feature(enable = "avx512vnni,avx512vl,avx2")]
unsafe fn unsigned_v512(x: __m256i, y: __m256i) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), x, y))
}
#[target_feature(enable = "avxvnni,avx2")]
unsafe fn unsigned_v256(x: __m256i, y: __m256i) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, y))
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn signed_pairs(x: __m256i, y: __m256i) -> Option<__m256> {
    unsafe {
        if SIGNED { Some(signed_native(x, y)) } else { unsigned_pairs(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x)) }
    }
}
#[target_feature(enable = "avxvnniint8,avx2")]
unsafe fn signed_native(x: __m256i, y: __m256i) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_dpbssd_epi32(_mm256_setzero_si256(), x, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    // bf16_convert stores 32 u16 per step through a raw pointer: a destination shorter than the source must be refused
    // first (independent of whether this build compiles the AVX512-BF16 branch).
    #[test]
    fn convert_bf16_refuses_a_destination_shorter_than_the_source() {
        let x = [1.0f32; 40];
        let mut y = [0u16; 39];
        // SAFETY: the length assert is the first statement; no vector store happens for a mismatched pair.
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { convert_bf16(&x, &mut y) }));
        assert!(refused.is_err());
        let mut z = [0u16; 40];
        // SAFETY: equal lengths; without the compiled BF16 branch this returns false without touching `z`.
        let _ = unsafe { convert_bf16(&x, &mut z) };
    }
}
