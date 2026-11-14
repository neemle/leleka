//! x86 instruction leaves: copied arithmetic trees, no portable numerical fallback.
use std::arch::x86_64::*;
use std::sync::OnceLock;
// SAFETY CONTRACT of every `#[target_feature]` leaf in this crate (rust_simd/quant/iq/q2/kq/k_blocks/ggml*/legacy):
// a call requires the matching CPU gate to have succeeded first: avx2_ok() (AVX2+FMA+F16C+AVX+OSXSAVE+XCR0 and the
// compiled GGML branch) for `avx2,fma,f16c` leaves; avx512_ok() && dq_ok() (or legacy_supported()) additionally for
// `avx512*` leaves. Every entry point checks its gate before reaching a leaf (NativePool::new, ExpertPool::new,
// PlanarActivation::*, rust_native_general::*_rows, Activation::{quantize,dot}). Slice extents are either asserted in
// the leaf or established by the safe caller; each leaf's header states the bound it relies on.
#[cfg_attr(not(windows), link(name = "m"))]
unsafe extern "C" {
    fn expf(x: f32) -> f32;
}
pub(super) fn silu(g: f32, u: f32) -> f32 {
    // SAFETY: libc expf is the exact float overload used by Original std::exp.
    (g / (1.0 + unsafe { expf(-g) })) * u
}
pub(super) fn atoi(value: &str) -> i32 {
    let b = value.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut sign = 1i32;
    if i < b.len() {
        if b[i] == b'-' {
            sign = -1;
            i += 1;
        } else if b[i] == b'+' {
            i += 1;
        }
    }
    let mut v = 0i32;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v.wrapping_mul(10).wrapping_add((b[i] - b'0') as i32);
        i += 1;
    }
    v.wrapping_mul(sign)
}
#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    pub iq512: bool,
    pub iq256: bool,
    pub iq4nl: bool,
    pub mt_min: i32,
    pub gather: bool,
    pub prefetch: i32,
    pub avx512: bool,
}
pub(super) fn dispatch() -> &'static Dispatch {
    static D: OnceLock<Dispatch> = OnceLock::new();
    D.get_or_init(|| {
        let avx512 = avx512_ok();
        Dispatch {
            iq512: avx512 && crate::settings::var_os("STRATA_NO_IQ512").is_none(),
            iq256: crate::settings::var_os("STRATA_NO_IQ256").is_none(),
            iq4nl: crate::settings::var_os("STRATA_NO_IQ4NL").is_none(),
            mt_min: crate::settings::var("STRATA_IQ_MT_MIN").map(|s| atoi(&s)).unwrap_or(2),
            gather: crate::settings::var_os("STRATA_IQ_GATHER").is_some(),
            prefetch: crate::settings::var("STRATA_IQ_PREFETCH").map(|s| atoi(&s)).unwrap_or(2048),
            avx512,
        }
    })
}
pub(super) fn avx2_ok() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(probe_avx2) && super::rust_ggml_native::compiled_admitted()
}
fn probe_avx2() -> bool {
    // SAFETY: CPUID always available on x86_64; XGETBV only after OSXSAVE.
    unsafe {
        if __cpuid(0).eax < 7 {
            return false;
        }
        let c = __cpuid(1).ecx;
        if [12, 27, 28, 29].iter().any(|b| c & (1 << b) == 0) {
            return false;
        }
        _xgetbv(0) & 6 == 6 && __cpuid_count(7, 0).ebx & (1 << 5) != 0
    }
}
pub(super) fn avx512_ok() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(probe_avx512)
}
fn probe_avx512() -> bool {
    if crate::settings::var("STRATA_FORCE_AVX2").is_ok_and(|v| v.as_bytes().first() == Some(&b'1')) {
        return false;
    }
    // SAFETY: same Original CPUID/OSXSAVE/XCR0 gate, plus wrapper's DQ refusal.
    unsafe {
        if __cpuid(0).eax < 7 || __cpuid(1).ecx & (1 << 27) == 0 {
            return false;
        }
        if _xgetbv(0) & 0xe6 != 0xe6 {
            return false;
        }
        let c = __cpuid_count(7, 0);
        [16, 30, 31].iter().all(|b| c.ebx & (1 << b) != 0) && c.ecx & (1 << 11) != 0 && c.ecx & (1 << 1) != 0
    }
}
pub(super) fn dq_ok() -> bool {
    /* SAFETY: CPUID exists on x86_64; callers query it only after avx2_ok()/avx512_ok() confirmed max leaf >= 7. */
    unsafe { __cpuid_count(7, 0).ebx & (1 << 17) != 0 }
}
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn half(h: u16) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) }
}
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn to_half(x: f32) -> u16 {
    unsafe { _mm_cvtsi128_si32(_mm_cvtps_ph::<0>(_mm_set_ss(x))) as u16 }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn hsum_original(v: __m256) -> f32 {
    unsafe {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        _mm_cvtss_f32(_mm_hadd_ps(_mm_hadd_ps(s, s), s))
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn hsum_ggml(v: __m256) -> f32 {
    unsafe {
        let s = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn signs32(m: u32) -> __m256i {
    unsafe {
        let bm = _mm_set1_epi32(m as i32);
        let lo = _mm_shuffle_epi8(bm, _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1));
        let hi = _mm_shuffle_epi8(bm, _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
        let bits = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
        let sel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16,
            32, 64, -128,
        );
        _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel), _mm256_set1_epi8(1))
    }
}
#[target_feature(enable = "avx2")]
/// # Safety
/// Only the target feature: PREFETCH never faults and reads nothing, so `p` may be any address (wrapping_add, no
/// deref).
pub(super) unsafe fn prefetch(p: *const u8) {
    let n = dispatch().prefetch;
    if n > 0 {
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(n as usize).cast());
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(n as usize + 64).cast());
        }
    }
}
