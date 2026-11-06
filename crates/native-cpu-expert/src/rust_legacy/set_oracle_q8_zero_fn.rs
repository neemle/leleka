//! Planar Q2 leaves: oracle switch, half conversion, CPU gate, activation quantizers and the row kernels.

#[allow(unused_imports)]
use super::*;

pub fn set_oracle_q8_zero(enabled: bool) {
    ORACLE.store(enabled, Ordering::Relaxed);
}
pub fn oracle_q8_zero_enabled() -> bool {
    ORACLE.load(Ordering::Relaxed)
}
// Original h2f integer conversion, including half subnormals and signed zero.
pub(in super::super) fn half(bytes: &[u8]) -> f32 {
    let h = u16::from_le_bytes([bytes[0], bytes[1]]);
    let sign = (h as u32 >> 15) << 31;
    let mut e = (h as u32 >> 10) & 31;
    let mut m = h as u32 & 1023;
    let bits = if e == 0 {
        if m == 0 {
            sign
        } else {
            e = 113;
            while m & 1024 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 1023) << 13)
        }
    } else if e == 31 {
        sign | 0x7f800000 | (m << 13)
    } else {
        sign | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}
pub(in super::super) fn legacy_supported() -> bool {
    // SAFETY: CPUID is architectural on x86_64; XGETBV is only executed after the OSXSAVE bit (ecx bit 27) was
    // verified.
    unsafe {
        if __cpuid(0).eax < 7 || __cpuid(1).ecx & (1 << 27) == 0 {
            return false;
        }
        let c = __cpuid_count(7, 0);
        _xgetbv(0) & 0xe6 == 0xe6
            && [16, 17, 30, 31].iter().all(|b| c.ebx & (1 << b) != 0)
            && c.ecx & (1 << 11) != 0
            && c.ecx & (1 << 1) != 0
    }
}
impl Default for PlanarActivation {
    fn default() -> Self {
        Self(ActQ::default())
    }
}
/// The input checks both quantizers make first: a whole number of 32-value chunks within H, then the AVX2 gate.
fn admit_input(x: &[f32]) -> Result<()> {
    if x.is_empty() || x.len() > H || x.len() % 32 != 0 {
        return Err(Error::Shape);
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    Ok(())
}
impl PlanarActivation {
    pub fn quantize(&mut self, x: &[f32]) -> Result<()> {
        admit_input(x)?;
        if oracle_q8_zero_enabled() {
            self.quantize_oracle(x);
            return Ok(());
        }
        if !legacy_supported() {
            return Err(Error::Unsupported);
        }
        // SAFETY: legacy_supported() above proved AVX-512 F/DQ/BW/VL (+VNNI/VBMI, XCR0); x.len() <= H, % 32 == 0
        // (asserted by the leaf).
        unsafe {
            super::super::rust_quant::q8_one_avx512(x, &mut self.0);
        }
        Ok(())
    }
    /// The oracle activation: the Q8_0 blocks of `q8_zero`, widened to the planar layout (scale, code sum, product).
    fn quantize_oracle(&mut self, x: &[f32]) {
        let n = x.len() / 32;
        let mut q = [super::super::rust_types::Q8Zero::default(); 80];
        // SAFETY: avx2_ok() by the caller (AVX2+FMA+F16C); x.len() <= H and % 32 == 0 so x.len()/32 <= 80 = q.len().
        unsafe {
            super::super::rust_quant::q8_zero(x, &mut q[..n]);
        }
        self.0.nchunks = n as i32;
        for (k, q) in q[..n].iter().enumerate() {
            self.0.q[k * 32..k * 32 + 32].copy_from_slice(&q.qs);
            let d = half(&q.d.to_le_bytes());
            let s = q.qs.iter().map(|&v| v as i32).sum::<i32>();
            self.0.scale[k] = d;
            self.0.sum[k] = s;
            self.0.hx[k] = d * s as f32;
        }
    }
    pub fn quantize_native(&mut self, x: &[f32]) -> Result<()> {
        admit_input(x)?;
        // SAFETY: avx2_ok() above; the avx512 arm additionally checks dq_ok() before its leaf.
        unsafe {
            if super::super::rust_simd::dispatch().avx512 {
                if !super::super::rust_simd::dq_ok() {
                    return Err(Error::Unsupported);
                }
                super::super::rust_quant::q8_one_avx512(x, &mut self.0);
            } else {
                super::super::rust_quant::q8_one_avx2(x, &mut self.0);
            }
        }
        Ok(())
    }
}
impl Default for PlanarScratch {
    fn default() -> Self {
        Self {
            a2: std::array::from_fn(|_| PlanarActivation::default()),
            ff: [[0.0; FF]; MAX_ROWS],
            single: SingleScratch::default(),
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
pub(super) unsafe fn unpack32(p: *const u8) -> __m256i {
    unsafe {
        let q = _mm256_cvtepu16_epi64(_mm_loadl_epi64(p.cast()));
        _mm256_and_si256(_mm256_multishift_epi64_epi8(_mm256_set1_epi64x(0x0e0c0a0806040200), q), _mm256_set1_epi8(3))
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
pub(super) unsafe fn dot32(p: *const u8, q: *const i8) -> __m256i {
    unsafe { _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack32(p), _mm256_loadu_si256(q.cast())) }
}
// The correction `corr += d*(hx0+hx1)` is ONE fused multiply-add, as in the pinned C++ (expert.cpp row_dot line 242 and
// row_dot_multi line 294, GCC contracts it under -mfma); a separate mul+add rounds twice (STRA-329; the same rule as
// rust_q2.rs, STRA-324).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
pub(super) unsafe fn row256(codes: &[u8], scales: &[u8], a: &[&ActQ], out: &mut [f32]) {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); MAX_ROWS];
        let mut corr = [0.0f32; MAX_ROWS];
        assert!(scales.len() / 2 <= 40 && codes.len() >= scales.len() / 2 * 16 && a.len() <= MAX_ROWS);
        for b in 0..scales.len() / 2 {
            let d = half(&scales[b * 2..]);
            let weights = (unpack32(codes.as_ptr().add(b * 16)), unpack32(codes.as_ptr().add(b * 16 + 8)));
            for t in 0..a.len() {
                (acc[t], corr[t]) = accumulate_block256(acc[t], corr[t], d, weights, a[t], b);
            }
        }
        for t in 0..a.len() {
            out[t] = hsum_original(acc[t]) - corr[t];
        }
    }
}
/// One token advanced by weight block `b` (scale `d`, the two unpacked 32-code halves): the two integer dots scaled
/// into `acc`, and the fused correction chain `corr`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
#[inline]
unsafe fn accumulate_block256(
    acc: __m256,
    corr: f32,
    d: f32,
    weights: (__m256i, __m256i),
    x: &ActQ,
    b: usize,
) -> (__m256, f32) {
    // SAFETY: row256 asserted nb <= 40, so b < 40 and both 32-byte loads stay inside the 2560 of `x.q`.
    unsafe {
        let q = x.q.as_ptr().add(b * 64);
        let sl =
            _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), weights.0, _mm256_loadu_si256(q.cast())));
        let sh = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(
            _mm256_setzero_si256(),
            weights.1,
            _mm256_loadu_si256(q.add(32).cast()),
        ));
        let acc = _mm256_fmadd_ps(_mm256_set1_ps(d * x.scale[b * 2]), sl, acc);
        let acc = _mm256_fmadd_ps(_mm256_set1_ps(d * x.scale[b * 2 + 1]), sh, acc);
        (acc, d.mul_add(x.hx[b * 2] + x.hx[b * 2 + 1], corr))
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
pub(super) unsafe fn row512(codes: &[u8], scales: &[u8], a: &[&ActQ], out: &mut [f32]) {
    unsafe {
        let mut acc = [_mm512_setzero_ps(); MAX_ROWS];
        let mut corr = [_mm512_setzero_ps(); MAX_ROWS];
        let nb = scales.len() / 2;
        assert!(nb <= 40 && codes.len() >= nb * 16 && a.len() <= MAX_ROWS);
        for b0 in (0..nb).step_by(8) {
            let n = (nb - b0).min(8);
            let (mask, dd) = group_scales512(scales, b0, n);
            let mut p = [_mm512_setzero_ps(); MAX_ROWS];
            for t in 0..a.len() {
                (p[t], corr[t]) = token_scales512(dd, mask, a[t], b0, corr[t]);
            }
            for i in 0..n {
                let (q, idx) = (weights512(codes, b0 + i), block_index512(i));
                for t in 0..a.len() {
                    acc[t] = accumulate_block512(acc[t], idx, p[t], q, a[t], b0 + i);
                }
            }
        }
        for t in 0..a.len() {
            out[t] = _mm512_reduce_add_ps(acc[t]) - _mm512_reduce_add_ps(corr[t]);
        }
    }
}
/// The FP16 weight scales of the `n` blocks from `b0` (at most 8), each in its two lanes, and the 16-lane mask.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
#[inline]
unsafe fn group_scales512(scales: &[u8], b0: usize, n: usize) -> (u16, __m512) {
    // SAFETY: row512 asserted nb <= 40; the masked load reads only the n scales (2 bytes each) from block b0.
    unsafe {
        let m8 = if n == 8 { 255 } else { (1u16 << n) - 1 } as u8;
        let m16 = if n == 8 { 65535 } else { (1u32 << (2 * n)) - 1 } as u16;
        let dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        let hs = _mm_maskz_loadu_epi16(m8, scales.as_ptr().add(b0 * 2).cast());
        let ds = _mm512_castps256_ps512(_mm256_cvtph_ps(hs));
        (m16, _mm512_maskz_mov_ps(m16, _mm512_permutexvar_ps(dup, ds)))
    }
}
/// The per-token weight-scale products of one group (`dd * x.scale`) and the updated correction (`dd * x.hx`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
#[inline]
unsafe fn token_scales512(dd: __m512, mask: u16, x: &ActQ, b0: usize, corr: __m512) -> (__m512, __m512) {
    // SAFETY: masked loads read only the 2 * n scale/hx entries from 2 * b0 named by the mask, inside the 80 entries.
    unsafe {
        let p = _mm512_mul_ps(dd, _mm512_maskz_loadu_ps(mask, x.scale.as_ptr().add(b0 * 2)));
        (p, _mm512_fmadd_ps(dd, _mm512_maskz_loadu_ps(mask, x.hx.as_ptr().add(b0 * 2)), corr))
    }
}
/// The 64 two-bit codes of block `b` as bytes 0..=3.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
#[inline]
unsafe fn weights512(codes: &[u8], b: usize) -> __m512i {
    // SAFETY: row512 asserted codes.len() >= nb * 16, so the 16-byte load of block b < nb is inside `codes`.
    unsafe {
        let q = _mm512_cvtepu16_epi64(_mm_loadu_si128(codes.as_ptr().add(b * 16).cast()));
        _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0e0c0a0806040200), q), _mm512_set1_epi8(3))
    }
}
/// The lane selector that picks the two scale lanes of the `i`-th block of a group.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
#[inline]
unsafe fn block_index512(i: usize) -> __m512i {
    let base = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    _mm512_add_epi32(base, _mm512_set1_epi32((2 * i) as i32))
}
/// One token's accumulator advanced by block `b`: `acc + p[idx] * float(dot(codes, x.q[b*64..]))`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
#[inline]
unsafe fn accumulate_block512(acc: __m512, idx: __m512i, p: __m512, q: __m512i, x: &ActQ, b: usize) -> __m512 {
    // SAFETY: row512 asserted nb <= 40, so b < 40 and the 64-byte load stays inside the 2560 of `x.q`.
    unsafe {
        let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, _mm512_loadu_si512(x.q.as_ptr().add(b * 64).cast()));
        _mm512_fmadd_ps(_mm512_permutexvar_ps(idx, p), _mm512_cvtepi32_ps(dot), acc)
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
pub(super) unsafe fn row_oracle(codes: &[u8], scales: &[u8], a: &ActQ) -> f32 {
    unsafe {
        assert!(scales.len() / 2 <= 40 && codes.len() >= scales.len() / 2 * 16);
        let mut result = 0.0;
        for b in 0..scales.len() / 2 {
            let mut block = 0.0;
            for h in 0..2 {
                let chunk = b * 2 + h;
                let x = dot32(codes.as_ptr().add(b * 16 + h * 8), a.q.as_ptr().add(chunk * 32));
                let v = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
                let v = _mm_hadd_epi32(v, v);
                let dot = _mm_cvtsi128_si32(_mm_hadd_epi32(v, v)) - a.sum[chunk];
                block += a.scale[chunk] * dot as f32;
            }
            result += half(&scales[b * 2..]) * block;
        }
        result
    }
}
pub(super) fn row(codes: &[u8], scales: &[u8], a: &[&ActQ], out: &mut [f32], oracle: bool) {
    // SAFETY: private; every caller (gate_row, up_row, down_row of gate_up_rows, down_rows, expert_quantized,
    // whole_single, gate_each, down_each) first passed legacy_supported() -- directly or via ExpertPool::run, run_split
    // and run_split_multi -- and hands 640 B/80 B (gate/up) or 160 B/20 B (down) code/scale slices, i.e. nb <= 40
    // (asserted in the leaves).
    unsafe {
        if oracle {
            for t in 0..a.len() {
                out[t] = row_oracle(codes, scales, a[t]);
            }
        } else {
            static ZMM: OnceLock<bool> = OnceLock::new();
            if *ZMM.get_or_init(|| std::env::var_os("STRATA_CPU_YMM").is_none()) {
                row512(codes, scales, a, out);
            } else {
                row256(codes, scales, a, out);
            }
        }
    }
}
