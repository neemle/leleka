/* leleka_cpu.h - narrow, versioned C ABI of the Leleka CPU runtime's kernels.
 *
 * Rules: plain C types only, no allocation, no retained pointers, no global
 * state. Every function reads only the n elements it is told about. Callers
 * (the Rust wrapper in this crate) check lengths and CPU support first.
 *
 * Kernel contract (all dot kernels):
 *   w  weights, int8 in [-128, 127] (or packed int4 nibbles, value = nibble - 8)
 *   x  activations, int8 in [-127, 127]; -128 is OUT of contract (see below)
 *   n  element count, at most LELEKA_CPU_MAX_DOT_LEN so int32 cannot overflow
 *   result: exact int32 sum of w[i] * x[i]
 *
 * Why -128 is out of contract: the AVX2 and AVX-VNNI paths compute
 * |w| * sign(x, w) with unsigned-by-signed instructions; sign(-128, negative)
 * wraps to -128 instead of +128, so those paths differ from the scalar sum.
 * The scalar path accepts every int8 value. Activation quantizers that scale
 * by amax/127 never produce -128.
 *
 * Derived in part from Colibri c/idot.h (commit
 * bf2442915d6e3dd4cdfd2eb9c2a3d2aa44a25850), Apache-2.0, copyright 2026
 * Vincenzo Fornaro; see NOTICE.colibri and spec node upstream-colibri.md. */
#ifndef LELEKA_CPU_H
#define LELEKA_CPU_H

#include <stddef.h>
#include <stdint.h>

#define LELEKA_CPU_ABI_VERSION 2u

/* Block formats follow ggml byte for byte so GGUF tensors are read in place:
 *   MXFP4 block (17 bytes): uint8 e (E8M0 scale), uint8 qs[16]; element j is the low nibble of
 *     qs[j], element j + 16 is the high nibble; value = kvalues[nibble] * 2^(e - 128); kvalues =
 *     {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12} (twice the E2M1 value, hence the halved scale).
 *   Q8_0 block (34 bytes): uint16 d (IEEE half scale, little endian), int8 qs[32].
 * Block counts are in blocks of 32 elements. Pointers need no alignment. */
#define LELEKA_MXFP4_BLOCK_BYTES 17u
#define LELEKA_Q8_0_BLOCK_BYTES 34u
#define LELEKA_BLOCK_ELEMS 32u
/* 131072 * 128 * 127 = 2,130,706,432 < 2^31 - 1 */
#define LELEKA_CPU_MAX_DOT_LEN 131072u

uint32_t leleka_cpu_abi_version(void);

/* sum w[i] * x[i] */
int32_t leleka_dot_i8i8_scalar(const int8_t *w, const int8_t *x, size_t n);
/* w4 holds n nibbles, element 2k in the low nibble of byte k, 2k+1 in the high
 * nibble; weight value = nibble - 8. (n + 1) / 2 bytes are read. */
int32_t leleka_dot_i4i8_scalar(const uint8_t *w4, const int8_t *x, size_t n);

/* MXFP4 weights times Q8_0 activations over nb blocks. The per-block integer sum is exact; blocks
 * are combined in float as sum += (d_y * d_x) * (float)isum, so levels differ only by float
 * summation order. Activation values must be in [-127, 127] (Q8_0 quantizers never produce -128),
 * and the Q8_0 scale must be a finite half (infinite or NaN scales are garbage input; the result
 * for them is unspecified). */
float leleka_dot_mxfp4_q8_0_scalar(const uint8_t *x, const uint8_t *y, size_t nb);
float leleka_dot_mxfp4_q8r_scalar(const uint8_t *x, const float *ys, const int8_t *yq, size_t nb);
/* The exact per-block integer sums that the dot above scales and adds; used to test exactness. */
void leleka_mxfp4_q8_0_isums_scalar(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out);

/* Q8_0 activations: quantize nb blocks of 32 floats (scale = amax / 127 stored as a half, quants
 * rounded to nearest even and clamped to [-127, 127]); non-finite input is unspecified. */
void leleka_quantize_q8_0_scalar(const float *x, uint8_t *y, size_t nb);
/* Q8_0 weights times Q8_0 activations, with exact per-block integer sums as for MXFP4. */
float leleka_dot_q8_0_q8_0_scalar(const uint8_t *x, const uint8_t *y, size_t nb);
void leleka_q8_0_q8_0_isums_scalar(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out);
/* Float to IEEE half, nearest even (exposed to test the conversion). */
uint16_t leleka_f32_to_f16_scalar(float f);

#if defined(__x86_64__) || defined(_M_X64)
/* AVX2 level = AVX2 + FMA + F16C. Callers must have verified all three. */
float leleka_dot_mxfp4_q8_0_avx2(const uint8_t *x, const uint8_t *y, size_t nb);
/* EXPERIMENTAL activation layout "q8r": f32 scales ys[nb] (already converted from the half scales)
 * and contiguous int8 quants yq[nb * 32]. Same maths as the ggml-layout kernel above. */
float leleka_dot_mxfp4_q8r_avx2(const uint8_t *x, const float *ys, const int8_t *yq, size_t nb);
float leleka_dot_mxfp4_q8r4_avx2(const uint8_t *x, const float *ys, const int8_t *yq, size_t nb);
/* Portable reference for the q8r layout, and the AVX-VNNI four-accumulator kernel (bit-identical to
 * the AVX2 q8r4 kernel). */
float leleka_dot_mxfp4_q8r4_avxvnni(const uint8_t *x, const float *ys, const int8_t *yq, size_t nb);
void leleka_mxfp4_q8_0_isums_avx2(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out);
void leleka_quantize_q8_0_avx2(const float *x, uint8_t *y, size_t nb);
float leleka_dot_q8_0_q8_0_avx2(const uint8_t *x, const uint8_t *y, size_t nb);
void leleka_q8_0_q8_0_isums_avx2(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out);
uint16_t leleka_f32_to_f16_f16c(float f);
/* Callers must have verified AVX2, FMA, F16C and AVX-VNNI. */
float leleka_dot_mxfp4_q8_0_avxvnni(const uint8_t *x, const uint8_t *y, size_t nb);
void leleka_mxfp4_q8_0_isums_avxvnni(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out);
float leleka_dot_q8_0_q8_0_avxvnni(const uint8_t *x, const uint8_t *y, size_t nb);
void leleka_q8_0_q8_0_isums_avxvnni(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out);
#endif

#if defined(__x86_64__) || defined(_M_X64)
/* Callers must have verified AVX2 support (OS and CPU) before calling. */
int32_t leleka_dot_i8i8_avx2(const int8_t *w, const int8_t *x, size_t n);
int32_t leleka_dot_i4i8_avx2(const uint8_t *w4, const int8_t *x, size_t n);
/* Callers must have verified AVX2 and AVX-VNNI support before calling. */
int32_t leleka_dot_i8i8_avxvnni(const int8_t *w, const int8_t *x, size_t n);
int32_t leleka_dot_i4i8_avxvnni(const uint8_t *w4, const int8_t *x, size_t n);
#endif

#endif
