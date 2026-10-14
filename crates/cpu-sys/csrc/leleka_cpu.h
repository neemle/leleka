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
 * Vincenzo Fornaro; see NOTICE.colibri and docs/upstream-colibri.md. */
#ifndef LELEKA_CPU_H
#define LELEKA_CPU_H

#include <stddef.h>
#include <stdint.h>

#define LELEKA_CPU_ABI_VERSION 1u
/* 131072 * 128 * 127 = 2,130,706,432 < 2^31 - 1 */
#define LELEKA_CPU_MAX_DOT_LEN 131072u

uint32_t leleka_cpu_abi_version(void);

/* sum w[i] * x[i] */
int32_t leleka_dot_i8i8_scalar(const int8_t *w, const int8_t *x, size_t n);
/* w4 holds n nibbles, element 2k in the low nibble of byte k, 2k+1 in the high
 * nibble; weight value = nibble - 8. (n + 1) / 2 bytes are read. */
int32_t leleka_dot_i4i8_scalar(const uint8_t *w4, const int8_t *x, size_t n);

#if defined(__x86_64__) || defined(_M_X64)
/* Callers must have verified AVX2 support (OS and CPU) before calling. */
int32_t leleka_dot_i8i8_avx2(const int8_t *w, const int8_t *x, size_t n);
int32_t leleka_dot_i4i8_avx2(const uint8_t *w4, const int8_t *x, size_t n);
/* Callers must have verified AVX2 and AVX-VNNI support before calling. */
int32_t leleka_dot_i8i8_avxvnni(const int8_t *w, const int8_t *x, size_t n);
int32_t leleka_dot_i4i8_avxvnni(const uint8_t *w4, const int8_t *x, size_t n);
#endif

#endif
