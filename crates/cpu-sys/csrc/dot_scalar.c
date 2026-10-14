/* dot_scalar.c - portable reference kernels and the ABI version.
 *
 * The scalar tails and the int4 layout follow Colibri c/idot.h (commit
 * bf2442915d6e3dd4cdfd2eb9c2a3d2aa44a25850, Apache-2.0, copyright 2026
 * Vincenzo Fornaro). Local changes: size_t lengths, one function per ISA,
 * no compile-time ISA selection. This file is the oracle for the SIMD files. */
#include "leleka_cpu.h"

uint32_t leleka_cpu_abi_version(void) { return LELEKA_CPU_ABI_VERSION; }

int32_t leleka_dot_i8i8_scalar(const int8_t *w, const int8_t *x, size_t n) {
    int32_t sum = 0;
    for (size_t i = 0; i < n; i++) sum += (int32_t)w[i] * (int32_t)x[i];
    return sum;
}

int32_t leleka_dot_i4i8_scalar(const uint8_t *w4, const int8_t *x, size_t n) {
    int32_t sum = 0;
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        uint8_t b = w4[i >> 1];
        sum += ((int32_t)(b & 0xF) - 8) * (int32_t)x[i] + ((int32_t)(b >> 4) - 8) * (int32_t)x[i + 1];
    }
    if (i < n) {
        uint8_t b = w4[i >> 1];
        sum += ((int32_t)(b & 0xF) - 8) * (int32_t)x[i];
    }
    return sum;
}
