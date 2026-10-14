/* leleka_mx.h - small helpers shared by the MXFP4 translation units (internal, not part of the ABI).
 *
 * The E8M0 half-scale rule is that of ggml (MIT, ggml-impl.h ggml_e8m0_to_fp32_half, llama.cpp
 * commit 3cf03257f219afbe7334045ff7c6a06ac68c627d); the half-to-float conversion is written here. */
#ifndef LELEKA_MX_H
#define LELEKA_MX_H

#include <stdint.h>
#include <string.h>

static const int8_t LELEKA_KVALUES_MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/* 2^(e - 128): E8M0 scale times one half, as ggml uses it with the doubled kvalues. */
static inline float leleka_e8m0_half(uint8_t e) {
    uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static inline uint16_t leleka_load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

/* IEEE binary16 to binary32, all values (zero, subnormal, normal, infinity, NaN). */
static inline float leleka_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 113; /* 127 - 14 */
            while ((man & 0x400u) == 0) {
                man <<= 1;
                exp--;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

#endif
