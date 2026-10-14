/* q8_scalar.c - portable Q8_0 kernels: float-to-Q8_0 activation quantizer and Q8_0 x Q8_0 dot.
 * These are the oracles for q8_avx2.c and q8_avxvnni.c.
 *
 * Q8_0 block format and the quantization rule (scale = amax / 127, quant = round(x / scale)) follow
 * ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d). Rounding is to nearest EVEN,
 * as in ggml's x86 SIMD quantizer that llama.cpp builds use; ggml's portable reference rounds ties
 * away from zero, so the two can differ by one on exact .5 ties only. Written for Leleka. */
#include "leleka_cpu.h"
#include "leleka_mx.h"
#include <math.h>

uint16_t leleka_f32_to_f16_scalar(float f) { return leleka_f32_to_f16(f); }

void leleka_quantize_q8_0_scalar(const float *x, uint8_t *y, size_t nb) {
    for (size_t ib = 0; ib < nb; ib++) {
        const float *xb = x + ib * 32;
        uint8_t *yb = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            const float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = leleka_f32_to_f16(d);
        memcpy(yb, &dh, sizeof dh);
        for (int j = 0; j < 32; j++) {
            long q = lrintf(xb[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            yb[2 + j] = (uint8_t)(int8_t)q;
        }
    }
}

static inline int32_t block_isum(const uint8_t *x, const uint8_t *y) {
    const int8_t *a = (const int8_t *)(x + 2);
    const int8_t *b = (const int8_t *)(y + 2);
    int32_t s = 0;
    for (int j = 0; j < 32; j++) s += (int32_t)a[j] * (int32_t)b[j];
    return s;
}

float leleka_dot_q8_0_q8_0_scalar(const uint8_t *x, const uint8_t *y, size_t nb) {
    float sum = 0.0f;
    for (size_t ib = 0; ib < nb; ib++) {
        const uint8_t *xb = x + ib * LELEKA_Q8_0_BLOCK_BYTES;
        const uint8_t *yb = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        const float d = leleka_f16_to_f32(leleka_load_u16(xb)) * leleka_f16_to_f32(leleka_load_u16(yb));
        sum += d * (float)block_isum(xb, yb);
    }
    return sum;
}

void leleka_q8_0_q8_0_isums_scalar(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out) {
    for (size_t ib = 0; ib < nb; ib++) {
        out[ib] = block_isum(x + ib * LELEKA_Q8_0_BLOCK_BYTES, y + ib * LELEKA_Q8_0_BLOCK_BYTES);
    }
}
