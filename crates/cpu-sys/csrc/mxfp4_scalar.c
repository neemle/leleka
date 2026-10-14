/* mxfp4_scalar.c - portable reference for MXFP4 x Q8_0. This is the oracle for the SIMD files.
 *
 * Block format and scale rule follow ggml (MIT, llama.cpp commit
 * 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml-common.h and ggml-quants.c); the loop mirrors
 * ggml_vec_dot_mxfp4_q8_0_generic. Written for Leleka; not a copy. */
#include "leleka_cpu.h"
#include "leleka_mx.h"

static inline int32_t block_isum(const uint8_t *x, const uint8_t *y) {
    const uint8_t *qs = x + 1;
    const int8_t *q8 = (const int8_t *)(y + 2);
    int32_t sum = 0;
    for (int j = 0; j < 16; j++) {
        sum += (int32_t)LELEKA_KVALUES_MXFP4[qs[j] & 0x0F] * q8[j] + (int32_t)LELEKA_KVALUES_MXFP4[qs[j] >> 4] * q8[j + 16];
    }
    return sum;
}

float leleka_dot_mxfp4_q8_0_scalar(const uint8_t *x, const uint8_t *y, size_t nb) {
    float sum = 0.0f;
    for (size_t ib = 0; ib < nb; ib++) {
        const uint8_t *xb = x + ib * LELEKA_MXFP4_BLOCK_BYTES;
        const uint8_t *yb = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        const float d = leleka_f16_to_f32(leleka_load_u16(yb)) * leleka_e8m0_half(xb[0]);
        sum += d * (float)block_isum(xb, yb);
    }
    return sum;
}

void leleka_mxfp4_q8_0_isums_scalar(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out) {
    for (size_t ib = 0; ib < nb; ib++) {
        out[ib] = block_isum(x + ib * LELEKA_MXFP4_BLOCK_BYTES, y + ib * LELEKA_Q8_0_BLOCK_BYTES);
    }
}

/* Leleka activation layout ("q8r"): f32 scales converted once when the row is quantized and the int8
 * quants contiguous. Portable reference for the SIMD q8r kernels; same maths as the ggml-layout dot,
 * summed in float one block at a time. */
float leleka_dot_mxfp4_q8r_scalar(const uint8_t *x, const float *ys, const int8_t *yq, size_t nb) {
    float sum = 0.0f;
    for (size_t ib = 0; ib < nb; ib++) {
        const uint8_t *xb = x + ib * LELEKA_MXFP4_BLOCK_BYTES;
        const int8_t *q8 = yq + ib * 32;
        int32_t isum = 0;
        for (int j = 0; j < 16; j++) {
            isum += (int32_t)LELEKA_KVALUES_MXFP4[xb[1 + j] & 0x0F] * q8[j] + (int32_t)LELEKA_KVALUES_MXFP4[xb[1 + j] >> 4] * q8[j + 16];
        }
        sum += (ys[ib] * leleka_e8m0_half(xb[0])) * (float)isum;
    }
    return sum;
}
