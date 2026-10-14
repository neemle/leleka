/* ggml_oracle.c - test-only access to the pinned ggml reference code (MIT, llama.cpp commit
 * 3cf03257f219afbe7334045ff7c6a06ac68c627d, vendored under control-plane/third_party/ggml).
 * Compiled only with the `ggml-oracle` cargo feature; never part of a runtime build. Buffers are
 * passed as bytes and copied to aligned scratch by the Rust side. */
#include "ggml-quants.h"
#include "ggml.h"

#include <stdint.h>
#include <stdlib.h>

/* ggml-quants.c calls four functions that live in ggml.c, which is not part of this oracle. The
 * stubs below cover exactly the two block types the oracle is used for; any other type aborts, so
 * a wrong use is loud instead of silently wrong. */
void ggml_abort(const char *file, int line, const char *fmt, ...) {
    (void)file;
    (void)line;
    (void)fmt;
    abort();
}

size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP4: return sizeof(block_mxfp4);
        case GGML_TYPE_Q8_0: return sizeof(block_q8_0);
        default: abort();
    }
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    return ggml_type_size(type) * (size_t)(ne / 32);
}

const char *ggml_type_name(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP4: return "mxfp4";
        case GGML_TYPE_Q8_0: return "q8_0";
        default: return "unsupported-in-oracle";
    }
}

uint32_t leleka_oracle_mxfp4_block_bytes(void) { return (uint32_t)sizeof(block_mxfp4); }
uint32_t leleka_oracle_q8_0_block_bytes(void) { return (uint32_t)sizeof(block_q8_0); }

void leleka_oracle_dequantize_mxfp4(const void *blocks, float *out, int64_t k) {
    dequantize_row_mxfp4((const block_mxfp4 *)blocks, out, k);
}

void leleka_oracle_quantize_mxfp4(const float *x, void *blocks, int64_t k) {
    quantize_row_mxfp4_ref(x, (block_mxfp4 *)blocks, k);
}

void leleka_oracle_dequantize_q8_0(const void *blocks, float *out, int64_t k) {
    dequantize_row_q8_0((const block_q8_0 *)blocks, out, k);
}

void leleka_oracle_quantize_q8_0(const float *x, void *blocks, int64_t k) {
    quantize_row_q8_0_ref(x, (block_q8_0 *)blocks, k);
}
