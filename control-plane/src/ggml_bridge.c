// Offline GGUF-to-F32 conversion through the pinned ggml CPU oracle.
// The source and destination are complete blocks and are 16-byte aligned by
// the Rust caller. No Python or dynamically loaded ggml library is involved.
#include "ggml-quants.h"
#include "ggml.h"

#include <stdint.h>

uint32_t strata_ggml_block_bytes(uint32_t kind) {
    switch (kind) {
        case GGML_TYPE_Q4_0: return sizeof(block_q4_0);
        case GGML_TYPE_Q4_1: return sizeof(block_q4_1);
        case GGML_TYPE_Q5_0: return sizeof(block_q5_0);
        case GGML_TYPE_Q5_1: return sizeof(block_q5_1);
        case GGML_TYPE_Q8_0: return sizeof(block_q8_0);
        case GGML_TYPE_Q2_K: return sizeof(block_q2_K);
        case GGML_TYPE_Q3_K: return sizeof(block_q3_K);
        case GGML_TYPE_Q4_K: return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K: return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K: return sizeof(block_q6_K);
        case GGML_TYPE_Q8_K: return sizeof(block_q8_K);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_XS: return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGML_TYPE_IQ1_S: return sizeof(block_iq1_s);
        case GGML_TYPE_IQ4_NL: return sizeof(block_iq4_nl);
        case GGML_TYPE_IQ3_S: return sizeof(block_iq3_s);
        case GGML_TYPE_IQ2_S: return sizeof(block_iq2_s);
        case GGML_TYPE_IQ4_XS: return sizeof(block_iq4_xs);
        case GGML_TYPE_IQ1_M: return sizeof(block_iq1_m);
        case GGML_TYPE_MXFP4: return sizeof(block_mxfp4);
        case GGML_TYPE_NVFP4: return sizeof(block_nvfp4);
        case GGML_TYPE_Q2_0: return sizeof(block_q2_0);
        default: return 0;
    }
}

int strata_ggml_dequantize(uint32_t kind, const uint8_t * source, float * destination, int64_t elements) {
    if (!source || !destination || elements <= 0) return -1;
    switch (kind) {
        case GGML_TYPE_Q4_0: dequantize_row_q4_0((const block_q4_0 *) source, destination, elements); return 0;
        case GGML_TYPE_Q4_1: dequantize_row_q4_1((const block_q4_1 *) source, destination, elements); return 0;
        case GGML_TYPE_Q5_0: dequantize_row_q5_0((const block_q5_0 *) source, destination, elements); return 0;
        case GGML_TYPE_Q5_1: dequantize_row_q5_1((const block_q5_1 *) source, destination, elements); return 0;
        case GGML_TYPE_Q8_0: dequantize_row_q8_0((const block_q8_0 *) source, destination, elements); return 0;
        case GGML_TYPE_Q2_K: dequantize_row_q2_K((const block_q2_K *) source, destination, elements); return 0;
        case GGML_TYPE_Q3_K: dequantize_row_q3_K((const block_q3_K *) source, destination, elements); return 0;
        case GGML_TYPE_Q4_K: dequantize_row_q4_K((const block_q4_K *) source, destination, elements); return 0;
        case GGML_TYPE_Q5_K: dequantize_row_q5_K((const block_q5_K *) source, destination, elements); return 0;
        case GGML_TYPE_Q6_K: dequantize_row_q6_K((const block_q6_K *) source, destination, elements); return 0;
        case GGML_TYPE_Q8_K: dequantize_row_q8_K((const block_q8_K *) source, destination, elements); return 0;
        case GGML_TYPE_IQ2_XXS: dequantize_row_iq2_xxs((const block_iq2_xxs *) source, destination, elements); return 0;
        case GGML_TYPE_IQ2_XS: dequantize_row_iq2_xs((const block_iq2_xs *) source, destination, elements); return 0;
        case GGML_TYPE_IQ3_XXS: dequantize_row_iq3_xxs((const block_iq3_xxs *) source, destination, elements); return 0;
        case GGML_TYPE_IQ1_S: dequantize_row_iq1_s((const block_iq1_s *) source, destination, elements); return 0;
        case GGML_TYPE_IQ4_NL: dequantize_row_iq4_nl((const block_iq4_nl *) source, destination, elements); return 0;
        case GGML_TYPE_IQ3_S: dequantize_row_iq3_s((const block_iq3_s *) source, destination, elements); return 0;
        case GGML_TYPE_IQ2_S: dequantize_row_iq2_s((const block_iq2_s *) source, destination, elements); return 0;
        case GGML_TYPE_IQ4_XS: dequantize_row_iq4_xs((const block_iq4_xs *) source, destination, elements); return 0;
        case GGML_TYPE_IQ1_M: dequantize_row_iq1_m((const block_iq1_m *) source, destination, elements); return 0;
        case GGML_TYPE_MXFP4: dequantize_row_mxfp4((const block_mxfp4 *) source, destination, elements); return 0;
        case GGML_TYPE_NVFP4: dequantize_row_nvfp4((const block_nvfp4 *) source, destination, elements); return 0;
        case GGML_TYPE_Q2_0: dequantize_row_q2_0((const block_q2_0 *) source, destination, elements); return 0;
        default: return -2;
    }
}

#ifdef _MSC_VER
// MSVC's linker resolves every reference inside the ggml-quants objects, where the GNU toolchains discard the unreferenced
// functions (--gc-sections) before they are resolved. These four ggml.c symbols are referenced only by the quantizers and
// the row validator, which this bridge never calls; they are stubs, not part of any measured path.
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "ggml_abort %s:%d: ", file, line);
    vfprintf(stderr, fmt, args);
    fputc('\n', stderr);
    va_end(args);
    abort();
}
size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    (void) type; (void) ne;
    ggml_abort(__FILE__, __LINE__, "ggml_row_size is not available in the bridge");
    return 0;
}
const char * ggml_type_name(enum ggml_type type) { (void) type; return "ggml-type"; }
size_t ggml_type_size(enum ggml_type type) { return strata_ggml_block_bytes((uint32_t) type); }
#endif
