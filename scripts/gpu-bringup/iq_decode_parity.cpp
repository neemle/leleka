// CPU check of the CUDA i-quant decoders against ggml's reference unquantization.  No GPU is used.
//
// `kernel_decoders.inc` is cut out of crates/cuda-driver/src/mtp_original_full_head_iq.cu by iq_decode_parity.py: the
// dot products, Fmt, row_dot, Split, row_dot_multi and the dequantizers, compiled here as host code.  The reference is
// dequantize_row_* of libggml-base (the pinned llama.cpp), which shares no code with that file.
//
// Predictions, fixed before the first run:
//   dequantizers              equal ggml bit for bit;
//   IQ3_S, IQ1_M dot          equals the reference up to float rounding (1e-5 of the sum of |w*x|);
//   IQ2_XXS/XS/S, IQ3_XXS dot may also differ by the kernels' integer division: under 1.25 * |d_w * d_x| per
//                             32-value decoder call;
//   row_dot_multi (Split)     equals row_dot (Fmt) bit for bit;
//   negative control          a weight byte changed on the kernel side only must be reported.
#include <cuda_fp16.h>
#include <vector_functions.h>
#include <vector_types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// the device intrinsics the decoders use, from their PTX definitions
static inline int __popc(unsigned v) { return __builtin_popcount(v); }
static inline unsigned byte_of(uint64_t v, int i) { return (unsigned) (v >> (8 * i)) & 0xFF; }
static inline unsigned __byte_perm(unsigned a, unsigned b, unsigned sel) {
    const uint64_t ab = (uint64_t) a | ((uint64_t) b << 32);
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned s = (sel >> (4 * i)) & 0xF;
        const unsigned picked = byte_of(ab, s & 7);
        r |= ((s & 8) ? ((picked & 0x80) ? 0xFFu : 0u) : picked) << (8 * i);
    }
    return r;
}
static inline unsigned __vcmpne4(unsigned a, unsigned b) {
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (byte_of(a, i) != byte_of(b, i) ? 0xFFu : 0u) << (8 * i);
    return r;
}
static inline unsigned __vsub4(unsigned a, unsigned b) {
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= ((byte_of(a, i) - byte_of(b, i)) & 0xFF) << (8 * i);
    return r;
}
static inline int __dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; ++i) c += (int8_t) byte_of((unsigned) a, i) * (int8_t) byte_of((unsigned) b, i);
    return c;
}
// a "warp" of one lane: the caller sums row_dot over the 32 lanes itself
static inline float __shfl_xor_sync(unsigned, float, int) { return 0.0f; }
// declared for text that is compiled but not checked here (the BF16 dequantizer, the spin pause of dp4a.hpp)
static inline float __uint_as_float(uint32_t v) {
    float f;
    std::memcpy(&f, &v, sizeof f);
    return f;
}
static inline void __nanosleep(unsigned) {}

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "strata/kernels/dp4a.hpp"
#include "kernel_decoders.inc"

extern "C" {
typedef void (*reference_fn)(const void*, float*, int64_t);
void dequantize_row_iq1_m(const void*, float*, int64_t);
void dequantize_row_iq2_xxs(const void*, float*, int64_t);
void dequantize_row_iq2_xs(const void*, float*, int64_t);
void dequantize_row_iq2_s(const void*, float*, int64_t);
void dequantize_row_iq3_xxs(const void*, float*, int64_t);
void dequantize_row_iq3_s(const void*, float*, int64_t);
size_t ggml_quantize_chunk(int type, const float* src, void* dst, int64_t start, int64_t nrows, int64_t n_per_row,
                           const float* imatrix);
}

namespace {
using namespace strata::kernels;

struct Format {
    int type;
    const char* name;
    size_t block_bytes;
    double units;   // allowed integer-division error per decoder call, in |d_w * d_x|
    reference_fn reference;
};

struct Report {
    int rows = 0, dot_bad = 0, split_bad = 0, dequant_bad = 0;
    double worst = 0.0;   // largest |error| / allowance
};

std::mt19937 rng(409);

uint16_t finite_half() {
    std::uniform_real_distribution<float> scale(0.001f, 0.05f);
    return __half_as_ushort(__float2half(scale(rng)));
}

// random bytes in every bit field, with the block scale forced finite
std::vector<uint8_t> random_blocks(const Format& f, int nb) {
    std::vector<uint8_t> data(f.block_bytes * nb);
    for (auto& byte : data) byte = (uint8_t) rng();
    for (int b = 0; b < nb; ++b) {
        uint8_t* block = data.data() + b * f.block_bytes;
        if (f.type != 29) {
            const uint16_t d = finite_half();
            std::memcpy(block, &d, 2);
            continue;
        }
        // IQ1_M keeps its fp16 scale in the top nibbles of the four scale words: bound the exponent nibble
        block_iq1_m* iq1 = (block_iq1_m*) block;
        uint16_t* words = (uint16_t*) iq1->scales;
        words[3] = (uint16_t) ((words[3] & 0x0FFF) | 0x3000);
    }
    return data;
}

// blocks made by ggml's own quantizer from Gaussian weights
std::vector<uint8_t> quantized_blocks(const Format& f, int nb) {
    std::normal_distribution<float> weight(0.0f, 0.02f);
    std::vector<float> src((size_t) nb * 256), importance((size_t) nb * 256, 1.0f);
    for (auto& v : src) v = weight(rng);
    std::vector<uint8_t> data(f.block_bytes * nb);
    ggml_quantize_chunk(f.type, src.data(), data.data(), 0, 1, (int64_t) nb * 256, importance.data());
    return data;
}

std::vector<block_q8_1> activation(int blocks) {
    std::uniform_int_distribution<int> value(-127, 127);
    std::uniform_real_distribution<float> scale(0.001f, 0.1f);
    std::vector<block_q8_1> x(blocks);
    for (auto& b : x) {
        int sum = 0;
        for (auto& q : b.qs) sum += (q = (int8_t) value(rng));
        const float d = scale(rng);
        b.ds = make_half2(__float2half(d), __float2half(d * sum));
    }
    return x;
}

template<int TY> float kernel_dot(const uint8_t* row, const block_q8_1* x, int nb) {
    float sum = 0.0f;
    for (int lane = 0; lane < 32; ++lane) sum += row_dot<TY>(row, x, nb, lane);
    return sum;
}

// every lane of row_dot_multi, with n of 4 columns live, against the same lane of row_dot
template<int TY> int split_mismatches(const uint8_t* row, const std::vector<block_q8_1>& x, int nb, int n) {
    const int width = (int) x.size() / 4;
    int bad = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int off[4] = {0, width, 2 * width, 3 * width};
        float multi[4];
        row_dot_multi<TY, 4>(row, x.data(), off, n, nb, lane, multi);
        for (int c = 0; c < n; ++c) {
            const float one = row_dot<TY>(row, x.data() + off[c], nb, lane);
            bad += std::memcmp(&one, &multi[c], sizeof(float)) != 0;
        }
    }
    return bad;
}

// dot of the reference weights with one activation column, and the error the prediction allows
void reference_dot(const Format& f, const uint8_t* row, const std::vector<float>& w, const block_q8_1* x,
                   double& value, double& allowed) {
    value = 0.0;
    allowed = 0.0;
    double magnitude = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
        const block_q8_1& block = x[i / 32];
        const double term = (double) w[i] * (double) __low2float(block.ds) * block.qs[i % 32];
        value += term;
        magnitude += std::fabs(term);
    }
    for (size_t i = 0; f.units > 0 && i < w.size(); i += 32) {
        uint16_t bits;
        std::memcpy(&bits, row + (i / 256) * f.block_bytes, 2);
        const float d_w = __half2float(__ushort_as_half(bits));
        allowed += f.units * std::fabs((double) d_w * (double) __low2float(x[i / 32].ds));
    }
    allowed += 1e-5 * magnitude;
}

int dequantizer_mismatches(const Format& f, const uint8_t* row, const std::vector<float>& reference) {
    std::vector<float> mine(reference.size());
    for (size_t block = 0; block < reference.size() / 256; ++block)
        for (int tid = 0; tid < 32; ++tid)   // 8 values a thread, 256 a block
            dq_dispatch<float>(f.type, row, (int64_t) block, mine.data() + block * 256, tid);
    int bad = 0;
    for (size_t i = 0; i < mine.size(); ++i) bad += !(mine[i] == reference[i]);
    return bad;
}

// one weight row of nb blocks; `fed` is what the kernel code reads, `row` what the reference reads
template<int TY> void check_row(const Format& f, const std::vector<uint8_t>& row, const std::vector<uint8_t>& fed,
                                int nb, Report& out) {
    std::vector<float> w((size_t) nb * 256);
    f.reference(row.data(), w.data(), (int64_t) w.size());
    const std::vector<block_q8_1> x = activation(4 * nb * 8);
    for (int c = 0; c < 4; ++c) {
        const block_q8_1* column = x.data() + c * nb * 8;
        double value, allowed;
        reference_dot(f, row.data(), w, column, value, allowed);
        const double error = std::fabs((double) kernel_dot<TY>(fed.data(), column, nb) - value);
        out.worst = std::max(out.worst, error / allowed);
        out.dot_bad += !(error <= allowed);
    }
    out.split_bad += split_mismatches<TY>(fed.data(), x, nb, 1 + (int) (rng() % 4));
    out.dequant_bad += dequantizer_mismatches(f, fed.data(), w);
    out.rows += 1;
}

template<int TY> bool check_format(const Format& f) {
    bool ok = true;
    for (int width : {512, 2048}) {
        const int nb = width / 256;
        Report real, corrupted;
        for (int i = 0; i < 400; ++i) {
            const std::vector<uint8_t> row = (i % 2) ? random_blocks(f, nb) : quantized_blocks(f, nb);
            check_row<TY>(f, row, row, nb, real);
            std::vector<uint8_t> broken = row;
            broken[f.block_bytes / 2] ^= 0x5A;
            if (i < 40) check_row<TY>(f, row, broken, nb, corrupted);
        }
        const bool pass = !real.dot_bad && !real.split_bad && !real.dequant_bad && corrupted.dot_bad > 0;
        std::printf("%-8s width %4d: %s  rows %d  dot out of bound %d (worst %.3f of bound)  split != fmt %d  "
                    "dequant != ggml %d  negative control reported %d\n",
                    f.name, width, pass ? "PASS" : "FAIL", real.rows, real.dot_bad, real.worst, real.split_bad,
                    real.dequant_bad, corrupted.dot_bad);
        ok = ok && pass;
    }
    return ok;
}
}  // namespace

int main() {
    bool ok = true;
    ok &= check_format<16>({16, "IQ2_XXS", sizeof(block_iq2_xxs), 1.25, dequantize_row_iq2_xxs});
    ok &= check_format<17>({17, "IQ2_XS", sizeof(block_iq2_xs), 1.25, dequantize_row_iq2_xs});
    ok &= check_format<22>({22, "IQ2_S", sizeof(block_iq2_s), 1.25, dequantize_row_iq2_s});
    ok &= check_format<18>({18, "IQ3_XXS", sizeof(block_iq3_xxs), 1.25, dequantize_row_iq3_xxs});
    ok &= check_format<21>({21, "IQ3_S", sizeof(block_iq3_s), 0.0, dequantize_row_iq3_s});
    ok &= check_format<29>({29, "IQ1_M", sizeof(block_iq1_m), 0.0, dequantize_row_iq1_m});
    std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    return ok ? 0 : 1;
}
