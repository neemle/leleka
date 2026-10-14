// Executes the three entry points of qsa_prompt_attention_variants.cu (the Original's prompt_attn_kernel<0|1|3>) on
// the host through shim/cuda_host_shim.h (real __syncthreads / warp shuffles, emulated m16n8k16 MMA) and compares
// every output against an FP64 softmax-attention computed from the same dequantized pool contents.
// Tolerance: the kernels are FP32-level ("not bitwise") - q and p are split into FP16 hi+lo; the bound below is
// relative to the largest reference magnitude of the (query, head) block.
#include SHIM_KERNEL_0
#include <random>

static const int HDIM = 256, GQ = 12, NKV = 2, PAGE = 4;
static const int DK_POS = 0, DK_NKV = 1, DK_NBID = 2, DK_WIDTH = 3, DK_COUNT = 4;   // qsa.hpp StepField
static const int DRV_QK4 = 32;
struct DrvQ4 { uint16_t d; uint8_t qs[16]; };

struct Problem {
    int n_q, cap, pages_logical, pages_phys;
    std::vector<float> q;                  // [n_q][24][256]
    std::vector<int32_t> ids, steps, table;
    std::vector<int> width;
};
static Problem make_problem(unsigned seed, int n_q, int cap, int max_cells) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Problem p;
    p.n_q = n_q; p.cap = cap;
    p.pages_logical = (max_cells + PAGE - 1) / PAGE + 1;
    p.pages_phys = p.pages_logical;
    p.table.resize(p.pages_logical);
    for (int i = 0; i < p.pages_logical; ++i) p.table[i] = i;
    std::shuffle(p.table.begin(), p.table.end(), rng);           // physical pages in another order
    p.q.resize((size_t) n_q * 24 * HDIM);
    for (auto& x : p.q) x = 0.7f * nd(rng);
    p.ids.assign((size_t) n_q * cap, 0);
    p.steps.assign((size_t) n_q * DK_COUNT, 0);
    for (int qi = 0; qi < n_q; ++qi) {
        const int total = max_cells - qi * 5;                    // positions seen so far
        const int w = std::min(total, cap);
        // ascending selected cells out of [0,total)
        std::vector<int> all(total);
        for (int i = 0; i < total; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        all.resize(w);
        std::sort(all.begin(), all.end());
        for (int i = 0; i < w; ++i) p.ids[(size_t) qi * cap + i] = all[i];
        p.steps[(size_t) qi * DK_COUNT + DK_POS] = total - 1;
        p.steps[(size_t) qi * DK_COUNT + DK_NKV] = total;
        p.steps[(size_t) qi * DK_COUNT + DK_NBID] = total / 4;
        p.steps[(size_t) qi * DK_COUNT + DK_WIDTH] = w;
        p.width.push_back(w);
    }
    return p;
}
static uint16_t to_h(float f) { return __float2half_rn(f).bits; }
static float from_h(uint16_t b) { return __half2float(__ushort_as_half(b)); }

struct Pools {
    std::vector<uint16_t> k16, v16, ks, vs;
    std::vector<int8_t> kq, vq;
    std::vector<uint8_t> vq4;
    std::vector<float> kref, vref;           // dequantized values the kernel is expected to see, per pool row
};
static Pools make_pools(const Problem& p, int mode, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t rows = (size_t) p.pages_phys * NKV * PAGE;
    Pools o;
    o.kref.assign(rows * HDIM, 0.0f);
    o.vref.assign(rows * HDIM, 0.0f);
    auto fill_int8 = [&](std::vector<int8_t>& q, std::vector<uint16_t>& sc, std::vector<float>& ref, float amp) {
        q.assign(rows * HDIM, 0);
        sc.assign(rows * (HDIM / 64), 0);
        for (size_t r = 0; r < rows; ++r)
            for (int g = 0; g < HDIM / 64; ++g) {
                float vals[64], m = 0.0f;
                for (int j = 0; j < 64; ++j) { vals[j] = amp * (g + 1) * nd(rng); m = std::max(m, std::fabs(vals[j])); }
                const uint16_t sh = to_h(m / 127.0f);
                const float s = from_h(sh);
                sc[r * (HDIM / 64) + g] = sh;
                for (int j = 0; j < 64; ++j) {
                    int c = s > 0 ? (int) std::lrint(vals[j] / s) : 0;
                    c = std::max(-128, std::min(127, c));
                    q[r * HDIM + g * 64 + j] = (int8_t) c;
                    ref[r * HDIM + g * 64 + j] = (float) c * s;
                }
            }
    };
    if (mode == 0) {
        o.k16.resize(rows * HDIM); o.v16.resize(rows * HDIM);
        for (size_t i = 0; i < rows * HDIM; ++i) {
            o.k16[i] = to_h(nd(rng)); o.v16[i] = to_h(nd(rng));
            o.kref[i] = from_h(o.k16[i]); o.vref[i] = from_h(o.v16[i]);
        }
    } else {
        fill_int8(o.kq, o.ks, o.kref, 0.6f);
        if (mode == 1) {
            fill_int8(o.vq, o.vs, o.vref, 0.5f);
        } else {   // mode 3: V as q4_0 blocks dequantized to fp16 at gather
            const int blks = HDIM / DRV_QK4, bytes = blks * (int) sizeof(DrvQ4);
            o.vq4.assign(rows * bytes, 0);
            for (size_t r = 0; r < rows; ++r)
                for (int b = 0; b < blks; ++b) {
                    DrvQ4 blk;
                    blk.d = to_h(0.05f + 0.01f * (float) ((r + b) % 7));
                    for (int j = 0; j < DRV_QK4 / 2; ++j) blk.qs[j] = (uint8_t) (rng() & 0xff);
                    std::memcpy(&o.vq4[r * bytes + b * sizeof(DrvQ4)], &blk, sizeof(blk));
                    const float d = from_h(blk.d);
                    for (int j = 0; j < DRV_QK4 / 2; ++j) {
                        o.vref[r * HDIM + b * DRV_QK4 + j] = from_h(to_h((float) ((int) (blk.qs[j] & 0x0F) - 8) * d));
                        o.vref[r * HDIM + b * DRV_QK4 + j + DRV_QK4 / 2] = from_h(to_h((float) ((int) (blk.qs[j] >> 4) - 8) * d));
                    }
                }
        }
    }
    return o;
}

static int run_mode(int mode, unsigned seed) {
    const int n_q = 3, cap = 80, max_cells = 97;
    Problem p = make_problem(seed, n_q, cap, max_cells);
    Pools pools = make_pools(p, mode, seed + 1);
    std::vector<float> out((size_t) n_q * 24 * HDIM, -12345.0f);
#ifdef TEST_V2
    const int smem = (int) sizeof(Smem2);
#else
    const int smem = mode == 0 ? (int) sizeof(Smem<0>) : mode == 1 ? (int) sizeof(Smem<1>) : (int) sizeof(Smem<3>);
#endif
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HDIM);
    auto kernel = [&] {
#ifdef TEST_V2
        leleka_qsa_prompt_attn(p.q.data(), pools.kq.data(), pools.vq.data(), pools.ks.data(), pools.vs.data(),
                               p.table.data(), p.ids.data(), p.steps.data(), NKV, PAGE, scale_log2, out.data(), cap);
#else
        if (mode == 0)
            leleka_qsa_prompt_attn_f16(p.q.data(), pools.k16.data(), pools.v16.data(), p.table.data(), p.ids.data(),
                                       p.steps.data(), NKV, PAGE, scale_log2, out.data(), cap);
        else if (mode == 1)
            leleka_qsa_prompt_attn_v1_i8(p.q.data(), pools.kq.data(), pools.vq.data(), pools.ks.data(), pools.vs.data(),
                                         p.table.data(), p.ids.data(), p.steps.data(), NKV, PAGE, scale_log2, out.data(), cap);
        else
            leleka_qsa_prompt_attn_k8v4(p.q.data(), pools.kq.data(), pools.ks.data(), pools.vq4.data(), p.table.data(),
                                        p.ids.data(), p.steps.data(), NKV, PAGE, scale_log2, out.data(), cap);
#endif
    };
    shim_launch(dim3(n_q, NKV), dim3(THREADS), smem, kernel);
    double worst = 0.0;
    for (int qi = 0; qi < n_q; ++qi)
        for (int kvh = 0; kvh < NKV; ++kvh) {
            std::vector<long> rowof(p.width[qi]);
            for (int i = 0; i < p.width[qi]; ++i) {
                const int cell = p.ids[(size_t) qi * cap + i];
                rowof[i] = ((long) p.table[cell / PAGE] * NKV + kvh) * PAGE + cell % PAGE;
            }
            for (int h = 0; h < GQ; ++h) {
                const float* qv = &p.q[((size_t) qi * 24 + kvh * GQ + h) * HDIM];
                std::vector<double> lg(p.width[qi]);
                double m = -1e300;
                for (int i = 0; i < p.width[qi]; ++i) {
                    double d = 0;
                    for (int j = 0; j < HDIM; ++j) d += (double) qv[j] * pools.kref[rowof[i] * HDIM + j];
                    lg[i] = d / 16.0;
                    m = std::max(m, lg[i]);
                }
                double l = 0;
                for (auto& x : lg) { x = std::exp(x - m); l += x; }
                std::vector<double> ref(HDIM, 0.0);
                for (int i = 0; i < p.width[qi]; ++i)
                    for (int j = 0; j < HDIM; ++j) ref[j] += lg[i] / l * pools.vref[rowof[i] * HDIM + j];
                double mag = 0;
                for (double r : ref) mag = std::max(mag, std::fabs(r));
                const float* got = &out[((size_t) qi * 24 + kvh * GQ + h) * HDIM];
                for (int j = 0; j < HDIM; ++j) worst = std::max(worst, std::fabs(got[j] - ref[j]) / std::max(mag, 1e-6));
            }
        }
    std::printf("mode %d: worst relative error %.3e (smem %d)\n", mode, worst, smem);
    return worst < 2e-4 ? 0 : 1;
}

int main() {
    int bad = 0;
#ifdef TEST_V2
    for (int mode : {1}) bad += run_mode(mode, 1234u + mode);
#else
    for (int mode : {0, 1, 3}) bad += run_mode(mode, 1234u + mode);
#endif
    std::puts(bad ? "FAIL" : "PASS");
    return bad;
}
