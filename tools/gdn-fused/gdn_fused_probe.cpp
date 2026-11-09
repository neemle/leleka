// verify-gdn-fused-kernels: model-free probe of crates/cuda-driver/src/sm120_gdn_fused.ptx. NOT RUN by the author (no GPU access in that task): the orchestrator runs it.
//
// The fused GDN layer launch (`leleka_verify_gdn_fused_step`) is run next to the three kernels it replaces (`verify_gdn_conv_l2_multi_kernel`, `verify_gdn_ab_multi_kernel`,
// `verify_gdn_step_norm_multi_kernel` of original_verify.ptx) on real-size random inputs, for every window width T = 1..8, every split of the window into two row groups (the second group
// replays the first group's tokens from h / gate / beta), with the gates computed inside the kernel and with the gates joined (SIDE_MIXER: computed by a separate launch first). EVERY
// byte of h, gate, beta and y is compared, and the canonical state and history must be untouched. The unrolled a/b kernels (`leleka_gdn_ab_unrolled_t*`) are compared with the
// Original's a/b kernel (and chain_window.ptx's `chain_gdn_ab_multi_kernel` when present). Prints "RESULT name key=value" lines; exits 1 if any comparison differs.
//   gdn_fused_probe PTXDIR      PTXDIR holds original_verify.ptx, sm120_gdn_fused.ptx (and optionally chain_window.ptx): copies of crates/cuda-driver/src/
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(r_, &s_); fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, s_ ? s_ : "?"); exit(2); } } while (0)

static int g_fail = 0;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)(g_rng >> 16); }
static float rndf() { return (float)(rnd() & 0xffffff) / 16777216.0f * 2.0f - 1.0f; }  // [-1, 1)

static std::string read_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return std::string();
    std::string s; char buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}
static bool load_module(const std::string& p, CUmodule* m) {
    std::string s = read_file(p);
    if (s.empty()) return false;
    s.push_back('\0');
    char log[8192] = {};
    CUjit_option opt[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* val[] = {log, (void*)(uintptr_t)sizeof log};
    CUresult r = cuModuleLoadDataEx(m, s.data(), 2, opt, val);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "load %s failed: %d %s\n", p.c_str(), (int)r, log); exit(2); }
    return true;
}
static CUfunction get_fn(CUmodule m, const char* name) {
    CUfunction f; CUresult r = cuModuleGetFunction(&f, m, name);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "no entry %s\n", name); exit(2); }
    return f;
}
struct Dev {
    CUdeviceptr p = 0; size_t n = 0;
    void alloc(size_t bytes) { n = bytes; CU(cuMemAlloc(&p, bytes ? bytes : 1)); CU(cuMemsetD8(p, 0, bytes ? bytes : 1)); }
    void put(const void* h, size_t bytes) { CU(cuMemcpyHtoD(p, h, bytes)); }
    std::vector<uint8_t> get() const { std::vector<uint8_t> v(n); CU(cuMemcpyDtoH(v.data(), p, n)); return v; }
};
static bool same(const char* what, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) { printf("MISMATCH %s: size %zu vs %zu\n", what, a.size(), b.size()); g_fail++; return false; }
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) { if (first == (size_t)-1) first = i; ++bad; }
    if (bad) { printf("MISMATCH %s: %zu of %zu bytes differ (first at %zu)\n", what, bad, a.size(), first); g_fail++; return false; }
    return true;
}
static CUstream g_s;
static void launch(CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args) {
    CU(cuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, g_s, args, nullptr));
}

constexpr int C = 10240, H = 48, T = 8, N = 2560, ZS = 6144;
constexpr size_t STATE_WORDS = (size_t)128 * 48 * 128;

// the buffers of one GDN layer; two sets (original / fused) with the same contents
struct Layer {
    Dev state, hist, qkv, w, h, gate, beta, z, gamma, y, x, wa, wb, dt, a;
};
static void alloc_layer(Layer& l) {
    l.state.alloc(STATE_WORDS * 4); l.hist.alloc((size_t)C * 3 * 4); l.qkv.alloc((size_t)T * C * 4); l.w.alloc((size_t)C * 4 * 4);
    l.h.alloc((size_t)T * C * 4); l.gate.alloc((size_t)T * H * 4); l.beta.alloc((size_t)T * H * 4); l.z.alloc((size_t)T * ZS * 4);
    l.gamma.alloc(128 * 4); l.y.alloc((size_t)T * ZS * 4); l.x.alloc((size_t)T * N * 4); l.wa.alloc((size_t)H * N * 2);
    l.wb.alloc((size_t)H * N * 2); l.dt.alloc(H * 4); l.a.alloc(H * 4);
}
struct Inputs { std::vector<float> state, hist, qkv, w, z, gamma, x, dt, a; std::vector<uint16_t> wa, wb; };
static Inputs make_inputs(int seed) {
    Inputs in;
    auto fill = [&](std::vector<float>& v, size_t n, float scale, float shift) { v.resize(n); for (auto& e : v) e = rndf() * scale + shift; };
    fill(in.state, STATE_WORDS, seed ? 0.5f : 2.0f, 0.0f); fill(in.hist, (size_t)C * 3, 1.0f, 0.0f); fill(in.qkv, (size_t)T * C, 1.0f, 0.0f);
    fill(in.w, (size_t)C * 4, 0.6f, 0.0f); fill(in.z, (size_t)T * ZS, 2.0f, 0.0f); fill(in.gamma, 128, 0.5f, 1.0f);
    fill(in.x, (size_t)T * N, 1.5f, 0.0f); fill(in.dt, H, 1.0f, 0.0f); fill(in.a, H, 0.5f, -1.0f);
    auto bf16 = [&](std::vector<uint16_t>& v) { v.resize((size_t)H * N); for (auto& e : v) { float f = rndf() * 0.1f; uint32_t u; memcpy(&u, &f, 4); e = (uint16_t)(u >> 16); } };
    bf16(in.wa); bf16(in.wb);
    return in;
}
static void upload(Layer& l, const Inputs& in) {
    l.state.put(in.state.data(), in.state.size() * 4); l.hist.put(in.hist.data(), in.hist.size() * 4); l.qkv.put(in.qkv.data(), in.qkv.size() * 4);
    l.w.put(in.w.data(), in.w.size() * 4); l.z.put(in.z.data(), in.z.size() * 4); l.gamma.put(in.gamma.data(), 512); l.x.put(in.x.data(), in.x.size() * 4);
    l.wa.put(in.wa.data(), in.wa.size() * 2); l.wb.put(in.wb.data(), in.wb.size() * 2); l.dt.put(in.dt.data(), H * 4); l.a.put(in.a.data(), H * 4);
    for (Dev* d : {&l.h, &l.gate, &l.beta, &l.y}) CU(cuMemsetD8(d->p, 0, d->n));
}

struct Fns { CUfunction conv, ab, step, chain_ab, fused, unrolled[7]; };
static const char* kUnrolled[7] = {"leleka_gdn_ab_unrolled_t1", "leleka_gdn_ab_unrolled_t2", "leleka_gdn_ab_unrolled_t3", "leleka_gdn_ab_unrolled_t4",
                                   "leleka_gdn_ab_unrolled_t5", "leleka_gdn_ab_unrolled_t6", "leleka_gdn_ab_unrolled_t8"};

// the Original's three kernels for rows [begin, end) (capture_layer_stage)
static void ab_args_launch(CUfunction f, Layer& l, int begin, int end, unsigned gx, unsigned bx) {
    CUdeviceptr x = l.x.p + (size_t)begin * N * 4, wa = l.wa.p, wb = l.wb.p, dt = l.dt.p, a = l.a.p, g = l.gate.p + (size_t)begin * H * 4, b = l.beta.p + (size_t)begin * H * 4;
    int n = N, hv = H, t = end - begin;
    void* args[] = {&x, &wa, &wb, &dt, &a, &g, &b, &n, &hv, &t};
    launch(f, gx, 1, bx, 1, args);
}
static void original_rows(const Fns& f, Layer& l, int begin, int end, bool with_ab) {
    CUdeviceptr hist = l.hist.p, qkv = l.qkv.p, w = l.w.p, h = l.h.p;
    int c = C, qkh = 32, tb = begin; float eps = 1e-6f;
    void* a1[] = {&hist, &qkv, &w, &h, &c, &qkh, &eps, &tb};
    launch(f.conv, 80, end - begin, 128, 1, a1);
    if (with_ab) ab_args_launch(f.ab, l, begin, end, 12, 256);
    CUdeviceptr state = l.state.p, g = l.gate.p, b = l.beta.p, z = l.z.p, gm = l.gamma.p, y = l.y.p, nk = 0;
    int hk = 16, hv = H, tt = end;
    void* a2[] = {&state, &h, &c, &g, &b, &z, &gm, &eps, &y, &hk, &hv, &tt, &nk, &tb};
    launch(f.step, 48, 1, 128, 4, a2);
}
// the fused launch for rows [begin, end); in_kernel = false: the gates were computed by a separate launch before (SIDE_MIXER)
static void fused_rows(const Fns& f, Layer& l, int begin, int end, bool in_kernel) {
    float eps = 1e-6f; uint32_t eb; memcpy(&eb, &eps, 4);
    uint64_t w[18] = {l.state.p, l.hist.p, l.qkv.p, l.w.p, l.h.p, l.gate.p, l.beta.p, l.z.p, l.gamma.p, l.y.p,
                      in_kernel ? l.x.p + (size_t)begin * N * 4 : 0, l.wa.p, l.wb.p, l.dt.p, l.a.p, (uint64_t)eb, (uint64_t)begin, (uint64_t)end};
    void* af[] = {w};
    launch(f.fused, 48, 1, 128, 4, af);
}

static void compare_layers(const char* what, Layer& a, Layer& b) {
    CU(cuStreamSynchronize(g_s));
    char name[160];
    for (auto pr : {std::make_pair("h", std::make_pair(&a.h, &b.h)), std::make_pair("gate", std::make_pair(&a.gate, &b.gate)), std::make_pair("beta", std::make_pair(&a.beta, &b.beta)),
                    std::make_pair("y", std::make_pair(&a.y, &b.y)), std::make_pair("state", std::make_pair(&a.state, &b.state)), std::make_pair("hist", std::make_pair(&a.hist, &b.hist))}) {
        snprintf(name, sizeof name, "%s %s", what, pr.first);
        same(name, pr.second.first->get(), pr.second.second->get());
    }
}

static void test_fused(const Fns& f) {
    Layer a, b; alloc_layer(a); alloc_layer(b);
    int cases = 0;
    for (int seed = 0; seed < 3; ++seed) {
        Inputs in = make_inputs(seed);
        for (int end = 1; end <= T; ++end) {
            for (int split = 0; split < end; ++split) {          // split == 0: one group of `end` rows; split > 0: rows [0, split) first, then [split, end)
                for (int mode = 0; mode < 2; ++mode) {            // 0: gates inside the fused launch, 1: gates joined (computed by the separate a/b launch first)
                    upload(a, in); upload(b, in);
                    if (split) { original_rows(f, a, 0, split, true); original_rows(f, b, 0, split, true); }
                    original_rows(f, a, split, end, true);
                    if (mode == 1) ab_args_launch(f.ab, b, split, end, 12, 256);
                    fused_rows(f, b, split, end, mode == 0);
                    char what[96]; snprintf(what, sizeof what, "fused seed %d end %d split %d %s", seed, end, split, mode ? "joined" : "in-kernel");
                    compare_layers(what, a, b);
                    ++cases;
                }
            }
        }
    }
    printf("RESULT fused cases=%d\n", cases);
}

static void test_unrolled(const Fns& f) {
    Layer a, b; alloc_layer(a); alloc_layer(b);
    int cases = 0;
    for (int seed = 0; seed < 3; ++seed) {
        Inputs in = make_inputs(seed);
        for (int rows = 1; rows <= T; ++rows) {
            for (int begin = 0; begin + rows <= T; begin += (T - rows > 0 ? T - rows : 1)) {
                upload(a, in); upload(b, in);
                ab_args_launch(f.ab, a, begin, begin + rows, 12, 256);
                char what[96]; snprintf(what, sizeof what, "unrolled-ab seed %d rows %d begin %d", seed, rows, begin);
                const unsigned geometry[2][2] = {{96, 32}, {48, 64}};   // the shipped chain shape, upstream's shape
                for (const auto& g : geometry) {
                    upload(b, in);
                    ab_args_launch(f.unrolled[rows <= 6 ? rows - 1 : 6], b, begin, begin + rows, g[0], g[1]);
                    CU(cuStreamSynchronize(g_s));
                    same(what, a.gate.get(), b.gate.get()); same(what, a.beta.get(), b.beta.get());
                }
                if (f.chain_ab) {
                    upload(b, in);
                    ab_args_launch(f.chain_ab, b, begin, begin + rows, 96, 32);
                    CU(cuStreamSynchronize(g_s));
                    same(what, a.gate.get(), b.gate.get()); same(what, a.beta.get(), b.beta.get());
                }
                ++cases;
            }
        }
    }
    printf("RESULT unrolled_ab cases=%d chain=%d\n", cases, f.chain_ab ? 1 : 0);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s PTXDIR\n", argv[0]); return 2; }
    std::string dir = argv[1];
    CU(cuInit(0)); CUdevice dev; CU(cuDeviceGet(&dev, 0)); CUcontext ctx; CU(cuDevicePrimaryCtxRetain(&ctx, dev)); CU(cuCtxSetCurrent(ctx)); CU(cuStreamCreate(&g_s, 0));
    CUmodule mo, mf, mc;
    if (!load_module(dir + "/original_verify.ptx", &mo) || !load_module(dir + "/sm120_gdn_fused.ptx", &mf)) { fprintf(stderr, "original_verify.ptx / sm120_gdn_fused.ptx missing in %s\n", dir.c_str()); return 2; }
    Fns f = {};
    f.conv = get_fn(mo, "verify_gdn_conv_l2_multi_kernel"); f.ab = get_fn(mo, "verify_gdn_ab_multi_kernel"); f.step = get_fn(mo, "verify_gdn_step_norm_multi_kernel");
    f.fused = get_fn(mf, "leleka_verify_gdn_fused_step");
    for (int i = 0; i < 7; ++i) f.unrolled[i] = get_fn(mf, kUnrolled[i]);
    f.chain_ab = load_module(dir + "/chain_window.ptx", &mc) ? get_fn(mc, "chain_gdn_ab_multi_kernel") : nullptr;
    test_unrolled(f);
    test_fused(f);
    printf(g_fail ? "FAIL %d comparisons differ\n" : "PASS every byte identical\n", g_fail);
    return g_fail ? 1 : 0;
}
