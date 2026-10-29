// claude/decode-sm120-switches: model-free probe of the sm_120 decode switches. Each switch's PTX (crates/cuda-driver/src/sm120_*.ptx) is run next to the
// kernel of the current window that it replaces, on real-size random inputs, and EVERY output byte is compared; the kernels are also timed inside a CUDA graph
// with cold data. Prints "RESULT name key=value" lines; exits 1 if any comparison differs. Never touches the model.
//   sm120_probe PTXDIR [test ...]          tests: attn (default: all that exist)
// PTXDIR holds mtp_original_full_attention.ptx (the sealed Original chunk / merge) and sm120_attn_daily.ptx.
#include <cuda.h>
#include <vector_types.h>
#include <cmath>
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
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
    std::string s; char buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}
static CUmodule load_module(const std::string& p) {
    std::string s = read_file(p);
    s.push_back('\0');
    CUmodule m; char log[8192] = {};
    CUjit_option opt[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* val[] = {log, (void*)(uintptr_t)sizeof log};
    CUresult r = cuModuleLoadDataEx(&m, s.data(), 2, opt, val);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "load %s failed: %d %s\n", p.c_str(), (int)r, log); exit(2); }
    return m;
}
static CUfunction get_fn(CUmodule m, const char* name) {
    CUfunction f; CUresult r = cuModuleGetFunction(&f, m, name);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "no entry %s\n", name); exit(2); }
    return f;
}

struct Dev {
    CUdeviceptr p = 0; size_t n = 0;
    void alloc(size_t bytes) { n = bytes; CU(cuMemAlloc(&p, bytes ? bytes : 1)); CU(cuMemsetD8(p, 0, bytes ? bytes : 1)); CU(cuCtxSynchronize()); }
    void put(const void* h, size_t bytes) { CU(cuMemcpyHtoD(p, h, bytes)); CU(cuCtxSynchronize()); }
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

// time `body(i)` for i in [0, reps) captured into one graph, launched `iters` times; returns microseconds per body call
static double time_graph(const std::function<void(int)>& body, int reps, int iters = 8) {
    CUgraph g; CUgraphExec ge;
    CU(cuStreamBeginCapture(g_s, CU_STREAM_CAPTURE_MODE_GLOBAL));
    for (int i = 0; i < reps; ++i) body(i);
    CU(cuStreamEndCapture(g_s, &g));
    CU(cuGraphInstantiateWithFlags(&ge, g, 0));
    for (int i = 0; i < 2; ++i) CU(cuGraphLaunch(ge, g_s));
    CU(cuStreamSynchronize(g_s));
    CUevent a, b; CU(cuEventCreate(&a, 0)); CU(cuEventCreate(&b, 0));
    std::vector<double> v;
    for (int i = 0; i < iters; ++i) {
        CU(cuEventRecord(a, g_s)); CU(cuGraphLaunch(ge, g_s)); CU(cuEventRecord(b, g_s)); CU(cuEventSynchronize(b));
        float ms; CU(cuEventElapsedTime(&ms, a, b)); v.push_back(ms * 1000.0 / reps);
    }
    std::sort(v.begin(), v.end());
    CU(cuGraphExecDestroy(ge)); CU(cuGraphDestroy(g));
    return v[v.size() / 2];
}

static std::string g_dir;

// ---------------------------------------------------------------------------------------------------------------
// ATTN_DAILY: leleka_qsa_decode_chunk + leleka_qsa_decode_merge (sealed Original) against leleka_qsa_decode_chunk_daily + leleka_qsa_decode_merge_v2.
static void test_attn() {
    CUmodule mAttn = load_module(g_dir + "/mtp_original_full_attention.ptx");
    CUmodule mNew = load_module(g_dir + "/sm120_attn_daily.ptx");
    const int nkv = 2, G = 12, HD = 256, cap = 2051, chunks = 33, page = 4, cells = 262144 / 4;
    const int pages = cells / page;
    const size_t rows = (size_t)pages * nkv * page;
    std::vector<int8_t> kq(rows * HD), vq(rows * HD); std::vector<uint16_t> ks(rows * 4), vs(rows * 4);
    for (auto& v : kq) v = (int8_t)(rnd() & 0xff);
    for (auto& v : vq) v = (int8_t)(rnd() & 0xff);
    auto half_bits = [](float f) {  // IEEE half conversion (round to nearest even), normal range only
        uint32_t u; memcpy(&u, &f, 4); uint32_t sign = (u >> 16) & 0x8000; int e = ((u >> 23) & 0xff) - 127 + 15; uint32_t m = (u >> 13) & 0x3ff;
        return (uint16_t)(sign | (e << 10) | m); };
    for (auto& v : ks) v = half_bits(0.001f + 0.01f * fabsf(rndf()));
    for (auto& v : vs) v = half_bits(0.001f + 0.01f * fabsf(rndf()));
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (int32_t)(((int64_t)i * 7 + 3) % pages);  // a permutation of the pages (7 coprime to 2^k)
    table[5] = -1; table[pages / 2 + 1] = -1; table[pages - 3] = -1;  // unresident blocks (masked cells)
    Dev dkq, dvq, dks, dvs, dtab;
    dkq.alloc(kq.size()); dvq.alloc(vq.size()); dks.alloc(ks.size() * 2); dvs.alloc(vs.size() * 2); dtab.alloc(pages * 4);
    dkq.put(kq.data(), kq.size()); dvq.put(vq.data(), vq.size()); dks.put(ks.data(), ks.size() * 2); dvs.put(vs.data(), vs.size() * 2); dtab.put(table.data(), pages * 4);
    CUfunction fo = get_fn(mAttn, "leleka_qsa_decode_chunk"), fn = get_fn(mNew, "leleka_qsa_decode_chunk_daily");
    CUfunction mo = get_fn(mAttn, "leleka_qsa_decode_merge"), mn = get_fn(mNew, "leleka_qsa_decode_merge_v2");
    int cases = 0, bad_before = g_fail;
    for (int T : {1, 2, 4, 5, 6, 8}) {
        for (int n_ids : {cap, 2000, 1500, 1025, 129, 65, 64, 63, 3, 1, 0}) {
            std::vector<int32_t> ids((size_t)T * cap), step((size_t)T * 4);
            for (int r = 0; r < T; ++r) {
                int pos = cells - 1 - r * 3;
                for (int j = 0; j < cap; ++j) ids[(size_t)r * cap + j] = (int32_t)(((int64_t)j * (pos / cap + 1) + (j % 3) + r) % cells);
                std::sort(ids.begin() + (size_t)r * cap, ids.begin() + (size_t)(r + 1) * cap);
                step[r * 4] = pos; step[r * 4 + 1] = pos + 1; step[r * 4 + 2] = (pos + 1) / 4; step[r * 4 + 3] = n_ids;
            }
            std::vector<float> qh((size_t)T * nkv * G * HD);
            for (auto& v : qh) v = rndf() * ((cases % 3 == 0) ? 8.0f : 1.0f);  // a wider score range exercises the max / exp path
            size_t stride = (size_t)chunks * 24 * (HD + 2) + 64;
            Dev q, did, dstep, a0, a1, o0, o1, o2;
            q.alloc(qh.size() * 4); did.alloc(ids.size() * 4); dstep.alloc(step.size() * 4); a0.alloc(stride * 4 * T); a1.alloc(stride * 4 * T);
            o0.alloc((size_t)T * 24 * HD * 4); o1.alloc((size_t)T * 24 * HD * 4); o2.alloc((size_t)T * 24 * HD * 4);
            q.put(qh.data(), qh.size() * 4); did.put(ids.data(), ids.size() * 4); dstep.put(step.data(), step.size() * 4);
            int nk = nkv, ps = page, nch = chunks, cp = cap; float scale = 1.0f / sqrtf(256.0f); long long st = (long long)stride;
            auto mk = [&](Dev& acc, void** a, CUdeviceptr* pm, CUdeviceptr* pl) {
                *pm = acc.p + (uint64_t)chunks * 24 * HD * 4; *pl = *pm + (uint64_t)chunks * 24 * 4;
                a[0] = &q.p; a[1] = &dkq.p; a[2] = &dvq.p; a[3] = &dks.p; a[4] = &dvs.p; a[5] = &dtab.p; a[6] = &did.p; a[7] = &dstep.p; a[8] = &nk; a[9] = &ps; a[10] = &scale;
                a[11] = &acc.p; a[12] = pm; a[13] = pl; a[14] = &nch; a[15] = &cp; a[16] = &st; };
            void *pa0[17], *pa1[17]; CUdeviceptr m0, l0, m1, l1; mk(a0, pa0, &m0, &l0); mk(a1, pa1, &m1, &l1);
            auto go = [&](CUfunction f, void** a) { CU(cuLaunchKernel(f, chunks, nkv, T, 256, 1, 1, 0, g_s, a, nullptr)); };
            go(fo, pa0); go(fn, pa1);
            // merges: old merge of the old partials, old merge of the new partials, v2 merge of the new partials
            void* mg0[] = {&a0.p, &m0, &l0, &nch, &o0.p, &st};
            void* mg1[] = {&a1.p, &m1, &l1, &nch, &o1.p, &st};
            void* mg2[] = {&a1.p, &m1, &l1, &nch, &dstep.p, &o2.p, &st};
            CU(cuLaunchKernel(mo, 24, T, 1, 256, 1, 1, 0, g_s, mg0, nullptr));
            CU(cuLaunchKernel(mo, 24, T, 1, 256, 1, 1, 0, g_s, mg1, nullptr));
            void* mg3[] = {&a1.p, &m1, &l1, &nch, &dstep.p, &o2.p, &st};
            CU(cuLaunchKernel(mn, 24, T, 1, 256, 1, 1, 0, g_s, mg3, nullptr));
            CU(cuStreamSynchronize(g_s));
            char tag[96]; snprintf(tag, sizeof tag, "attn chunk T=%d n_ids=%d", T, n_ids);
            bool ok = same(tag, a0.get(), a1.get());
            snprintf(tag, sizeof tag, "attn merge(old chunk) vs merge(new chunk) T=%d n_ids=%d", T, n_ids);
            ok &= same(tag, o0.get(), o1.get());
            snprintf(tag, sizeof tag, "attn merge_v2 T=%d n_ids=%d", T, n_ids);
            ok &= same(tag, o0.get(), o2.get());
            ++cases;
            if (n_ids == cap && (T == 4 || T == 1 || T == 8)) {
                double to = time_graph([&](int) { go(fo, pa0); }, 60), tn = time_graph([&](int) { go(fn, pa1); }, 60);
                double mo_us = time_graph([&](int) { CU(cuLaunchKernel(mo, 24, T, 1, 256, 1, 1, 0, g_s, mg0, nullptr)); }, 60);
                double mn_us = time_graph([&](int) { CU(cuLaunchKernel(mn, 24, T, 1, 256, 1, 1, 0, g_s, mg2, nullptr)); }, 60);
                printf("RESULT attn T=%d n_ids=%d ok=%d chunk_old_us=%.3f chunk_new_us=%.3f merge_old_us=%.3f merge_v2_us=%.3f\n", T, n_ids, ok, to, tn, mo_us, mn_us);
            }
        }
    }
    printf("RESULT attn_summary cases=%d byte_mismatches=%d\n", cases, g_fail - bad_before);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: sm120_probe PTXDIR [tests...]\n"); return 2; }
    g_dir = argv[1];
    std::vector<std::string> tests;
    for (int i = 2; i < argc; ++i) tests.push_back(argv[i]);
    if (tests.empty()) tests = {"attn"};
    CU(cuInit(0)); CUdevice dev; CU(cuDeviceGet(&dev, 0)); CUcontext ctx; CU(cuDevicePrimaryCtxRetain(&ctx, dev)); CU(cuCtxSetCurrent(ctx));
    char name[256]; cuDeviceGetName(name, sizeof name, dev);
    int maj, min; cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev); cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    printf("# %s sm_%d%d\n", name, maj, min);
    CU(cuStreamCreate(&g_s, CU_STREAM_NON_BLOCKING));
    for (auto& t : tests) {
        if (t == "attn") test_attn();
        else fprintf(stderr, "unknown test %s\n", t.c_str());
    }
    printf("RESULT summary failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
