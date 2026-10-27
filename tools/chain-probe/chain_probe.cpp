// claude/chain-kernels: model-free probe comparing the chain-kernels PTX (crates/cuda-driver/src/chain_window.ptx) with the
// sealed Original-literal kernels it replaces, on real-size random inputs: bit-for-bit output comparison and a timing of
// each kernel inside a CUDA graph with cold weights (rotating weight sets larger than the L2).
//   chain_probe PTXDIR [test ...]      tests: copy_i32 copy_rows doorbell ab gr (default: all)
// PTXDIR holds original_verify.ptx, mtp_original_full_fused_gr.ptx and chain_window.ptx (copied from crates/cuda-driver/src).
// Prints "RESULT name key=value" lines; exits 1 if any comparison differs. Never touches the model.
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

static void launch(CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned shared, void** params) {
    CU(cuLaunchKernel(f, gx, gy, 1, bx, 1, 1, shared, g_s, params, nullptr));
}

static CUmodule mVerify, mGr, mChain, mAttn, mIq, mShared, mSampler, mMtpVerify;

// ---------------------------------------------------------------------------------------------------------------
static void test_copy_i32() {
    const int n = 648;  // PlanLayout::new(80).words
    int32_t* host; CU(cuMemHostAlloc((void**)&host, 4096, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE));
    for (int i = 0; i < n; ++i) host[i] = (int32_t)rnd();
    CUdeviceptr hd; CU(cuMemHostGetDevicePointer(&hd, host, 0));
    Dev d0, d1; d0.alloc(4 * n); d1.alloc(4 * n);
    CUfunction fo = get_fn(mVerify, "verify_copy_i32_from_mapped_kernel"), fn = get_fn(mChain, "chain_copy_i32_from_mapped_kernel");
    int nn = n;
    { void* a[] = {&d0.p, &hd, &nn}; launch(fo, 1, 1, 128, 0, a); }
    { void* a[] = {&d1.p, &hd, &nn}; launch(fn, 1, 1, 704, 0, a); }
    CU(cuStreamSynchronize(g_s));
    bool ok = same("copy_i32", d0.get(), d1.get());
    // fused wait + copy: flag already satisfied
    uint32_t* flag; CU(cuMemHostAlloc((void**)&flag, 64, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)); *flag = 5;
    CUdeviceptr fd; CU(cuMemHostGetDevicePointer(&fd, flag, 0));
    Dev d2; d2.alloc(4 * n);
    CUfunction fw = get_fn(mChain, "chain_wait_copy_i32_kernel"), fwait = get_fn(mVerify, "verify_wait_flag_ge_kernel");
    uint32_t val = 5;
    { void* a[] = {&fd, &val, &d2.p, &hd, &nn}; launch(fw, 1, 1, 704, 0, a); }
    CU(cuStreamSynchronize(g_s));
    ok &= same("wait_copy_i32", d0.get(), d2.get());
    double to = time_graph([&](int) { void* w[] = {&fd, &val}; launch(fwait, 1, 1, 1, 0, w); void* a[] = {&d0.p, &hd, &nn}; launch(fo, 1, 1, 128, 0, a); }, 200);
    double tn = time_graph([&](int) { void* a[] = {&d1.p, &hd, &nn}; launch(fn, 1, 1, 704, 0, a); void* w[] = {&fd, &val}; launch(fwait, 1, 1, 1, 0, w); }, 200);
    double tf = time_graph([&](int) { void* a[] = {&d2.p, &fd, &val, &hd, &nn}; (void)a; void* b[] = {&fd, &val, &d2.p, &hd, &nn}; launch(fw, 1, 1, 704, 0, b); }, 200);
    printf("RESULT copy_i32 ok=%d wait+old_copy_us=%.3f wait+new_copy_us=%.3f fused_wait_copy_us=%.3f\n", ok, to, tn, tf);
}

static void test_copy_rows() {
    for (int rows : {4, 8, 40}) {
        const int64_t row4 = 640;  // N/4
        size_t bytes = (size_t)rows * row4 * 16;
        float4* host; CU(cuMemHostAlloc((void**)&host, bytes, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE));
        for (size_t i = 0; i < bytes / 4; ++i) ((float*)host)[i] = rndf();
        CUdeviceptr hd; CU(cuMemHostGetDevicePointer(&hd, host, 0));
        int32_t hit_h[16]; int cnt = rows >= 8 ? 3 : 1;
        for (int i = 0; i < cnt; ++i) hit_h[i] = (i * 3 + 1) % rows;
        Dev hit, count, d0, d1; hit.alloc(64); count.alloc(4); d0.alloc(bytes); d1.alloc(bytes);
        hit.put(hit_h, 64); count.put(&cnt, 4);
        std::vector<uint8_t> poison(bytes, 0xAB);
        d0.put(poison.data(), bytes); d1.put(poison.data(), bytes);
        CUfunction fo = get_fn(mVerify, "verify_copy_rows_from_mapped_kernel"), fn = get_fn(mChain, "chain_copy_rows_from_mapped_kernel");
        void* a0[] = {&d0.p, &hd, (void*)&row4, &hit.p, &count.p};
        void* a1[] = {&d1.p, &hd, (void*)&row4, &hit.p, &count.p};
        launch(fo, rows, 1, 128, 0, a0); launch(fn, rows, 1, 128, 0, a1);
        CU(cuStreamSynchronize(g_s));
        bool ok = same("copy_rows", d0.get(), d1.get());
        double to = time_graph([&](int) { launch(fo, rows, 1, 128, 0, a0); }, 200);
        double tn = time_graph([&](int) { launch(fn, rows, 1, 128, 0, a1); }, 200);
        printf("RESULT copy_rows rows=%d ok=%d old_us=%.3f new_us=%.3f\n", rows, ok, to, tn);
    }
}

static void test_doorbell() {
    for (int rows : {1, 4, 8}) {
        int n = rows * 2560, k = 10;
        Dev x, ids, w; x.alloc(4 * n); ids.alloc(64); w.alloc(64);
        std::vector<float> xh(n); for (auto& v : xh) v = rndf();
        int32_t idh[16]; float wh[16]; for (int i = 0; i < 16; ++i) { idh[i] = rnd() % 512; wh[i] = rndf(); }
        x.put(xh.data(), 4 * n); ids.put(idh, 64); w.put(wh, 64);
        float *xo0, *xo1, *wo0, *wo1; int32_t *io0, *io1; uint32_t *s0, *s1;
        auto hm = [&](void** p, size_t b) { CU(cuMemHostAlloc(p, b, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)); memset(*p, 0, b); };
        hm((void**)&xo0, 4 * n); hm((void**)&xo1, 4 * n); hm((void**)&wo0, 64); hm((void**)&wo1, 64); hm((void**)&io0, 64); hm((void**)&io1, 64); hm((void**)&s0, 64); hm((void**)&s1, 64);
        CUdeviceptr dxo0, dxo1, dwo0, dwo1, dio0, dio1, ds0, ds1;
        cuMemHostGetDevicePointer(&dxo0, xo0, 0); cuMemHostGetDevicePointer(&dxo1, xo1, 0); cuMemHostGetDevicePointer(&dwo0, wo0, 0); cuMemHostGetDevicePointer(&dwo1, wo1, 0);
        cuMemHostGetDevicePointer(&dio0, io0, 0); cuMemHostGetDevicePointer(&dio1, io1, 0); cuMemHostGetDevicePointer(&ds0, s0, 0); cuMemHostGetDevicePointer(&ds1, s1, 0);
        CUfunction fo = get_fn(mVerify, "verify_doorbell_publish_kernel"), fn = get_fn(mChain, "chain_doorbell_publish_kernel");
        void* a0[] = {&x.p, &ids.p, &w.p, &n, &k, &dxo0, &dio0, &dwo0, &ds0};
        void* a1[] = {&x.p, &ids.p, &w.p, &n, &k, &dxo1, &dio1, &dwo1, &ds1};
        launch(fo, 1, 1, 1024, 0, a0); launch(fn, 1, 1, 1024, 0, a1);
        CU(cuStreamSynchronize(g_s));
        std::vector<uint8_t> A((uint8_t*)xo0, (uint8_t*)xo0 + 4 * n), B((uint8_t*)xo1, (uint8_t*)xo1 + 4 * n);
        bool ok = same("doorbell x", A, B);
        ok &= same("doorbell ids", std::vector<uint8_t>((uint8_t*)io0, (uint8_t*)io0 + 40), std::vector<uint8_t>((uint8_t*)io1, (uint8_t*)io1 + 40));
        ok &= same("doorbell w", std::vector<uint8_t>((uint8_t*)wo0, (uint8_t*)wo0 + 40), std::vector<uint8_t>((uint8_t*)wo1, (uint8_t*)wo1 + 40));
        ok &= (*s0 == *s1);
        double to = time_graph([&](int) { launch(fo, 1, 1, 1024, 0, a0); }, 100);
        double tn = time_graph([&](int) { launch(fn, 1, 1, 1024, 0, a1); }, 100);
        printf("RESULT doorbell rows=%d ok=%d old_us=%.3f new_us=%.3f\n", rows, ok, to, tn);
    }
}

static uint16_t bf16_of(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }

static void test_ab() {
    const int n = 2560, hv = 48, NS = 24;
    size_t wbytes = (size_t)hv * n * 2;
    for (int T : {1, 2, 4, 6, 8}) {
        std::vector<uint16_t> wh(hv * n); for (auto& v : wh) v = bf16_of(rndf() * 0.05f);
        std::vector<Dev> wa(NS), wb(NS);
        for (int s = 0; s < NS; ++s) { wa[s].alloc(wbytes); wb[s].alloc(wbytes); wa[s].put(wh.data(), wbytes); wb[s].put(wh.data(), wbytes); }
        Dev x, dt, sa, g0, b0, g1, b1; x.alloc(4 * T * n); dt.alloc(4 * hv); sa.alloc(4 * hv); g0.alloc(4 * T * hv); b0.alloc(4 * T * hv); g1.alloc(4 * T * hv); b1.alloc(4 * T * hv);
        std::vector<float> xh(T * n), dh(hv), ah(hv); for (auto& v : xh) v = rndf(); for (auto& v : dh) v = rndf(); for (auto& v : ah) v = -fabsf(rndf());
        x.put(xh.data(), 4 * T * n); dt.put(dh.data(), 4 * hv); sa.put(ah.data(), 4 * hv);
        CUfunction fo = get_fn(mVerify, "verify_gdn_ab_multi_kernel"), fn = get_fn(mChain, "chain_gdn_ab_multi_kernel");
        int nn = n, h = hv, t = T;
        auto args0 = [&](int s, Dev& g, Dev& b, void** a, CUdeviceptr* wp) { wp[0] = wa[s].p; wp[1] = wb[s].p; a[0] = &x.p; a[1] = &wp[0]; a[2] = &wp[1]; a[3] = &dt.p; a[4] = &sa.p; a[5] = &g.p; a[6] = &b.p; a[7] = &nn; a[8] = &h; a[9] = &t; };
        CUdeviceptr wp0[2], wp1[2]; void *a0[10], *a1[10];
        args0(0, g0, b0, a0, wp0); args0(0, g1, b1, a1, wp1);
        launch(fo, 12, 1, 256, 0, a0); launch(fn, 24, 1, 128, 0, a1);
        CU(cuStreamSynchronize(g_s));
        bool ok = same("ab gate", g0.get(), g1.get()) & same("ab beta", b0.get(), b1.get());
        double to = time_graph([&](int i) { CUdeviceptr* wp = new CUdeviceptr[2]; void** a = new void*[10]; args0(i % NS, g0, b0, a, wp); launch(fo, 12, 1, 256, 0, a); }, 120);
        double tn = time_graph([&](int i) { CUdeviceptr* wp = new CUdeviceptr[2]; void** a = new void*[10]; args0(i % NS, g1, b1, a, wp); launch(fn, 24, 1, 128, 0, a); }, 120);
        double tn2 = time_graph([&](int i) { CUdeviceptr* wp = new CUdeviceptr[2]; void** a = new void*[10]; args0(i % NS, g1, b1, a, wp); launch(fn, 96, 1, 32, 0, a); }, 120);
        printf("RESULT gdn_ab T=%d ok=%d old_us=%.3f new_8warp_blocks_us=%.3f new_1warp_blocks_us=%.3f\n", T, ok, to, tn, tn2);
        for (int s = 0; s < NS; ++s) { cuMemFree(wa[s].p); cuMemFree(wb[s].p); }
    }
}

// ---------------------------------------------------------------------------------------------------------------
struct GrState {
    Dev R, bo, inj, injo, lo, rs, mixed, xn;  // per-token buffers
    int T;
};
struct GrWeights { Dev norm, down, up, inject; };

static std::vector<uint64_t> multi_words(const GrState& s, const GrWeights& w, bool apply) {
    std::vector<uint64_t> words(114, 0);
    for (int k = 0; k < s.T; ++k) {
        uint64_t* a = &words[k * 14];
        a[0] = s.R.p + (uint64_t)k * 10240 * 4; a[1] = a[0]; a[2] = apply ? 1 : 0;
        a[3] = s.bo.p + (uint64_t)k * 2560 * 4; a[4] = s.inj.p + (uint64_t)k * 16; a[5] = w.norm.p; a[6] = w.down.p; a[7] = w.up.p; a[8] = w.inject.p;
        float eps = 1e-6f; uint32_t eb; memcpy(&eb, &eps, 4); a[9] = eb;
        a[10] = s.lo.p + (uint64_t)k * 320 * 4; a[11] = s.rs.p + (uint64_t)k * 16; a[12] = s.injo.p + (uint64_t)k * 16; a[13] = s.mixed.p + (uint64_t)k * 2560 * 4;
    }
    words[112] = s.xn.p; words[113] = s.T;
    return words;
}
static void gr_alloc(GrState& s, int T) {
    s.T = T; s.R.alloc((size_t)T * 10240 * 4); s.bo.alloc((size_t)T * 2560 * 4); s.inj.alloc((size_t)T * 16); s.injo.alloc((size_t)T * 16); s.lo.alloc((size_t)T * 320 * 4);
    s.rs.alloc((size_t)T * 16); s.mixed.alloc((size_t)T * 2560 * 4); s.xn.alloc((size_t)T * 10240 * 4);
}
static void gr_copy_in(GrState& dst, const GrState& src) {
    CU(cuMemcpyDtoD(dst.R.p, src.R.p, src.R.n)); CU(cuMemcpyDtoD(dst.bo.p, src.bo.p, src.bo.n)); CU(cuMemcpyDtoD(dst.inj.p, src.inj.p, src.inj.n));
    CU(cuCtxSynchronize());
}
static bool gr_compare(const char* tag, GrState& a, GrState& b, bool xn = true) {
    bool ok = same((std::string(tag) + " R").c_str(), a.R.get(), b.R.get());
    ok &= same((std::string(tag) + " lo").c_str(), a.lo.get(), b.lo.get());
    ok &= same((std::string(tag) + " rs").c_str(), a.rs.get(), b.rs.get());
    ok &= same((std::string(tag) + " inject").c_str(), a.injo.get(), b.injo.get());
    ok &= same((std::string(tag) + " mixed").c_str(), a.mixed.get(), b.mixed.get());
    if (xn) ok &= same((std::string(tag) + " xn").c_str(), a.xn.get(), b.xn.get());
    return ok;
}

static void test_gr() {
    CUfunction fSplit = get_fn(mGr, "mtp_scalar_gr_split"), fStaged = get_fn(mGr, "mtp_scalar_gr_staged"), fUp = get_fn(mGr, "mtp_scalar_gr_up");
    CUfunction nSplit = get_fn(mChain, "chain_gr_split"), nUp16 = get_fn(mChain, "chain_gr_up16"), nUp8 = get_fn(mChain, "chain_gr_up8");
    CU(cuFuncSetAttribute(fStaged, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 2 * 8 * 1280 * 4));
    const int NS = 12;  // weight sets: 12 x 13.2 MB
    std::vector<GrWeights> W(NS);
    {
        std::vector<float> nh(10240); for (auto& v : nh) v = 0.5f + fabsf(rndf());
        std::vector<uint16_t> dh((size_t)320 * 10240), uh((size_t)10240 * 320), ih((size_t)4 * 10240);
        for (auto& v : dh) v = bf16_of(rndf() * 0.02f); for (auto& v : uh) v = bf16_of(rndf() * 0.2f); for (auto& v : ih) v = bf16_of(rndf() * 0.02f);
        for (int s = 0; s < NS; ++s) {
            W[s].norm.alloc(10240 * 4); W[s].down.alloc(dh.size() * 2); W[s].up.alloc(uh.size() * 2); W[s].inject.alloc(ih.size() * 2);
            W[s].norm.put(nh.data(), 10240 * 4); W[s].down.put(dh.data(), dh.size() * 2); W[s].up.put(uh.data(), uh.size() * 2); W[s].inject.put(ih.data(), ih.size() * 2);
        }
    }
    for (int T : {1, 2, 3, 4, 6, 8}) {
        for (int apply = 0; apply < 2; ++apply) {
            GrState base, a, c, d; gr_alloc(base, T); gr_alloc(a, T); gr_alloc(c, T); gr_alloc(d, T);
            std::vector<float> rh((size_t)T * 10240), bh((size_t)T * 2560), ih((size_t)T * 4);
            for (auto& v : rh) v = rndf() * 3; for (auto& v : bh) v = rndf(); for (auto& v : ih) v = rndf() * 2;
            base.R.put(rh.data(), rh.size() * 4); base.bo.put(bh.data(), bh.size() * 4); base.inj.put(ih.data(), ih.size() * 4);
            gr_copy_in(a, base); gr_copy_in(c, base); gr_copy_in(d, base);
            auto wa = multi_words(a, W[0], apply), wc = multi_words(c, W[0], apply), wd = multi_words(d, W[0], apply);
            void* pa[] = {wa.data()}; void* pc[] = {wc.data()}; void* pd[] = {wd.data()};
            unsigned shared = T * 2 * 1280 * 4;
            // old chain: split, staged down, up
            launch(fSplit, T, 4, 256, 0, pa); launch(fStaged, 41, 1, 256, shared, pa); launch(fUp, 160, 1, 256, 0, pa);
            // new split + old down + new up16 / up8
            launch(nSplit, T, 4, 256, 0, pc); launch(fStaged, 41, 1, 256, shared, pc); launch(nUp16, 160, 1, 256, 0, pc);
            launch(nSplit, T, 4, 256, 0, pd); launch(fStaged, 41, 1, 256, shared, pd); launch(nUp8, 320, 1, 256, 0, pd);
            CU(cuStreamSynchronize(g_s));
            char tag[64];
            snprintf(tag, sizeof tag, "gr T=%d apply=%d new_split+up16", T, apply);
            bool ok = gr_compare(tag, a, c);
            snprintf(tag, sizeof tag, "gr T=%d apply=%d new_split+up8", T, apply);
            ok &= gr_compare(tag, a, d);
            printf("RESULT gr_exact T=%d apply=%d ok=%d\n", T, apply, ok);
        }
    }

    // ---- the new down projection shapes: exactness against the Original's staged kernel, then timing
    struct DV { const char* name; int W, NB, R; CUfunction f; int TP = 0; };
    std::vector<DV> dvs = {{"w4_nb3", 4, 3, 1, 0}, {"w8_nb2", 8, 2, 1, 0}, {"w8_nb3", 8, 3, 1, 0}, {"w8_nb4", 8, 4, 1, 0}, {"t2w8_nb4", 8, 4, 1, 0, 2}};
    for (auto& v : dvs) {
        char nm[64]; snprintf(nm, sizeof nm, "chain_gr_down_%s", v.name);
        v.f = get_fn(mChain, nm);
        CU(cuFuncSetAttribute(v.f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024));
    }
    auto dshared = [](int T, int NB, int TP = 0) { return (unsigned)(NB * (TP ? std::min(TP, T) : T) * 5120); };
    auto dgy = [](int T, int TP) { return (unsigned)(TP ? (T + TP - 1) / TP : 1); };
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
        for (int apply = 0; apply < 2; ++apply) {
            GrState base, a; gr_alloc(base, T); gr_alloc(a, T);
            std::vector<float> rh((size_t)T * 10240), bh((size_t)T * 2560), ih((size_t)T * 4);
            for (auto& v : rh) v = rndf() * 3; for (auto& v : bh) v = rndf(); for (auto& v : ih) v = rndf() * 2;
            base.R.put(rh.data(), rh.size() * 4); base.bo.put(bh.data(), bh.size() * 4); base.inj.put(ih.data(), ih.size() * 4);
            gr_copy_in(a, base);
            auto wa = multi_words(a, W[0], apply); void* pa[] = {wa.data()};
            launch(fSplit, T, 4, 256, 0, pa); launch(fStaged, 41, 1, 256, T * 2 * 1280 * 4, pa); launch(fUp, 160, 1, 256, 0, pa);
            for (auto& v : dvs) {
                if (dshared(T, v.NB, v.TP) > 99 * 1024) continue;
                GrState d; gr_alloc(d, T); gr_copy_in(d, base);
                auto wd = multi_words(d, W[0], apply); void* pd[] = {wd.data()};
                launch(fSplit, T, 4, 256, 0, pd);
                launch(v.f, (324 + v.W * v.R - 1) / (v.W * v.R), dgy(T, v.TP), v.W * 32, dshared(T, v.NB, v.TP), pd);
                launch(fUp, 160, 1, 256, 0, pd);
                CU(cuStreamSynchronize(g_s));
                char tag[96]; snprintf(tag, sizeof tag, "gr_down %s T=%d apply=%d", v.name, T, apply);
                bool ok = gr_compare(tag, a, d);
                printf("RESULT gr_down_exact %s T=%d apply=%d ok=%d\n", v.name, T, apply, ok);
            }
        }
    }
    for (int T : {4, 6, 8}) {
        GrState s; gr_alloc(s, T);
        std::vector<float> rh((size_t)T * 10240); for (auto& v : rh) v = rndf() * 3; s.R.put(rh.data(), rh.size() * 4);
        std::vector<std::vector<uint64_t>> ws(NS);
        for (int i = 0; i < NS; ++i) ws[i] = multi_words(s, W[i], false);
        double t0 = time_graph([&](int i) { void* p[] = {ws[i % NS].data()}; launch(fStaged, 41, 1, 256, T * 2 * 1280 * 4, p); }, 96);
        printf("RESULT gr_down_time T=%d old_staged us=%.3f\n", T, t0);
        for (auto& v : dvs) {
            if (dshared(T, v.NB, v.TP) > 99 * 1024) continue;
            double t = time_graph([&](int i) { void* p[] = {ws[i % NS].data()}; launch(v.f, (324 + v.W * v.R - 1) / (v.W * v.R), dgy(T, v.TP), v.W * 32, dshared(T, v.NB, v.TP), p); }, 96);
            printf("RESULT gr_down_time T=%d %s us=%.3f\n", T, v.name, t);
        }
    }
    // timing (T=4): cold weights rotating over NS sets
    for (int T : {4, 6}) {
        GrState s; gr_alloc(s, T);
        std::vector<float> rh((size_t)T * 10240); for (auto& v : rh) v = rndf() * 3; s.R.put(rh.data(), rh.size() * 4);
        std::vector<std::vector<uint64_t>> ws(NS);
        for (int i = 0; i < NS; ++i) ws[i] = multi_words(s, W[i], false);
        unsigned shared = T * 2 * 1280 * 4;
        auto run = [&](const char* name, std::function<void(int)> f) { double t = time_graph(f, 96); printf("RESULT gr_time T=%d %s us_per_call=%.3f\n", T, name, t); };
        run("old_split", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(fSplit, T, 4, 256, 0, p); });
        run("old_staged_down", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(fStaged, 41, 1, 256, shared, p); });
        run("old_up", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(fUp, 160, 1, 256, 0, p); });
        run("old_chain", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(fSplit, T, 4, 256, 0, p); launch(fStaged, 41, 1, 256, shared, p); launch(fUp, 160, 1, 256, 0, p); });
        run("new_split", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(nSplit, T, 4, 256, 0, p); });
        run("new_up16", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(nUp16, 160, 1, 256, 0, p); });
        run("new_up8", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(nUp8, 320, 1, 256, 0, p); });
        run("new_split+old_down+new_up16", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(nSplit, T, 4, 256, 0, p); launch(fStaged, 41, 1, 256, shared, p); launch(nUp16, 160, 1, 256, 0, p); });
        run("new_split+old_down+new_up8", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(nSplit, T, 4, 256, 0, p); launch(fStaged, 41, 1, 256, shared, p); launch(nUp8, 320, 1, 256, 0, p); });
        {
            // the shipped chain: split + tiled down + up8 (the prefetching split variant of job p33 measured 20.7 us for the split alone and was dropped)
            CUfunction nDown = get_fn(mChain, "chain_gr_down_t2w8_nb4");
            unsigned dsh = 4 * std::min(2, T) * 5120, gy = (T + 1) / 2;
            CUfunction nDownW8 = get_fn(mChain, "chain_gr_down_w8_nb3");
            CU(cuFuncSetAttribute(nDownW8, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024));
            run("new_split+w8_nb3+new_up8", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(nSplit, T, 4, 256, 0, p); launch(nDownW8, 41, 1, 256, 3 * T * 5120, p); launch(nUp8, 320, 1, 256, 0, p); });
            run("new_split+t2w8+new_up8", [&](int i) { void* p[] = {ws[i % NS].data()}; launch(nSplit, T, 4, 256, 0, p); launch(nDown, 41, gy, 256, dsh, p); launch(nUp8, 320, 1, 256, 0, p); });
        }
    }
}


static void test_qsa() {
    const int nkv = 2, G = 12, HD = 256, cap = 2051, chunks = 33, page = 4, cells = 4096;
    const int pages = cells / page;
    const size_t rows = (size_t)pages * nkv * page;
    std::vector<int8_t> kq(rows * HD), vq(rows * HD); std::vector<uint16_t> ks(rows * 4), vs(rows * 4);
    for (auto& v : kq) v = (int8_t)(rnd() & 0xff); for (auto& v : vq) v = (int8_t)(rnd() & 0xff);
    auto half_bits = [](float f) { // IEEE half conversion (round to nearest even), normal range only
        uint32_t u; memcpy(&u, &f, 4); uint32_t sign = (u >> 16) & 0x8000; int e = ((u >> 23) & 0xff) - 127 + 15; uint32_t m = (u >> 13) & 0x3ff;
        return (uint16_t)(sign | (e << 10) | m); };
    for (auto& v : ks) v = half_bits(0.001f + 0.01f * fabsf(rndf())); for (auto& v : vs) v = half_bits(0.001f + 0.01f * fabsf(rndf()));
    std::vector<int32_t> table(pages); for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 3) % pages;  // a permutation of pages (7 coprime to 1024)
    table[5] = -1;  // one unresident block (masked cells)
    Dev dkq, dvq, dks, dvs, dtab; dkq.alloc(kq.size()); dvq.alloc(vq.size()); dks.alloc(ks.size() * 2); dvs.alloc(vs.size() * 2); dtab.alloc(pages * 4);
    dkq.put(kq.data(), kq.size()); dvq.put(vq.data(), vq.size()); dks.put(ks.data(), ks.size() * 2); dvs.put(vs.data(), vs.size() * 2); dtab.put(table.data(), pages * 4);
    CUfunction fo = get_fn(mAttn, "leleka_qsa_decode_chunk"), fn = get_fn(mChain, "chain_qsa_decode_chunk");
    for (int T : {1, 4, 6, 8}) {
        for (int n_ids : {cap, 1500, 63, 64, 65}) {
            std::vector<int32_t> ids((size_t)T * cap), step((size_t)T * 4);
            for (int r = 0; r < T; ++r) {
                int pos = cells - 1 - r;
                for (int j = 0; j < cap; ++j) ids[(size_t)r * cap + j] = (j * (pos / cap + 1) + (j % 3)) % cells;
                std::sort(ids.begin() + (size_t)r * cap, ids.begin() + (size_t)(r + 1) * cap);
                step[r * 4] = pos; step[r * 4 + 1] = pos + 1; step[r * 4 + 2] = (pos + 1) / 4; step[r * 4 + 3] = n_ids;
            }
            std::vector<float> qh((size_t)T * nkv * G * HD); for (auto& v : qh) v = rndf();
            size_t stride = (size_t)chunks * 24 * (HD + 2) + 64;
            Dev q, did, dstep, a0, a1; q.alloc(qh.size() * 4); did.alloc(ids.size() * 4); dstep.alloc(step.size() * 4); a0.alloc(stride * 4 * T); a1.alloc(stride * 4 * T);
            q.put(qh.data(), qh.size() * 4); did.put(ids.data(), ids.size() * 4); dstep.put(step.data(), step.size() * 4);
            int nk = nkv, ps = page, nch = chunks, cp = cap; float scale = 1.0f / sqrtf(256.0f); long long st = (long long)stride;
            auto mk = [&](Dev& acc, void** a, CUdeviceptr* pm, CUdeviceptr* pl) {
                *pm = acc.p + (uint64_t)chunks * 24 * HD * 4; *pl = *pm + (uint64_t)chunks * 24 * 4;
                a[0] = &q.p; a[1] = &dkq.p; a[2] = &dvq.p; a[3] = &dks.p; a[4] = &dvs.p; a[5] = &dtab.p; a[6] = &did.p; a[7] = &dstep.p; a[8] = &nk; a[9] = &ps; a[10] = &scale;
                a[11] = &acc.p; a[12] = pm; a[13] = pl; a[14] = &nch; a[15] = &cp; a[16] = &st; };
            void *pa0[17], *pa1[17]; CUdeviceptr m0, l0, m1, l1; mk(a0, pa0, &m0, &l0); mk(a1, pa1, &m1, &l1);
            auto go = [&](CUfunction f, void** a) { CU(cuLaunchKernel(f, chunks, nkv, T, 256, 1, 1, 0, g_s, a, nullptr)); };
            go(fo, pa0); go(fn, pa1);
            CU(cuStreamSynchronize(g_s));
            // compare every scratch word that the kernel writes (the whole region it owns: acc, m, l per row)
            bool ok = true; char tag[64]; snprintf(tag, sizeof tag, "qsa T=%d n_ids=%d", T, n_ids);
            ok &= same(tag, a0.get(), a1.get());
            if (n_ids == cap) {
                double to = time_graph([&](int) { go(fo, pa0); }, 60);
                double tn = time_graph([&](int) { go(fn, pa1); }, 60);
                printf("RESULT qsa_chunk T=%d n_ids=%d ok=%d old_us=%.3f new_us=%.3f\n", T, n_ids, ok, to, tn);
            } else printf("RESULT qsa_chunk_exact T=%d n_ids=%d ok=%d\n", T, n_ids, ok);
        }
    }
    // MTP form: 512 chunks sized for the whole context; the merge over the used chunks only
    {
        const int chunks512 = 512;
        CUfunction mo = get_fn(mAttn, "leleka_qsa_decode_merge"), mn = get_fn(mChain, "chain_qsa_decode_merge_n");
        for (int n_ids : {2051, 1500, 64, 65, 3000, 1}) {
            const int T = 1;
            std::vector<int32_t> ids((size_t)32768);
            for (int j = 0; j < 32768; ++j) ids[j] = j % cells;
            std::vector<int32_t> step = {cells - 1, cells, cells / 4, n_ids};
            std::vector<float> qh((size_t)T * nkv * G * HD); for (auto& v : qh) v = rndf();
            size_t stride = (size_t)chunks512 * 24 * (HD + 2) + 64;
            Dev q, did, dstep, a0, at0, at1; q.alloc(qh.size() * 4); did.alloc(ids.size() * 4); dstep.alloc(16); a0.alloc(stride * 4); at0.alloc(24 * HD * 4); at1.alloc(24 * HD * 4);
            q.put(qh.data(), qh.size() * 4); did.put(ids.data(), ids.size() * 4); dstep.put(step.data(), 16);
            int nk = nkv, ps = page, nch = chunks512, cp = 32768; float scale = 1.0f / 16.0f; long long st = (long long)stride;
            CUdeviceptr pm = a0.p + (uint64_t)chunks512 * 24 * HD * 4, pl = pm + (uint64_t)chunks512 * 24 * 4;
            void* pa[17] = {&q.p, &dkq.p, &dvq.p, &dks.p, &dvs.p, &dtab.p, &did.p, &dstep.p, &nk, &ps, &scale, &a0.p, &pm, &pl, &nch, &cp, &st};
            CU(cuLaunchKernel(fo, chunks512, nkv, 1, 256, 1, 1, 0, g_s, pa, nullptr));
            void* m0[] = {&a0.p, &pm, &pl, &nch, &at0.p, &st};
            void* m1[] = {&a0.p, &pm, &pl, &nch, &at1.p, &st, &dstep.p};
            CU(cuLaunchKernel(mo, 24, 1, 1, 256, 1, 1, 0, g_s, m0, nullptr));
            CU(cuLaunchKernel(mn, 24, 1, 1, 256, 1, 1, 0, g_s, m1, nullptr));
            CU(cuStreamSynchronize(g_s));
            char tag[64]; snprintf(tag, sizeof tag, "qsa merge512 n_ids=%d", n_ids);
            bool ok = same(tag, at0.get(), at1.get());
            double to = time_graph([&](int) { CU(cuLaunchKernel(mo, 24, 1, 1, 256, 1, 1, 0, g_s, m0, nullptr)); }, 100);
            double tn = time_graph([&](int) { CU(cuLaunchKernel(mn, 24, 1, 1, 256, 1, 1, 0, g_s, m1, nullptr)); }, 100);
            printf("RESULT qsa_merge512 n_ids=%d ok=%d old_us=%.3f new_us=%.3f\n", n_ids, ok, to, tn);
        }
    }

}

static void test_tiny() {
    const char* eSwi = "_ZN6strata7kernels65_GLOBAL__N__a184a76c_28_mtp_original_full_head_iq_cu_934c6f21_28421swiglu_entries_kernelEPKfS3_Pfx";
    const char* eQ = "_ZN6strata7kernels65_GLOBAL__N__a184a76c_28_mtp_original_full_head_iq_cu_934c6f21_28420quantize_q8_1_kernelEPKfP10block_q8_1x";
    const char* eSig = "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f34native_scalar_sigmoid_multi_kernelEPf";
    const char* eScale = "_ZN6strata7kernels60_GLOBAL__N__f559df67_27_mtp_original_full_shared_cu_0708558f17scale_rows_kernelEPfPKfi";
    CUfunction fSwi = get_fn(mIq, eSwi), fQ = get_fn(mIq, eQ), fSig = get_fn(mShared, eSig), fScale = get_fn(mShared, eScale);
    CUfunction nSQ = get_fn(mChain, "chain_swiglu_quant_kernel"), nSS = get_fn(mChain, "chain_scale_rows_sigmoid_kernel");
    for (int cap : {10, 40, 80}) {
        long long nh = (long long)cap * 640;
        std::vector<float> gh(nh), uh(nh); for (auto& v : gh) v = rndf() * 8; for (auto& v : uh) v = rndf() * 3;
        // include exact zeros and tiny values to hit the amax == 0 branch
        for (int i = 0; i < 64 && i < nh; ++i) { gh[i] = 0.0f; uh[i] = 0.0f; }
        Dev g, u, h0, h1, q0, q1; g.alloc(nh * 4); u.alloc(nh * 4); h0.alloc(nh * 4); h1.alloc(nh * 4); q0.alloc(nh / 32 * 36); q1.alloc(nh / 32 * 36);
        g.put(gh.data(), nh * 4); u.put(uh.data(), nh * 4);
        unsigned grid = (unsigned)((nh + 255) / 256);
        { void* a[] = {&g.p, &u.p, &h0.p, &nh}; launch(fSwi, grid, 1, 256, 0, a); }
        { void* a[] = {&h0.p, &q0.p, &nh}; launch(fQ, grid, 1, 256, 0, a); }
        { void* a[] = {&g.p, &u.p, &h1.p, &q1.p, &nh}; launch(nSQ, grid, 1, 256, 0, a); }
        CU(cuStreamSynchronize(g_s));
        bool ok = same("swiglu_quant h", h0.get(), h1.get()) & same("swiglu_quant q", q0.get(), q1.get());
        if (!ok) { auto a = h0.get(), b = h1.get(); int shown = 0; for (long long i = 0; i < nh && shown < 4; ++i) { float x, y; memcpy(&x, &a[4 * i], 4); memcpy(&y, &b[4 * i], 4); if (memcmp(&x, &y, 4)) { printf("  diag h[%lld]: old %.9g new %.9g (g=%.9g up=%.9g)\n", i, x, y, gh[i], uh[i]); ++shown; } } }
        double to = time_graph([&](int) { void* a[] = {&g.p, &u.p, &h0.p, &nh}; launch(fSwi, grid, 1, 256, 0, a); void* b[] = {&h0.p, &q0.p, &nh}; launch(fQ, grid, 1, 256, 0, b); }, 200);
        double tn = time_graph([&](int) { void* a[] = {&g.p, &u.p, &h1.p, &q1.p, &nh}; launch(nSQ, grid, 1, 256, 0, a); }, 200);
        printf("RESULT swiglu_quant cap=%d ok=%d old_us=%.3f new_us=%.3f\n", cap, ok, to, tn);
    }
    for (int T : {1, 2, 4, 6, 8}) {
        const int n = 2560;
        std::vector<float> oh((size_t)T * n), gh(T); for (auto& v : oh) v = rndf(); for (auto& v : gh) v = rndf() * 6;
        Dev o0, o1, g0, g1; o0.alloc(4 * T * n); o1.alloc(4 * T * n); g0.alloc(4 * 16); g1.alloc(4 * 16);
        o0.put(oh.data(), 4 * T * n); o1.put(oh.data(), 4 * T * n); g0.put(gh.data(), 4 * T); g1.put(gh.data(), 4 * T);
        int nn = n;
        { void* a[] = {&g0.p}; launch(fSig, 1, 1, T, 0, a); void* b[] = {&o0.p, &g0.p, &nn}; launch(fScale, (n + 127) / 128, T, 128, 0, b); }
        { void* a[] = {&o1.p, &g1.p, &nn}; launch(nSS, (n + 127) / 128, T, 128, 0, a); }
        CU(cuStreamSynchronize(g_s));
        bool ok = same("scale_sigmoid out", o0.get(), o1.get());
        double to = time_graph([&](int) { void* a[] = {&g0.p}; launch(fSig, 1, 1, T, 0, a); void* b[] = {&o0.p, &g0.p, &nn}; launch(fScale, (n + 127) / 128, T, 128, 0, b); }, 200);
        double tn = time_graph([&](int) { void* a[] = {&o1.p, &g1.p, &nn}; launch(nSS, (n + 127) / 128, T, 128, 0, a); }, 200);
        printf("RESULT scale_sigmoid T=%d ok=%d old_us=%.3f new_us=%.3f\n", T, ok, to, tn);
    }
}

struct SamplerParamsH {  // strata::kernels::SamplerParams (64 bytes)
    int top_k = 20; float top_p = 0.95f, min_p = 0.0f, temperature = 1.0f; int min_keep = 1, penalty_last_n = 0;
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f; uint64_t seed = 0, counter = 0; bool greedy = false;
};
static_assert(sizeof(SamplerParamsH) == 64, "SamplerParams ABI");

static void test_sampler() {
    CUfunction fo = get_fn(mSampler, "sampler_greedy_kernel"), fn = get_fn(mChain, "chain_sampler_greedy_kernel");
    CUfunction po = get_fn(mMtpVerify, "mtp_full_row_top_prob_kernel"), pn = get_fn(mChain, "chain_row_top_prob_kernel");
    for (int V : {248320, 106299}) {
        for (int T : {1, 4, 8}) {
            for (int variant = 0; variant < 3; ++variant) {  // 0: random, 1: heavy ties, 2: with a penalty history
                std::vector<float> lh((size_t)T * V);
                for (auto& v : lh) v = rndf() * 10;
                if (variant == 1) for (auto& v : lh) v = floorf(v * 2.0f) / 2.0f;  // many equal maxima
                Dev l, o0, o1, hist; l.alloc(lh.size() * 4); o0.alloc(64); o1.alloc(64); hist.alloc((size_t)T * 64 * 4);
                l.put(lh.data(), lh.size() * 4);
                std::vector<int32_t> hh((size_t)T * 64, -1);
                SamplerParamsH p; p.greedy = true; p.temperature = 0.0f;
                int hlen = 0, last_n = 0;
                if (variant == 2) {
                    hlen = 64; last_n = 64; p.penalty_last_n = 64; p.penalty_repeat = 1.3f; p.penalty_freq = 0.1f; p.penalty_present = 0.2f;
                    for (int t = 0; t < T; ++t) {  // history = the top few candidates of the row so the penalty changes the pick
                        std::vector<int> idx(V); for (int i = 0; i < V; ++i) idx[i] = i;
                        std::partial_sort(idx.begin(), idx.begin() + 40, idx.end(), [&](int a, int b) { return lh[(size_t)t * V + a] > lh[(size_t)t * V + b]; });
                        for (int j = 0; j < 40; ++j) hh[(size_t)t * 64 + j] = idx[j];
                        for (int j = 40; j < 64; ++j) hh[(size_t)t * 64 + j] = (int)(rnd() % V);
                    }
                    hist.put(hh.data(), hh.size() * 4);
                }
                CUdeviceptr hp = variant == 2 ? hist.p : 0;
                unsigned shared = variant == 2 ? (unsigned)(((V + 31) / 32) * 4) : 0;
                int pm = last_n, pl = last_n, vv = V, hl = hlen;
                void* a0[] = {&l.p, &vv, &hp, &hl, &p, &pm, &pl, &o0.p};
                void* a1[] = {&l.p, &vv, &hp, &hl, &p, &pm, &pl, &o1.p};
                launch(fo, T, 1, 1024, shared, a0); launch(fn, T, 1, 1024, shared, a1);
                CU(cuStreamSynchronize(g_s));
                char tag[64]; snprintf(tag, sizeof tag, "sampler V=%d T=%d variant=%d", V, T, variant);
                bool ok = same(tag, o0.get(), o1.get());
                if (!ok) { auto a = o0.get(), b = o1.get(); for (int t = 0; t < T; ++t) { int32_t x, y; memcpy(&x, &a[4 * t], 4); memcpy(&y, &b[4 * t], 4); if (x != y) printf("  diag row %d: old idx %d (logit %.9g) new idx %d (logit %.9g)\n", t, x, lh[(size_t)t * V + x], y, lh[(size_t)t * V + y]); } }
                double to = time_graph([&](int) { launch(fo, T, 1, 1024, shared, a0); }, 50);
                double tn = time_graph([&](int) { launch(fn, T, 1, 1024, shared, a1); }, 50);
                printf("RESULT sampler_greedy V=%d T=%d variant=%d ok=%d old_us=%.3f new_us=%.3f\n", V, T, variant, ok, to, tn);
                if (variant == 0) {
                    Dev ids, pr0, pr1; ids.alloc(64); pr0.alloc(64); pr1.alloc(64);
                    std::vector<int32_t> idh(16); for (int t = 0; t < T; ++t) idh[t] = (int)(rnd() % V);
                    ids.put(idh.data(), 64);
                    void* b0[] = {&l.p, &vv, &ids.p, &pr0.p}; void* b1[] = {&l.p, &vv, &ids.p, &pr1.p};
                    launch(po, T, 1, 1024, 0, b0); launch(pn, T, 1, 1024, 0, b1);
                    CU(cuStreamSynchronize(g_s));
                    snprintf(tag, sizeof tag, "row_top_prob V=%d T=%d", V, T);
                    bool ok2 = same(tag, pr0.get(), pr1.get());
                    double t0 = time_graph([&](int) { launch(po, T, 1, 1024, 0, b0); }, 50);
                    double t1 = time_graph([&](int) { launch(pn, T, 1, 1024, 0, b1); }, 50);
                    printf("RESULT row_top_prob V=%d T=%d ok=%d old_us=%.3f new_us=%.3f\n", V, T, ok2, t0, t1);
                }
            }
        }
    }
}

static void test_qsaprof(const std::string& dir) {
    CUmodule m = load_module(dir + "/qsa_prof.ptx");
    CUfunction f = get_fn(m, "qsa_chunk_prof");
    const int nkv = 2, G = 12, HD = 256, cap = 2051, chunks = 33, page = 4, cells = 4096;
    const int pages = cells / page; const size_t rows = (size_t)pages * nkv * page;
    std::vector<int8_t> kq(rows * HD), vq(rows * HD); std::vector<uint16_t> ks(rows * 4, 0x2c00), vs(rows * 4, 0x2c00);
    for (auto& v : kq) v = (int8_t)(rnd() & 0xff); for (auto& v : vq) v = (int8_t)(rnd() & 0xff);
    std::vector<int32_t> table(pages); for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 3) % pages;
    Dev dkq, dvq, dks, dvs, dtab, stamps; dkq.alloc(kq.size()); dvq.alloc(vq.size()); dks.alloc(ks.size() * 2); dvs.alloc(vs.size() * 2); dtab.alloc(pages * 4); stamps.alloc(64);
    dkq.put(kq.data(), kq.size()); dvq.put(vq.data(), vq.size()); dks.put(ks.data(), ks.size() * 2); dvs.put(vs.data(), vs.size() * 2); dtab.put(table.data(), pages * 4);
    for (int T : {1, 4}) {
        std::vector<int32_t> ids((size_t)T * cap), step((size_t)T * 4);
        for (int r = 0; r < T; ++r) { for (int j = 0; j < cap; ++j) ids[(size_t)r * cap + j] = (j * 2 + (j % 3)) % cells; std::sort(ids.begin() + (size_t)r * cap, ids.begin() + (size_t)(r + 1) * cap); step[r * 4] = cells - 1; step[r * 4 + 1] = cells; step[r * 4 + 2] = cells / 4; step[r * 4 + 3] = cap; }
        std::vector<float> qh((size_t)T * nkv * G * HD); for (auto& v : qh) v = rndf();
        size_t stride = (size_t)chunks * 24 * (HD + 2) + 64;
        Dev q, did, dstep, a0; q.alloc(qh.size() * 4); did.alloc(ids.size() * 4); dstep.alloc(step.size() * 4); a0.alloc(stride * 4 * T);
        q.put(qh.data(), qh.size() * 4); did.put(ids.data(), ids.size() * 4); dstep.put(step.data(), step.size() * 4);
        int nk = nkv, ps = page, nch = chunks, cp = cap; float scale = 1.0f / 16.0f; long long st = (long long)stride;
        CUdeviceptr pm = a0.p + (uint64_t)chunks * 24 * HD * 4, pl = pm + (uint64_t)chunks * 24 * 4;
        void* a[] = {&stamps.p, &q.p, &dkq.p, &dvq.p, &dks.p, &dvs.p, &dtab.p, &did.p, &dstep.p, &nk, &ps, &scale, &a0.p, &pm, &pl, &nch, &cp, &st};
        for (int rep = 0; rep < 3; ++rep) { CU(cuLaunchKernel(f, chunks, nkv, T, 256, 1, 1, 0, g_s, a, nullptr)); CU(cuStreamSynchronize(g_s)); }
        auto b = stamps.get(); unsigned long long v[4]; memcpy(v, b.data(), 32);
        int clk = 0; cuDeviceGetAttribute(&clk, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, 0);
        printf("RESULT qsa_prof T=%d cycles setup=%llu scores=%llu softmax=%llu values=%llu (SM clock %d kHz: %.2f %.2f %.2f %.2f us)\n", T, v[0], v[1], v[2], v[3], clk,
               v[0] * 1e3 / clk, v[1] * 1e3 / clk, v[2] * 1e3 / clk, v[3] * 1e3 / clk);
    }
}

static void test_grprof(const std::string& dir) {
    CUmodule m = load_module(dir + "/gr_prof.ptx");
    CUfunction f = get_fn(m, "gr_down_prof_w8_nb3");
    CU(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024));
    CUfunction fSplit = get_fn(mGr, "mtp_scalar_gr_split");
    GrWeights W; std::vector<float> nh(10240); for (auto& v : nh) v = 0.5f + fabsf(rndf());
    std::vector<uint16_t> dh((size_t)320 * 10240), uh((size_t)10240 * 320), ih((size_t)4 * 10240);
    for (auto& v : dh) v = bf16_of(rndf() * 0.02f); for (auto& v : uh) v = bf16_of(rndf() * 0.2f); for (auto& v : ih) v = bf16_of(rndf() * 0.02f);
    W.norm.alloc(10240 * 4); W.down.alloc(dh.size() * 2); W.up.alloc(uh.size() * 2); W.inject.alloc(ih.size() * 2);
    W.norm.put(nh.data(), 10240 * 4); W.down.put(dh.data(), dh.size() * 2); W.up.put(uh.data(), uh.size() * 2); W.inject.put(ih.data(), ih.size() * 2);
    for (int T : {4, 6}) {
        GrState s; gr_alloc(s, T);
        std::vector<float> rh((size_t)T * 10240); for (auto& v : rh) v = rndf() * 3; s.R.put(rh.data(), rh.size() * 4);
        auto w = multi_words(s, W, false); void* p0[] = {w.data()};
        Dev st; st.alloc(64); CUdeviceptr stp = st.p; void* p1[] = {w.data(), &stp};
        launch(fSplit, T, 4, 256, 0, p0);
        for (int rep = 0; rep < 3; ++rep) { CU(cuLaunchKernel(f, 41, 1, 1, 256, 1, 1, 3 * T * 5120, g_s, p1, nullptr)); CU(cuStreamSynchronize(g_s)); }
        auto b = st.get(); unsigned long long v[4]; memcpy(v, b.data(), 32);
        int clk = 0; cuDeviceGetAttribute(&clk, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, 0);
        printf("RESULT gr_down_prof T=%d total=%llu wait=%llu compute=%llu sync=%llu cycles (prologue+epilogue=%lld); %.2f / %.2f / %.2f / %.2f us\n", T, v[0], v[1], v[2], v[3],
               (long long)v[0] - (long long)(v[1] + v[2] + v[3]), v[0] * 1e3 / clk, v[1] * 1e3 / clk, v[2] * 1e3 / clk, v[3] * 1e3 / clk);
    }
}

static void test_grdiag(const std::string& dir) {
    CUmodule m = load_module(dir + "/gr_prof.ptx");
    const int NS = 12;
    std::vector<GrWeights> W(NS);
    {
        std::vector<float> nh(10240); for (auto& v : nh) v = 0.5f + fabsf(rndf());
        std::vector<uint16_t> dh((size_t)320 * 10240), uh((size_t)10240 * 320), ih((size_t)4 * 10240);
        for (auto& v : dh) v = bf16_of(rndf() * 0.02f); for (auto& v : uh) v = bf16_of(rndf() * 0.2f); for (auto& v : ih) v = bf16_of(rndf() * 0.02f);
        for (int s = 0; s < NS; ++s) {
            W[s].norm.alloc(10240 * 4); W[s].down.alloc(dh.size() * 2); W[s].up.alloc(uh.size() * 2); W[s].inject.alloc(ih.size() * 2);
            W[s].norm.put(nh.data(), 10240 * 4); W[s].down.put(dh.data(), dh.size() * 2); W[s].up.put(uh.data(), uh.size() * 2); W[s].inject.put(ih.data(), ih.size() * 2);
        }
    }
    for (int T : {4, 6}) {
        GrState s; gr_alloc(s, T);
        std::vector<float> rh((size_t)T * 10240); for (auto& v : rh) v = rndf() * 3; s.R.put(rh.data(), rh.size() * 4);
        std::vector<std::vector<uint64_t>> ws(NS);
        for (int i = 0; i < NS; ++i) ws[i] = multi_words(s, W[i], false);
        const char* names[] = {"m0_full", "m1_no_weight_loads", "m2_no_activations", "m3_neither"};
        for (int d = 0; d < 4; ++d) {
            char nm[32]; snprintf(nm, sizeof nm, "gr_diag_m%d", d);
            CUfunction f = get_fn(m, nm);
            CU(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024));
            double t = time_graph([&](int i) { void* p[] = {ws[i % NS].data()}; launch(f, 41, 1, 256, 3 * T * 5120, p); }, 96);
            printf("RESULT gr_diag T=%d %s us=%.3f\n", T, names[d], t);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: chain_probe PTXDIR [tests...]\n"); return 2; }
    std::string dir = argv[1];
    std::vector<std::string> tests;
    for (int i = 2; i < argc; ++i) tests.push_back(argv[i]);
    if (tests.empty()) tests = {"copy_i32", "copy_rows", "doorbell", "ab", "gr", "qsa", "tiny", "sampler", "qsaprof", "grprof"};
    CU(cuInit(0)); CUdevice dev; CU(cuDeviceGet(&dev, 0)); CUcontext ctx; CU(cuDevicePrimaryCtxRetain(&ctx, dev)); CU(cuCtxSetCurrent(ctx));
    char name[256]; cuDeviceGetName(name, sizeof name, dev);
    int maj, min; cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev); cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    printf("# %s sm_%d%d\n", name, maj, min);
    CU(cuStreamCreate(&g_s, CU_STREAM_NON_BLOCKING));
    mVerify = load_module(dir + "/original_verify.ptx");
    mGr = load_module(dir + "/mtp_original_full_fused_gr.ptx");
    mChain = load_module(dir + "/chain_window.ptx");
    mAttn = load_module(dir + "/mtp_original_full_attention.ptx");
    mIq = load_module(dir + "/mtp_original_full_head_iq.ptx");
    mShared = load_module(dir + "/mtp_original_full_shared.ptx");
    mSampler = load_module(dir + "/native_head_sampler.ptx");
    mMtpVerify = load_module(dir + "/mtp_original_full_verify.ptx");
    for (auto& t : tests) {
        if (t == "copy_i32") test_copy_i32();
        else if (t == "copy_rows") test_copy_rows();
        else if (t == "doorbell") test_doorbell();
        else if (t == "ab") test_ab();
        else if (t == "gr") test_gr();
        else if (t == "qsa") test_qsa();
        else if (t == "tiny") test_tiny();
        else if (t == "sampler") test_sampler();
        else if (t == "qsaprof") test_qsaprof(dir);
        else if (t == "grprof") test_grprof(dir);
        else if (t == "grdiag") test_grdiag(dir);
        else fprintf(stderr, "unknown test %s\n", t.c_str());
    }
    printf("RESULT summary failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
