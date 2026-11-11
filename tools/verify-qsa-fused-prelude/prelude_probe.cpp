// verify-qsa-fused-prelude: model-free probe of the two fused QSA prelude kernels (docs/experiments/verify-qsa-fused-prelude.md).
// Each fused kernel runs next to the literal launches it replaces on real-size random inputs and EVERY output byte is compared:
//   index: [verify_copy_from_mapped_kernel] + n x verify_qsa_append_analytic        (original_verify.ptx, original_verify_qsa.ptx)
//          against leleka_verify_qsa_index_rows                                       (original_verify_window_qsa_index_rows.ptx)
//   kv:    n x mtp_original_append                                                     (mtp_original_kv.ptx)
//          against leleka_verify_qsa_kv_rows                                          (original_verify_window_qsa_kv_rows.ptx)
// Prints "RESULT name key=value" lines and PROBE OK / PROBE FAILED; exit 1 on any difference. Never touches the model.
//   prelude_probe PTXDIR     PTXDIR holds copies of the five .ptx files from crates/cuda-driver/src/
// Build (WSL or the build dir only):  nvcc -O2 -std=c++17 prelude_probe.cpp -lcuda -o prelude_probe
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(r_, &s_); fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, s_ ? s_ : "?"); exit(2); } } while (0)

static int g_fail = 0;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)(g_rng >> 16); }
static float rndf() { return (float)(rnd() & 0xffffff) / 16777216.0f * 2.0f - 1.0f; }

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
    if (cuModuleLoadDataEx(&m, s.data(), 2, opt, val) != CUDA_SUCCESS) { fprintf(stderr, "load %s failed: %s\n", p.c_str(), log); exit(2); }
    return m;
}
static CUfunction get_fn(CUmodule m, const char* name) {
    CUfunction f;
    if (cuModuleGetFunction(&f, m, name) != CUDA_SUCCESS) { fprintf(stderr, "no entry %s\n", name); exit(2); }
    return f;
}
struct Dev {
    CUdeviceptr p = 0; size_t n = 0;
    void alloc(size_t bytes) { n = bytes; CU(cuMemAlloc(&p, bytes ? bytes : 1)); CU(cuMemsetD8(p, 0, bytes ? bytes : 1)); }
    void put(const void* h, size_t bytes) { CU(cuMemcpyHtoD(p, h, bytes)); }
    std::vector<uint8_t> get() const { std::vector<uint8_t> v(n); CU(cuMemcpyDtoH(v.data(), p, n)); return v; }
};
static bool same(const char* what, const Dev& a, const Dev& b) {
    std::vector<uint8_t> x = a.get(), y = b.get();
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < x.size(); ++i) if (x[i] != y[i]) { if (first == (size_t)-1) first = i; ++bad; }
    if (bad) { printf("MISMATCH %s: %zu of %zu bytes differ (first at %zu)\n", what, bad, x.size(), first); g_fail++; return false; }
    return true;
}
static CUstream g_s;
static void launch(CUfunction f, unsigned gx, unsigned gy, unsigned bx, void** args) {
    CU(cuLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, g_s, args, nullptr));
}

constexpr int D = 128, T = 8, MAX_CELLS = 64 * 4;

// ---- indexer rows
struct IndexArgs {
    uint64_t raw, step, tail, dead, pooled, block_pos, gamma, mtab, snapshot, rows, max_cells;
    float epsilon, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, pad;
};
struct Rope { float theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale; };
struct IndexSet { Dev tail, dead, pooled, bpos, snap; };

static void index_literal(IndexSet& s, Dev& raw, Dev& step, Dev& gam, bool snapshot, int rows, CUfunction app, CUfunction cpy, const Rope& r) {
    if (snapshot) {
        CUdeviceptr dst = s.snap.p, src = s.tail.p; int64_t n4 = 96;
        void* ac[] = {&dst, &src, &n4};
        launch(cpy, 1, 1, 256, ac);
    }
    for (int row = 0; row < rows; ++row) {
        CUdeviceptr rw = raw.p + (size_t)row * D * 4, pd = step.p + (size_t)row * 16, gm = gam.p, tl = s.tail.p, dd = s.dead.p, po = s.pooled.p, bp = s.bpos.p, mt = 0, rc = 0, rs = 0;
        int pb = 0, mc = MAX_CELLS, rm = 0; float e = 1e-6f, th = r.theta_scale, fs = r.freq_scale, cl = r.corr_low, ch = r.corr_high, ex = r.ext_factor, ms = r.mscale;
        void* aa[] = {&rw, &pd, &pb, &gm, &e, &tl, &dd, &po, &bp, &mc, &th, &fs, &cl, &ch, &ex, &ms, &mt, &rc, &rs, &rm};
        launch(app, 1, 1, 256, aa);
    }
}
static void index_fused(IndexSet& s, Dev& raw, Dev& step, Dev& gam, bool snapshot, int rows, CUfunction fused, const Rope& r) {
    IndexArgs a;
    memset(&a, 0, sizeof a);
    a.raw = raw.p; a.step = step.p; a.tail = s.tail.p; a.dead = s.dead.p; a.pooled = s.pooled.p; a.block_pos = s.bpos.p; a.gamma = gam.p;
    a.mtab = 0; a.snapshot = snapshot ? s.snap.p : 0; a.rows = rows; a.max_cells = MAX_CELLS;
    a.epsilon = 1e-6f; a.theta_scale = r.theta_scale; a.freq_scale = r.freq_scale; a.corr_low = r.corr_low; a.corr_high = r.corr_high; a.ext_factor = r.ext_factor; a.mscale = r.mscale;
    void* af[] = {&a};
    launch(fused, 1, 1, 256, af);
}
static void test_index(CUmodule mo, CUmodule mq, CUmodule mf) {
    CUfunction app = get_fn(mq, "verify_qsa_append_analytic"), cpy = get_fn(mo, "verify_copy_from_mapped_kernel"), fused = get_fn(mf, "leleka_verify_qsa_index_rows");
    const size_t pooled_bytes = (size_t)(MAX_CELLS / 4 + 2) * D * 4;
    const Rope ropes[] = {{0.7f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}, {0.8409f, 0.25f, 1.0f, 20.0f, 1.0f, 1.1f}, {0.9f, 0.5f, 2.0f, 30.0f, 0.5f, 1.3f}};
    const int p0s[] = {0, 1, 2, 3, 4, 5, 7, 8, 37, 100, 101, 102, 103, 252};
    IndexSet a, b; Dev raw, step, gam;
    for (IndexSet* s : {&a, &b}) { s->tail.alloc(1536); s->dead.alloc(512); s->pooled.alloc(pooled_bytes); s->bpos.alloc(16); s->snap.alloc(1536); }
    raw.alloc((size_t)T * D * 4); step.alloc((size_t)T * 16); gam.alloc(512);
    int cases = 0;
    for (int seed = 0; seed < 120; ++seed) {
        const Rope r = ropes[seed % 3];
        const int rows = 1 + (int)(rnd() % T);
        const bool snapshot = seed % 5 != 4;
        std::vector<float> hraw((size_t)T * D), hg(D), ts(384), ds(128), ps(pooled_bytes / 4);
        for (auto& x : hraw) x = rndf() * 2.0f;
        for (auto& x : hg) x = rndf() + 1.2f;
        for (auto& x : ts) x = rndf();
        for (auto& x : ds) x = rndf();
        for (auto& x : ps) x = rndf();
        int32_t st[T * 4] = {};
        const int p0 = p0s[seed % 14];
        for (int row = 0; row < T; ++row) st[row * 4] = p0 + row;
        if (seed % 7 == 6) st[2 * 4] = -1;                  // a skipped row
        if (seed % 11 == 10) st[1 * 4] = MAX_CELLS + 5;      // beyond the cells
        raw.put(hraw.data(), hraw.size() * 4); step.put(st, sizeof st); gam.put(hg.data(), 512);
        int32_t bp0[4] = {-1, 0, 0, 0};
        for (IndexSet* s : {&a, &b}) { s->tail.put(ts.data(), 1536); s->dead.put(ds.data(), 512); s->pooled.put(ps.data(), pooled_bytes); s->bpos.put(bp0, 16); CU(cuMemsetD8(s->snap.p, 0, 1536)); }
        index_literal(a, raw, step, gam, snapshot, rows, app, cpy, r);
        index_fused(b, raw, step, gam, snapshot, rows, fused, r);
        CU(cuStreamSynchronize(g_s));
        char w[96];
        snprintf(w, sizeof w, "index seed %d tail", seed); same(w, a.tail, b.tail);
        snprintf(w, sizeof w, "index seed %d dead", seed); same(w, a.dead, b.dead);
        snprintf(w, sizeof w, "index seed %d pooled", seed); same(w, a.pooled, b.pooled);
        snprintf(w, sizeof w, "index seed %d block_pos", seed); same(w, a.bpos, b.bpos);
        snprintf(w, sizeof w, "index seed %d snapshot", seed); same(w, a.snap, b.snap);
        ++cases;
    }
    printf("RESULT index cases=%d\n", cases);
}

// ---- K/V rows
struct KvArgs {
    uint64_t k_q, v_q, k_scale, v_scale, table, host_k_q, host_v_q, host_k_scale, host_v_scale, step, kcur, vcur;
    int32_t kv_heads, head_dim, page_size, step_stride, cur_stride, rows;
};
constexpr int NKV = 2, HD = 256, PAGE = 4, BLOCKS = 64, SLOTS = 24;
struct KvSet { Dev k_q, v_q, k_scale, v_scale, host_k_q, host_v_q, host_k_scale, host_v_scale; };

static void test_kv(CUmodule mk, CUmodule mf) {
    CUfunction app = get_fn(mk, "mtp_original_append"), fused = get_fn(mf, "leleka_verify_qsa_kv_rows");
    const size_t pool = (size_t)SLOTS * NKV * PAGE * HD, scales = (size_t)SLOTS * NKV * PAGE * (HD / 64) * 2;
    const size_t hpool = (size_t)BLOCKS * NKV * PAGE * HD, hscales = (size_t)BLOCKS * NKV * PAGE * (HD / 64) * 2;
    KvSet a, b; Dev table, step, kcur, vcur;
    for (KvSet* s : {&a, &b}) { s->k_q.alloc(pool); s->v_q.alloc(pool); s->k_scale.alloc(scales); s->v_scale.alloc(scales); s->host_k_q.alloc(hpool); s->host_v_q.alloc(hpool); s->host_k_scale.alloc(hscales); s->host_v_scale.alloc(hscales); }
    table.alloc(BLOCKS * 4); step.alloc((size_t)T * 16); kcur.alloc((size_t)T * NKV * HD * 4); vcur.alloc((size_t)T * NKV * HD * 4);
    int cases = 0;
    for (int seed = 0; seed < 120; ++seed) {
        const int rows = 1 + (int)(rnd() % T);
        std::vector<int32_t> tab(BLOCKS);
        for (int i = 0; i < BLOCKS; ++i) tab[i] = (i % 3 == 2) ? -1 : (i % SLOTS);   // some blocks not resident
        std::vector<float> hk((size_t)T * NKV * HD), hv(hk.size());
        const float mag = (seed % 4 == 0) ? 1e-3f : (seed % 4 == 1 ? 1.0f : (seed % 4 == 2 ? 300.0f : 0.0f));
        for (auto& x : hk) x = rndf() * mag;
        for (auto& x : hv) x = rndf() * mag * ((rnd() & 7) == 0 ? 0.0f : 1.0f);
        const int p0 = (int)(rnd() % (BLOCKS * PAGE - T));
        int32_t st[T * 4] = {};
        for (int row = 0; row < T; ++row) st[row * 4] = p0 + row;
        table.put(tab.data(), BLOCKS * 4); step.put(st, sizeof st); kcur.put(hk.data(), hk.size() * 4); vcur.put(hv.data(), hv.size() * 4);
        for (KvSet* s : {&a, &b}) for (Dev* d : {&s->k_q, &s->v_q, &s->k_scale, &s->v_scale, &s->host_k_q, &s->host_v_q, &s->host_k_scale, &s->host_v_scale}) CU(cuMemsetD8(d->p, 0, d->n));
        for (int row = 0; row < rows; ++row) {
            CUdeviceptr kq = a.k_q.p, vq = a.v_q.p, ks = a.k_scale.p, vs = a.v_scale.p, tb = table.p, sp = step.p + (size_t)row * 16;
            CUdeviceptr kc = kcur.p + (size_t)row * NKV * HD * 4, vc = vcur.p + (size_t)row * NKV * HD * 4, hkq = a.host_k_q.p, hvq = a.host_v_q.p, hks = a.host_k_scale.p, hvs = a.host_v_scale.p;
            int nkv = NKV, hd = HD, pg = PAGE;
            void* aa[] = {&kq, &vq, &ks, &vs, &tb, &sp, &kc, &vc, &nkv, &hd, &pg, &hkq, &hvq, &hks, &hvs};
            CU(cuLaunchKernel(app, NKV, HD / 64, 2, 64, 1, 1, 0, g_s, aa, nullptr));
        }
        KvArgs f;
        memset(&f, 0, sizeof f);
        f.k_q = b.k_q.p; f.v_q = b.v_q.p; f.k_scale = b.k_scale.p; f.v_scale = b.v_scale.p; f.table = table.p;
        f.host_k_q = b.host_k_q.p; f.host_v_q = b.host_v_q.p; f.host_k_scale = b.host_k_scale.p; f.host_v_scale = b.host_v_scale.p;
        f.step = step.p; f.kcur = kcur.p; f.vcur = vcur.p; f.kv_heads = NKV; f.head_dim = HD; f.page_size = PAGE; f.step_stride = 4; f.cur_stride = NKV * HD; f.rows = rows;
        void* af[] = {&f};
        launch(fused, rows * 2 * NKV, 1, 256, af);
        CU(cuStreamSynchronize(g_s));
        char w[96];
        const struct { const char* n; Dev* x; Dev* y; } cmp[] = {{"k_q", &a.k_q, &b.k_q}, {"v_q", &a.v_q, &b.v_q}, {"k_scale", &a.k_scale, &b.k_scale}, {"v_scale", &a.v_scale, &b.v_scale},
            {"host_k_q", &a.host_k_q, &b.host_k_q}, {"host_v_q", &a.host_v_q, &b.host_v_q}, {"host_k_scale", &a.host_k_scale, &b.host_k_scale}, {"host_v_scale", &a.host_v_scale, &b.host_v_scale}};
        for (const auto& c : cmp) { snprintf(w, sizeof w, "kv seed %d %s", seed, c.n); same(w, *c.x, *c.y); }
        ++cases;
    }
    printf("RESULT kv cases=%d\n", cases);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: prelude_probe PTXDIR\n"); return 2; }
    std::string dir = argv[1];
    CU(cuInit(0));
    CUdevice dev; CU(cuDeviceGet(&dev, 0));
    CUcontext ctx; CU(cuCtxCreate(&ctx, nullptr, 0, dev));
    CU(cuStreamCreate(&g_s, CU_STREAM_NON_BLOCKING));
    CUmodule mo = load_module(dir + "/original_verify.ptx"), mq = load_module(dir + "/original_verify_qsa.ptx"), mk = load_module(dir + "/mtp_original_kv.ptx");
    CUmodule mfi = load_module(dir + "/original_verify_window_qsa_index_rows.ptx"), mfk = load_module(dir + "/original_verify_window_qsa_kv_rows.ptx");
    test_index(mo, mq, mfi);
    test_kv(mk, mfk);
    printf(g_fail ? "PROBE FAILED: %d mismatches\n" : "PROBE OK: every output byte identical\n", g_fail);
    return g_fail ? 1 : 0;
}
