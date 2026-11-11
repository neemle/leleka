// claude/decode-sm120-switches: model-free probe of the sm_120 decode switches. Each switch's PTX (crates/cuda-driver/src/sm120_*.ptx) is run next to the
// kernel of the current window that it replaces, on real-size random inputs, and EVERY output byte is compared; the kernels are also timed inside a CUDA graph
// with cold data. Prints "RESULT name key=value" lines; exits 1 if any comparison differs. Never touches the model.
//   sm120_probe PTXDIR [test ...]          tests: attn gu attn512 down (default: all); PTXDIR holds the sealed Original PTX (mtp_original_full_attention, original_verify_window_moe_experts, mtp_original_full_head_iq) and the sm120_*.ptx
// PTXDIR holds mtp_original_full_attention.ptx (the sealed Original chunk / merge) and sm120_attn_daily.ptx; `down` also needs original_verify_window_moe_experts.ptx and sm120_down_sub16.ptx.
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

// ---------------------------------------------------------------------------------------------------------------
// ATTN_DAILY_MTP: the MTP draft step's attention (one query, 512 chunks sized for the 32,768-cell window): the Original chunk kernel + chain_qsa_decode_merge_n
// (what LELEKA_CHAIN=all runs) against leleka_qsa_decode_chunk_daily + leleka_qsa_decode_merge_v2. Byte comparison of the attention output and timing.
static void test_attn512() {
    CUmodule mAttn = load_module(g_dir + "/mtp_original_full_attention.ptx");
    CUmodule mChain = load_module(g_dir + "/chain_window.ptx");
    CUmodule mNew = load_module(g_dir + "/sm120_attn_daily.ptx");
    const int nkv = 2, G = 12, HD = 256, chunks = 512, cap = 32768, page = 4, cells = 262144 / 4;
    const int pages = cells / page;
    const size_t rows = (size_t)pages * nkv * page;
    std::vector<int8_t> kq(rows * HD), vq(rows * HD); std::vector<uint16_t> ks(rows * 4), vs(rows * 4);
    for (auto& v : kq) v = (int8_t)(rnd() & 0xff);
    for (auto& v : vq) v = (int8_t)(rnd() & 0xff);
    auto half_bits = [](float f) { uint32_t u; memcpy(&u, &f, 4); uint32_t sign = (u >> 16) & 0x8000; int e = ((u >> 23) & 0xff) - 127 + 15; uint32_t m = (u >> 13) & 0x3ff; return (uint16_t)(sign | (e << 10) | m); };
    for (auto& v : ks) v = half_bits(0.001f + 0.01f * fabsf(rndf()));
    for (auto& v : vs) v = half_bits(0.001f + 0.01f * fabsf(rndf()));
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (int32_t)(((int64_t)i * 7 + 3) % pages);
    table[5] = -1; table[pages / 2 + 1] = -1;
    Dev dkq, dvq, dks, dvs, dtab;
    dkq.alloc(kq.size()); dvq.alloc(vq.size()); dks.alloc(ks.size() * 2); dvs.alloc(vs.size() * 2); dtab.alloc(pages * 4);
    dkq.put(kq.data(), kq.size()); dvq.put(vq.data(), vq.size()); dks.put(ks.data(), ks.size() * 2); dvs.put(vs.data(), vs.size() * 2); dtab.put(table.data(), pages * 4);
    CUfunction fo = get_fn(mAttn, "leleka_qsa_decode_chunk"), fn = get_fn(mNew, "leleka_qsa_decode_chunk_daily");
    CUfunction mo = get_fn(mAttn, "leleka_qsa_decode_merge"), mc = get_fn(mChain, "chain_qsa_decode_merge_n"), mn = get_fn(mNew, "leleka_qsa_decode_merge_v2");
    int cases = 0, bad_before = g_fail;
    for (int n_ids : {32768, 30000, 20000, 8192, 2051, 1025, 65, 64, 1}) {
        std::vector<int32_t> ids(cap), step = {cells - 1, cells, cells / 4, n_ids};
        for (int j = 0; j < cap; ++j) ids[j] = (int32_t)(((int64_t)j * 5 + (j % 3)) % cells);
        std::vector<float> qh((size_t)nkv * G * HD); for (auto& v : qh) v = rndf();
        const size_t stride = (size_t)chunks * 24 * (HD + 2) + 64;
        Dev q, did, dstep, a0, a1, o0, o1, o2;
        q.alloc(qh.size() * 4); did.alloc(ids.size() * 4); dstep.alloc(16); a0.alloc(stride * 4); a1.alloc(stride * 4);
        o0.alloc(24 * HD * 4); o1.alloc(24 * HD * 4); o2.alloc(24 * HD * 4);
        q.put(qh.data(), qh.size() * 4); did.put(ids.data(), ids.size() * 4); dstep.put(step.data(), 16);
        int nk = nkv, ps = page, nch = chunks, cp = cap; float scale = 1.0f / 16.0f; long long st = (long long)stride;
        CUdeviceptr pm0 = a0.p + (uint64_t)chunks * 24 * HD * 4, pl0 = pm0 + (uint64_t)chunks * 24 * 4;
        CUdeviceptr pm1 = a1.p + (uint64_t)chunks * 24 * HD * 4, pl1 = pm1 + (uint64_t)chunks * 24 * 4;
        void* pa0[] = {&q.p, &dkq.p, &dvq.p, &dks.p, &dvs.p, &dtab.p, &did.p, &dstep.p, &nk, &ps, &scale, &a0.p, &pm0, &pl0, &nch, &cp, &st};
        void* pa1[] = {&q.p, &dkq.p, &dvq.p, &dks.p, &dvs.p, &dtab.p, &did.p, &dstep.p, &nk, &ps, &scale, &a1.p, &pm1, &pl1, &nch, &cp, &st};
        auto go = [&](CUfunction f, void** a) { CU(cuLaunchKernel(f, chunks, nkv, 1, 256, 1, 1, 0, g_s, a, nullptr)); };
        go(fo, pa0); go(fn, pa1);
        void* m_old[] = {&a0.p, &pm0, &pl0, &nch, &o0.p, &st};
        void* m_chain[] = {&a0.p, &pm0, &pl0, &nch, &o1.p, &st, &dstep.p};
        void* m_v2[] = {&a1.p, &pm1, &pl1, &nch, &dstep.p, &o2.p, &st};
        CU(cuLaunchKernel(mo, 24, 1, 1, 256, 1, 1, 0, g_s, m_old, nullptr));
        CU(cuLaunchKernel(mc, 24, 1, 1, 256, 1, 1, 0, g_s, m_chain, nullptr));
        CU(cuLaunchKernel(mn, 24, 1, 1, 256, 1, 1, 0, g_s, m_v2, nullptr));
        CU(cuStreamSynchronize(g_s));
        char tag[96];
        snprintf(tag, sizeof tag, "attn512 chunk n_ids=%d", n_ids);
        bool ok = same(tag, a0.get(), a1.get());
        snprintf(tag, sizeof tag, "attn512 merge_n vs merge n_ids=%d", n_ids);
        ok &= same(tag, o0.get(), o1.get());
        snprintf(tag, sizeof tag, "attn512 merge_v2 vs merge n_ids=%d", n_ids);
        ok &= same(tag, o0.get(), o2.get());
        ++cases;
        if (n_ids == 32768 || n_ids == 8192 || n_ids == 2051) {
            double to = time_graph([&](int) { go(fo, pa0); }, 30), tn = time_graph([&](int) { go(fn, pa1); }, 30);
            double tmc = time_graph([&](int) { CU(cuLaunchKernel(mc, 24, 1, 1, 256, 1, 1, 0, g_s, m_chain, nullptr)); }, 30);
            double tm2 = time_graph([&](int) { CU(cuLaunchKernel(mn, 24, 1, 1, 256, 1, 1, 0, g_s, m_v2, nullptr)); }, 30);
            printf("RESULT attn512 n_ids=%d ok=%d chunk_old_us=%.3f chunk_new_us=%.3f merge_n_us=%.3f merge_v2_us=%.3f\n", n_ids, ok, to, tn, tmc, tm2);
        }
    }
    printf("RESULT attn512_summary cases=%d byte_mismatches=%d\n", cases, g_fail - bad_before);
}

// ---------------------------------------------------------------------------------------------------------------
// GU_SWIGLU: window_moe_gu_<T> + swiglu_entries_kernel + quantize_q8_1_kernel (sealed Original) against sm120_moe_gu_swiglu_<T>; compares hq (the q8_1 blocks
// the down kernel reads) byte for byte, on random expert blobs (valid fp16 block scales) and random q8_1 activations.
static uint16_t half_of(float f) {  // IEEE half, round to nearest even, normal range only
    uint32_t u; memcpy(&u, &f, 4); uint32_t sign = (u >> 16) & 0x8000; int e = ((u >> 23) & 0xff) - 127 + 15; uint32_t m = (u >> 13) & 0x3ff;
    return (uint16_t)(sign | (e << 10) | m);
}
struct Layout88 { int32_t gu_type, d_type; int64_t n_embd, n_ff; uint64_t gu_row, d_row, up_off, down_off, bytes, tail_off; int32_t had_block, pad; uint64_t d_signs; };
static_assert(sizeof(Layout88) == 88, "upstream NativeExpertLayout");
struct Layout64 { int32_t gu_type, d_type; int64_t n_embd, n_ff; uint64_t gu_row, d_row, up_off, down_off, bytes; };
static_assert(sizeof(Layout64) == 64, "Original NativeExpertLayout");

static void test_gu() {
    CUmodule mOld = load_module(g_dir + "/original_verify_window_moe_experts.ptx");
    CUmodule mIq = load_module(g_dir + "/mtp_original_full_head_iq.ptx");
    CUmodule mNew = load_module(g_dir + "/sm120_gu_swiglu.ptx");
    CUfunction fSwi = get_fn(mIq, "_ZN6strata7kernels65_GLOBAL__N__a184a76c_28_mtp_original_full_head_iq_cu_934c6f21_28421swiglu_entries_kernelEPKfS3_Pfx");
    CUfunction fQ = get_fn(mIq, "_ZN6strata7kernels65_GLOBAL__N__a184a76c_28_mtp_original_full_head_iq_cu_934c6f21_28420quantize_q8_1_kernelEPKfP10block_q8_1x");
    struct T { int ty; int blk; };  // 256-value block bytes (d is the first fp16 of the block)
    const T types[] = {{16, 66}, {17, 74}, {18, 98}, {21, 110}, {22, 82}, {23, 136}};
    const int n_embd = 2560, n_ff = 640, K = 10;
    int cases = 0, bad_before = g_fail;
    for (auto tt : types) {
        const size_t gu_row = (size_t)(n_embd / 256) * tt.blk, up_off = (size_t)n_ff * gu_row, down_off = up_off * 2;
        const size_t d_row = (size_t)(n_ff / 32) * 18;  // a down row (unused by the gate/up kernels)
        const size_t blob_bytes = down_off + (size_t)n_embd * d_row;
        for (int T_rows : {1, 3, 4, 6, 8}) {
            const int cap = T_rows * K;
            // groups: a random subset of 'experts' with random entry counts; entries are (token) rows
            int ng = 1 + (int)(rnd() % (unsigned)std::min(cap, 40));
            if (cases % 5 == 0) ng = std::min(cap, 40);
            std::vector<int32_t> start(ng + 1), tok;
            start[0] = 0;
            for (int g = 0; g < ng; ++g) {
                int c = 1 + (int)(rnd() % 7);
                if (g == ng - 1 && cases % 3 == 0) c = 1;
                c = std::min(c, cap - (int)tok.size() - (ng - 1 - g));
                if (c < 1) c = 1;
                for (int i = 0; i < c; ++i) tok.push_back((int32_t)(rnd() % T_rows));
                start[g + 1] = (int32_t)tok.size();
            }
            const int E = (int)tok.size();
            if (E > cap) continue;
            std::vector<std::vector<uint8_t>> blobs(ng);
            std::vector<Dev> dblob(ng);
            std::vector<uint64_t> ptrs(ng);
            for (int g = 0; g < ng; ++g) {
                blobs[g].resize(blob_bytes);
                for (auto& b : blobs[g]) b = (uint8_t)rnd();
                for (size_t off = 0; off + tt.blk <= down_off; off += tt.blk) { uint16_t h = half_of(0.002f + 0.01f * fabsf(rndf())); memcpy(&blobs[g][off], &h, 2); }
                dblob[g].alloc(blob_bytes); dblob[g].put(blobs[g].data(), blob_bytes); ptrs[g] = dblob[g].p;
            }
            const size_t xrow = 80 * 36;
            std::vector<uint8_t> xq((size_t)T_rows * xrow);
            for (int r = 0; r < T_rows; ++r) for (int b = 0; b < 80; ++b) {
                uint8_t* blk = &xq[(size_t)r * xrow + (size_t)b * 36];
                uint16_t d = half_of(0.01f + 0.02f * fabsf(rndf())), s = half_of(rndf());
                memcpy(blk, &d, 2); memcpy(blk + 2, &s, 2);
                for (int j = 0; j < 32; ++j) blk[4 + j] = (uint8_t)rnd();
            }
            Dev dptr, dstart, dng, dtok, dx, gate, up, h, hq0, hq1;
            const size_t nh = (size_t)cap * n_ff, hqb = (size_t)cap * (n_ff / 32) * 36;
            dptr.alloc(ng * 8); dptr.put(ptrs.data(), ng * 8); dstart.alloc((ng + 1) * 4); dstart.put(start.data(), (ng + 1) * 4);
            int32_t ngi = ng; dng.alloc(4); dng.put(&ngi, 4);
            std::vector<int32_t> tokp(tok); tokp.resize(cap + 8, 0); dtok.alloc(tokp.size() * 4); dtok.put(tokp.data(), tokp.size() * 4);
            dx.alloc(xq.size()); dx.put(xq.data(), xq.size());
            gate.alloc(nh * 4); up.alloc(nh * 4); h.alloc(nh * 4); hq0.alloc(hqb); hq1.alloc(hqb);
            Layout64 l64{tt.ty, 20, n_embd, n_ff, gu_row, d_row, up_off, down_off, blob_bytes};
            Layout88 l88{};
            l88.gu_type = tt.ty; l88.d_type = 20; l88.n_embd = n_embd; l88.n_ff = n_ff; l88.gu_row = gu_row; l88.d_row = d_row;
            l88.up_off = up_off; l88.down_off = down_off; l88.bytes = blob_bytes;
            char nm[64];
            snprintf(nm, sizeof nm, "window_moe_gu_%d", tt.ty); CUfunction fo = get_fn(mOld, nm);
            snprintf(nm, sizeof nm, "sm120_moe_gu_swiglu_%d", tt.ty); CUfunction fn = get_fn(mNew, nm);
            long long nhl = (long long)nh;
            void* a0[] = {&dptr.p, &dstart.p, &dng.p, &dtok.p, &dx.p, &l64, &gate.p, &up.p};
            void* sw[] = {&gate.p, &up.p, &h.p, &nhl};
            void* qa[] = {&h.p, &hq0.p, &nhl};
            void* a1[] = {&dptr.p, &dstart.p, &dng.p, &dtok.p, &dx.p, &l88, &hq1.p};
            auto old_path = [&]() {
                CU(cuLaunchKernel(fo, (2 * n_ff + 7) / 8, cap, 1, 256, 1, 1, 0, g_s, a0, nullptr));
                CU(cuLaunchKernel(fSwi, (unsigned)((nh + 255) / 256), 1, 1, 256, 1, 1, 0, g_s, sw, nullptr));
                CU(cuLaunchKernel(fQ, (unsigned)((nh + 255) / 256), 1, 1, 256, 1, 1, 0, g_s, qa, nullptr));
            };
            auto new_path = [&]() { CU(cuLaunchKernel(fn, n_ff / 32, cap, 1, 512, 1, 1, 0, g_s, a1, nullptr)); };
            old_path(); new_path(); CU(cuStreamSynchronize(g_s));
            // compare the blocks of the E real entries only (rows >= E are never written by either path)
            auto v0 = hq0.get(), v1 = hq1.get();
            v0.resize((size_t)E * (n_ff / 32) * 36); v1.resize(v0.size());
            char tag[96]; snprintf(tag, sizeof tag, "gu type=%d rows=%d groups=%d entries=%d", tt.ty, T_rows, ng, E);
            bool ok = same(tag, v0, v1);
            ++cases;
            if (T_rows == 4 && ng >= 20) {
                double to = time_graph([&](int) { old_path(); }, 30), tn = time_graph([&](int) { new_path(); }, 30);
                printf("RESULT gu type=%d rows=%d groups=%d entries=%d ok=%d old3_us=%.3f new_us=%.3f\n", tt.ty, T_rows, ng, E, ok, to, tn);
            }
            for (auto& d : dblob) cuMemFree(d.p);
            cuMemFree(dptr.p); cuMemFree(dstart.p); cuMemFree(dng.p); cuMemFree(dtok.p); cuMemFree(dx.p);
            cuMemFree(gate.p); cuMemFree(up.p); cuMemFree(h.p); cuMemFree(hq0.p); cuMemFree(hq1.p);
        }
    }
    printf("RESULT gu_summary cases=%d byte_mismatches=%d\n", cases, g_fail - bad_before);
}

// ---------------------------------------------------------------------------------------------------------------
// DOWN_SUB16: window_moe_down_<T> (sealed Original, one 32-lane warp a row, grid.y = a block row per possible group) against sm120_moe_down_<T> (8 / 16 lanes a row,
// grid.y strides over the groups); T = 20 (IQ4_NL) and 42 (Q2_0) at n_ff 640. Compares the whole `out` buffer byte for byte, sentinel-filled before each launch so a row
// one path writes and the other does not shows too: random expert blobs (valid fp16 block scales of both signs), random q8_1 hidden activations (some entries all
// zero), T 1-8 rows (cap = 10 T), group counts 0-16 with 0-7 entries a group (empty groups included), the VRAM pass (grid.y = cap) and the PCIe pass (grid.y = 4,
// the groups strided over the block rows), n_embd 2560 and 2552 (a partial last block row).
static void test_down() {
    CUmodule mOld = load_module(g_dir + "/original_verify_window_moe_experts.ptx");
    CUmodule mNew = load_module(g_dir + "/sm120_down_sub16.ptx");
    struct T { int ty; int lanes; };  // lanes a row of the new kernel; both formats have 18-byte blocks (fp16 d first) of 32 / 64 values
    const T types[] = {{20, 8}, {42, 16}};
    const int n_ff = 640, K = 10, pcie_rows = 4;
    int cases = 0, bad_before = g_fail;
    for (auto tt : types) {
        const size_t d_row = (size_t)(n_ff / (tt.ty == 20 ? 32 : 64)) * 18;
        for (int n_embd : {2560, 2552}) {
            const size_t gu_row = 660, up_off = (size_t)n_ff * gu_row, down_off = 2 * up_off;
            const size_t blob_bytes = down_off + (size_t)n_embd * d_row;
            for (int T_rows = 1; T_rows <= 8; ++T_rows) {
                const int cap = T_rows * K;
                for (int pass = 0; pass < 2; ++pass) {  // 0: VRAM (grid.y = cap), 1: PCIe (grid.y = 4)
                    int ng = (int)(rnd() % 17);  // 0 .. 16
                    if (cases % 7 == 0) ng = 16;
                    if (cases % 11 == 0) ng = 0;
                    std::vector<int32_t> start(ng + 1, 0);
                    for (int g = 0; g < ng; ++g) {
                        int c = (rnd() % 10 == 0) ? 0 : 1 + (int)(rnd() % 7);
                        c = std::min(c, cap - start[g]);
                        start[g + 1] = start[g] + c;
                    }
                    const int E = start[ng];
                    // an injective destination row for each entry (the plan's p_dst): a random subset of the cap rows
                    std::vector<int32_t> perm(cap);
                    for (int i = 0; i < cap; ++i) perm[i] = i;
                    for (int i = cap - 1; i > 0; --i) std::swap(perm[i], perm[rnd() % (unsigned)(i + 1)]);
                    std::vector<int32_t> dst(perm.begin(), perm.end());
                    std::vector<std::vector<uint8_t>> blobs(ng);
                    std::vector<Dev> dblob(ng);
                    std::vector<uint64_t> ptrs(ng);
                    for (int g = 0; g < ng; ++g) {
                        blobs[g].resize(blob_bytes);
                        for (auto& b : blobs[g]) b = (uint8_t)rnd();
                        for (size_t off = down_off; off + 18 <= blob_bytes; off += 18) {
                            float sc = 0.002f + 0.01f * fabsf(rndf());
                            uint16_t h = half_of(rnd() & 1 ? sc : -sc);
                            memcpy(&blobs[g][off], &h, 2);
                        }
                        dblob[g].alloc(blob_bytes); dblob[g].put(blobs[g].data(), blob_bytes); ptrs[g] = dblob[g].p;
                    }
                    const size_t hrow = 20 * 36;  // 20 q8_1 blocks an entry
                    std::vector<uint8_t> hq((size_t)std::max(E, 1) * hrow);
                    for (int e = 0; e < E; ++e) {
                        const bool zero_entry = rnd() % 5 == 0;
                        for (int b = 0; b < 20; ++b) {
                            uint8_t* blk = &hq[(size_t)e * hrow + (size_t)b * 36];
                            uint16_t d = half_of((rnd() & 1 ? 1.0f : -1.0f) * (0.01f + 0.02f * fabsf(rndf()))), s = half_of(rndf());
                            memcpy(blk, &d, 2); memcpy(blk + 2, &s, 2);
                            for (int j = 0; j < 32; ++j) blk[4 + j] = zero_entry ? 0 : (uint8_t)rnd();
                        }
                    }
                    Dev dptr, dstart, dng, ddst, dhq, out0, out1;
                    const size_t out_bytes = (size_t)cap * n_embd * 4;
                    dptr.alloc(std::max(ng, 1) * 8); if (ng) dptr.put(ptrs.data(), ng * 8);
                    dstart.alloc((ng + 1) * 4); dstart.put(start.data(), (ng + 1) * 4);
                    int32_t ngi = ng; dng.alloc(4); dng.put(&ngi, 4);
                    ddst.alloc(dst.size() * 4); ddst.put(dst.data(), dst.size() * 4);
                    dhq.alloc(hq.size()); dhq.put(hq.data(), hq.size());
                    out0.alloc(out_bytes); out1.alloc(out_bytes);
                    std::vector<uint8_t> sentinel(out_bytes, 0xA5);
                    Layout64 l64{16, tt.ty, n_embd, n_ff, gu_row, d_row, up_off, down_off, blob_bytes};
                    Layout88 l88{};
                    l88.gu_type = 16; l88.d_type = tt.ty; l88.n_embd = n_embd; l88.n_ff = n_ff; l88.gu_row = gu_row; l88.d_row = d_row;
                    l88.up_off = up_off; l88.down_off = down_off; l88.bytes = blob_bytes;
                    char nm[64];
                    snprintf(nm, sizeof nm, "window_moe_down_%d", tt.ty); CUfunction fo = get_fn(mOld, nm);
                    snprintf(nm, sizeof nm, "sm120_moe_down_%d", tt.ty); CUfunction fn = get_fn(mNew, nm);
                    void* a0[] = {&dptr.p, &dstart.p, &dng.p, &ddst.p, &dhq.p, &l64, &out0.p};
                    void* a1[] = {&dptr.p, &dstart.p, &dng.p, &ddst.p, &dhq.p, &l88, &out1.p};
                    const unsigned gx_new = (unsigned)((n_embd + (256 / tt.lanes) - 1) / (256 / tt.lanes));
                    const unsigned gy_new = pass ? (unsigned)pcie_rows : (unsigned)cap;
                    auto old_path = [&]() { CU(cuLaunchKernel(fo, (n_embd + 7) / 8, cap, 1, 256, 1, 1, 0, g_s, a0, nullptr)); };
                    auto new_path = [&]() { CU(cuLaunchKernel(fn, gx_new, gy_new, 1, 256, 1, 1, 0, g_s, a1, nullptr)); };
                    out0.put(sentinel.data(), out_bytes); out1.put(sentinel.data(), out_bytes);
                    old_path(); new_path(); CU(cuStreamSynchronize(g_s));
                    char tag[128]; snprintf(tag, sizeof tag, "down type=%d n_embd=%d rows=%d groups=%d entries=%d pass=%s", tt.ty, n_embd, T_rows, ng, E, pass ? "pcie" : "vram");
                    bool ok = same(tag, out0.get(), out1.get());
                    ++cases;
                    if (n_embd == 2560 && T_rows == 4 && ng >= 10) {
                        double to = time_graph([&](int) { old_path(); }, 30), tn = time_graph([&](int) { new_path(); }, 30);
                        printf("RESULT down type=%d rows=%d groups=%d entries=%d pass=%s ok=%d old_us=%.3f new_us=%.3f\n", tt.ty, T_rows, ng, E, pass ? "pcie" : "vram", ok, to, tn);
                    }
                    for (auto& d : dblob) cuMemFree(d.p);
                    cuMemFree(dptr.p); cuMemFree(dstart.p); cuMemFree(dng.p); cuMemFree(ddst.p); cuMemFree(dhq.p); cuMemFree(out0.p); cuMemFree(out1.p);
                }
            }
        }
    }
    printf("RESULT down_summary cases=%d byte_mismatches=%d\n", cases, g_fail - bad_before);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: sm120_probe PTXDIR [tests...]\n"); return 2; }
    g_dir = argv[1];
    std::vector<std::string> tests;
    for (int i = 2; i < argc; ++i) tests.push_back(argv[i]);
    if (tests.empty()) tests = {"attn", "gu", "attn512", "down"};
    CU(cuInit(0)); CUdevice dev; CU(cuDeviceGet(&dev, 0)); CUcontext ctx; CU(cuDevicePrimaryCtxRetain(&ctx, dev)); CU(cuCtxSetCurrent(ctx));
    char name[256]; cuDeviceGetName(name, sizeof name, dev);
    int maj, min; cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev); cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    printf("# %s sm_%d%d\n", name, maj, min);
    CU(cuStreamCreate(&g_s, CU_STREAM_NON_BLOCKING));
    for (auto& t : tests) {
        if (t == "attn") test_attn();
        else if (t == "gu") test_gu();
        else if (t == "attn512") test_attn512();
        else if (t == "down") test_down();
        else fprintf(stderr, "unknown test %s\n", t.c_str());
    }
    printf("RESULT summary failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
