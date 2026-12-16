import os
p = os.path.expanduser("~/work/numerics-orig/source/src/core/verify.cpp")
s = open(p).read()

# 1. static pinned buffer + allocation at verifier init (outside any capture)
old = '    if (const char* path = std::getenv("LELEKA_STRA169_RESIDUAL_LADDER")) {\n        if (!*path) {'
assert s.count(old) == 1
alloc = r'''    if (std::getenv("LELEKA_NUM_LADDER") != nullptr && g_num_ladder == nullptr) {
        if (cudaHostAlloc((void**) &g_num_ladder, (size_t) 96 * 8 * (size_t) g.hc * (size_t) g.n_embd * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "verify: numerics ladder pinned allocation failed";
            return false;
        }
    }
'''
s = s.replace(old, alloc + old)

# file-scope static declared before the first use: put after the includes' first namespace line -> before "const bool g_dbg"
old = 'const bool g_dbg = std::getenv("LELEKA_VERIFY_DEBUG") != nullptr;'
assert s.count(old) == 1
s = s.replace(old, 'float* g_num_ladder = nullptr;   // numerics bring-up: [96 frames][8 rows][hc*n_embd] of R at every hc_read\n' + old)

# 2. capture the frames
old = '        gr_read_group(0, pending, inj2_, inj_);\n'
assert s.count(old) == 1
hook = lambda half: ('        if (g_num_ladder != nullptr)\n'
                     '            for (int t = tb; t < te; ++t)\n'
                     '                cudaMemcpyAsync(g_num_ladder + ((size_t) (2 * l + %d) * 8 + (size_t) t) * HC * N, Rt(t), HC * N * sizeof(float), cudaMemcpyDeviceToHost, cs);\n' % half)
s = s.replace(old, old + hook(0))
old = '        gr_read_group(1, true, inj_, inj2_);\n'
assert s.count(old) == 1
s = s.replace(old, old + hook(1))

# 3. dump after the window
old = '    if (const char* dir = std::getenv("LELEKA_NUM_RESID_DIR")) {'
assert s.count(old) == 1
dump = r'''    if (g_num_ladder != nullptr) {
        if (const char* dir = std::getenv("LELEKA_NUM_RESID_DIR")) {
            static int lseq = 0;
            cudaStreamSynchronize(cs_);
            char path[512];
            std::snprintf(path, sizeof path, "%s/l_win%05d_pos%lld.f32", dir, lseq++, (long long) pos0);
            if (std::FILE* f = std::fopen(path, "wb")) {
                const size_t row = (size_t) g.hc * (size_t) g.n_embd;
                for (int fr = 0; fr < 96; ++fr)
                    std::fwrite(g_num_ladder + (size_t) fr * 8 * row, sizeof(float), (size_t) T * row, f);
                std::fclose(f);
            }
        }
    }
'''
s = s.replace(old, dump + old)
open(p, "w").write(s)
print("ladder patched")
