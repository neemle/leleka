// gen_kv_pool_golden.cpp - prints the Original's `kv_pool_bytes` (src/core/layer.cpp, extracted verbatim by
// gen_plan_golden.py into kv_pool_bytes.inc) for every KV format on several shapes. Output: JSON array.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>
#include <cstdio>

using strata::kernels::QsaShapes;

static bool g_without_key = false;  // layer.cpp globals the extracted function reads
static bool g_kv_q4 = false;

#include "kv_pool_bytes.inc"

int main() {
    struct Shape { int64_t kv, dim, page; };
    const Shape shapes[] = {{2, 256, 4}, {4, 128, 1}, {2, 256, 1}, {1, 64, 8}};
    const int64_t pages[] = {1, 7, 131072, 262144};
    struct Fmt { const char* name; bool without_key, q4, hybrid, int8; };
    // the flag combinations qsa_state_bytes passes: kv_pool_bytes(s, slots, g_kv_hybrid, g_kv_int8 || g_kv_hybrid)
    const Fmt fmts[] = {{"fp16", false, false, false, false},
                        {"int8", false, false, false, true},
                        {"q4_0", false, true, false, false},
                        {"k8v4", false, false, true, true},
                        {"int8-keyless", true, false, false, true}};
    std::printf("[");
    bool first = true;
    for (const Shape& sh : shapes) {
        QsaShapes s = strata::kernels::qsa_real_shapes();
        s.n_head_kv = sh.kv;
        s.head_dim = sh.dim;
        s.page_size = sh.page;
        for (const Fmt& f : fmts) {
            g_without_key = f.without_key;
            g_kv_q4 = f.q4;
            for (int64_t p : pages) {
                std::printf("%s\n  {\"n_head_kv\": %lld, \"head_dim\": %lld, \"page_size\": %lld, \"format\": \"%s\", "
                            "\"pages\": %lld, \"bytes\": %llu}",
                            first ? "" : ",", (long long) sh.kv, (long long) sh.dim, (long long) sh.page, f.name,
                            (long long) p, (unsigned long long) kv_pool_bytes(s, p, f.hybrid, f.int8));
                first = false;
            }
        }
    }
    std::printf("\n]\n");
    return 0;
}
