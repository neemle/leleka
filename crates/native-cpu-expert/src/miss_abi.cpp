// Closed synchronous adapter over the preserved native Strata CPU kernels.
// No CUDA calls, routed identity, weighting, source admission or publication here.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <cmath>
#include <new>
#include <string>
#include <cpuid.h>
#include <sys/resource.h>
#include <pthread.h>

using namespace strata::kernels::cpu;
namespace {
static_assert(sizeof(ActQ) == 3584, "closed x86 activation scratch budget");
static_assert(sizeof(ExpertScratch) == 9728, "closed x86 worker scratch budget");
static_assert(sizeof(ExpertJobMulti) == 208, "closed x86 multi job budget");
struct MissOwner {
    alignas(64) ActQ act[ExpertPool::kMaxSplitMulti][MAXT];
    alignas(64) uint8_t nact[ExpertPool::kMaxSplitMulti][MAXT][kNativeActBytes];
    ExpertJobMulti jobs[ExpertPool::kMaxSplitMulti];
    NativeFmt format;
    // Destroy pool FIRST: uncertainty join precedes operand/format lifetime end.
    ExpertPool pool;
    explicit MissOwner(int workers) : pool(workers, true, true, PoolAffinity::All) {}
};
bool gu_kind(int kind) { return kind == 18 || kind == 21 || kind == 22 || kind == 23 || kind == 42; }
bool down_kind(int kind) { return kind == 20 || kind == 42; }
}

// Codes: 0 completed, 1 shape, 2 unsupported CPU/format, 3 allocation,
// 4 completed nonfinite output, 5 other caught native exception. No exception
// crosses the ABI. The original pool's fatal stall/thread-start behavior remains.
extern "C" int leleka_cpu_miss_create(int workers, void** output) noexcept {
    if (output == nullptr) return 1;
    *output = nullptr;
    if (workers < 0 || workers > 15) return 1;
    rlimit limit{};
    if (getrlimit(RLIMIT_STACK, &limit) != 0 || limit.rlim_cur == 0 ||
        limit.rlim_cur == RLIM_INFINITY || limit.rlim_cur > 8u * 1024u * 1024u) return 2;
    pthread_attr_t attr;
    if (pthread_getattr_default_np(&attr) != 0) return 2;
    size_t stack = 0;
    const int queried = pthread_attr_getstacksize(&attr, &stack);
    const int released = pthread_attr_destroy(&attr);
    if (queried != 0 || released != 0 || stack == 0 || stack > 8u * 1024u * 1024u) return 2;
    if (!cpu_avx2_ok()) return 2;
    // The original feature probe omits DQ, used by its compiled AVX512 TU.
    // Refuse that unsupported CPU; preserve all original dispatch/math bytes.
    unsigned a=0,b=0,c=0,d=0;
    __cpuid_count(7,0,a,b,c,d);
    if (cpu_avx512_ok() && (b & (1u << 17)) == 0) return 2;
    try {
        // Automatic worker selection is the original physical-core-minus-host
        // rule. Bound the independently owned pool metadata before construction.
        if (workers == 0 && detect_cpu_topology(true, PoolAffinity::All).worker_cores.size() > 15) return 2;
        *output = new MissOwner(workers);
        return 0;
    } catch (const std::bad_alloc&) { return 3; }
      catch (...) { return 5; }
}

extern "C" void leleka_cpu_miss_destroy(void* owner) noexcept {
    delete static_cast<MissOwner*>(owner); // Original destructor joins every worker.
}

extern "C" int leleka_cpu_miss_workers(const void* owner) noexcept {
    return owner == nullptr ? -1 : static_cast<const MissOwner*>(owner)->pool.workers();
}

// Private C layout: every pointer is retained by the Rust-owned whole batch.
struct MissJob {
    const uint8_t* blob;
    size_t gate_bytes, up_bytes, down_bytes;
    const float* input;
    size_t input_values, rows;
    float* output;
    size_t output_values;
};

extern "C" int leleka_cpu_miss_compute_batch(void* owner, int gu, int down,
    const MissJob* jobs, size_t count) noexcept {
    if (owner == nullptr || jobs == nullptr || count < 1 || count > ExpertPool::kMaxSplitMulti) return 1;
    if (!gu_kind(gu) || !down_kind(down)) return 2;
    try {
        auto& state = *static_cast<MissOwner*>(owner);
        auto& format = state.format;
        std::string error;
        if (!native_fmt(gu, down, H, FF, format, error)) return 2;
        // Validate ALL actual job spans before quantizing or scheduling anything.
        for (size_t e = 0; e < count; ++e) {
            const auto& j = jobs[e];
            if (j.blob == nullptr || j.input == nullptr || j.output == nullptr || j.rows < 1 || j.rows > MAXT ||
                j.input_values != j.rows * H || j.output_values != j.rows * H ||
                j.gate_bytes != format.up_off || j.up_bytes != format.up_off ||
                format.bytes < format.down_off || j.down_bytes != format.bytes - format.down_off) return 1;
            for (size_t i = 0; i < j.input_values; ++i) if (!std::isfinite(j.input[i])) return 4;
        }
        for (size_t e = 0; e < count; ++e) {
            const auto& input = jobs[e];
            auto& job = state.jobs[e];
            job = ExpertJobMulti{};
            job.blob = input.blob;
            job.nt = (int) input.rows;
            for (int row = 0; row < job.nt; ++row) {
                if (format.gu_type == 42) act_quant_any(input.input + (size_t) row * H, H, state.act[e][row]);
                else native_quant_act(format, input.input + (size_t) row * H, state.nact[e][row]);
                job.act[row] = &state.act[e][row];
                job.nact[row] = state.nact[e][row];
                job.out[row] = input.output + (size_t) row * H;
            }
        }
        // Original complete multi-expert scheduler, ONCE for this genuine batch.
        state.pool.run_split_multi_native(format, state.jobs, (int) count);
        for (size_t e = 0; e < count; ++e)
            for (size_t i = 0; i < jobs[e].output_values; ++i)
                if (!std::isfinite(jobs[e].output[i])) return 4;
        return 0;
    } catch (const std::bad_alloc&) { return 3; }
      catch (...) { return 5; }
}
