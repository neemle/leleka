// CPU emulation of the CUDA constructs the experimental KV / keyless / cvec kernels use, so the literal kernel
// TEXT of crates/cuda-driver/src/experimental_*.cu can be executed on a machine without nvcc or a GPU:
// one OS thread per CUDA thread, blocks run one after another, std::barrier for __syncthreads, a per-warp barrier
// plus a shared exchange array for the warp primitives. __shared__ becomes a function-level static (valid because
// blocks never overlap). It validates control flow, indexing and the arithmetic of the kernel text against the
// references; it says nothing about PTX code generation, FMA contraction chosen by nvcc, device libm accuracy
// (__expf is expf here) or performance.
#pragma once
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using uint3 = dim3;
inline thread_local dim3 threadIdx{0, 0, 0};
inline thread_local dim3 blockIdx{0, 0, 0};
inline thread_local dim3 blockDim{1, 1, 1};
inline thread_local dim3 gridDim{1, 1, 1};

inline std::barrier<>* emu_block = nullptr;
inline std::vector<std::unique_ptr<std::barrier<>>> emu_warp_barriers;
inline uint64_t emu_slots[64][32];

inline void __syncthreads() { emu_block->arrive_and_wait(); }
inline void __syncwarp() { emu_warp_barriers[(threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y) >> 5]->arrive_and_wait(); }
inline int emu_lane() { return (int) ((threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y) & 31); }
inline int emu_warp() { return (int) ((threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y) >> 5); }

template <class T> inline T emu_get(int warp, int lane) { T v; std::memcpy(&v, &emu_slots[warp][lane], sizeof(T)); return v; }
template <class T, class F> inline T emu_exchange(T v, F partner) {
    static_assert(sizeof(T) <= 8);
    const int warp = emu_warp(), lane = emu_lane();
    emu_slots[warp][lane] = 0;
    std::memcpy(&emu_slots[warp][lane], &v, sizeof(T));
    __syncwarp();
    const T r = emu_get<T>(warp, partner(lane));
    __syncwarp();
    return r;
}
template <class T> inline T __shfl_xor_sync(unsigned, T v, int m, int = 32) { return emu_exchange(v, [m](int l) { return l ^ m; }); }
template <class T> inline T __shfl_up_sync(unsigned, T v, int d, int = 32) { return emu_exchange(v, [d](int l) { return l - d >= 0 ? l - d : l; }); }
template <class T> inline T __shfl_down_sync(unsigned, T v, int d, int = 32) { return emu_exchange(v, [d](int l) { return l + d < 32 ? l + d : l; }); }
template <class T> inline T __shfl_sync(unsigned, T v, int src, int = 32) { return emu_exchange(v, [src](int) { return src & 31; }); }

template <class T> inline T __ldg(const T* p) { return *p; }
inline float __expf(float x) { return std::exp(x); }
inline int __float2int_rn(float x) { return (int) std::nearbyint(x); }
inline int __float2int_rz(float x) {
    if (x != x) return 0;
    if (x >= 2147483648.0f) return INT32_MAX;
    if (x <= -2147483648.0f) return INT32_MIN;
    return (int) x;
}
inline int atomicAdd(int* a, int v) { return std::atomic_ref<int>(*a).fetch_add(v); }
inline int atomicCAS(int* a, int expected, int desired) {
    std::atomic_ref<int>(*a).compare_exchange_strong(expected, desired);
    return expected;
}
using std::max;
using std::min;

struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct char4 { signed char x, y, z, w; };
struct ushort4 { unsigned short x, y, z, w; };

struct __half { unsigned short bits; };
struct __half2 { __half x, y; };
inline __half __ushort_as_half(unsigned short b) { return __half{b}; }
inline float __half2float(__half h) {
    const uint32_t sign = (uint32_t) (h.bits & 0x8000u) << 16, ex = (h.bits >> 10) & 0x1Fu, man = h.bits & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) out = sign;
        else { uint32_t m = man; int s = 0; while (!(m & 0x400u)) { m <<= 1; ++s; } out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13); }
    } else if (ex == 31) out = sign | 0x7F800000u | (man << 13);
    else out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    float f; std::memcpy(&f, &out, 4); return f;
}
inline float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }

// ---- launch: grid x block, blocks in order, one OS thread per CUDA thread
template <class F> inline void emu_launch(dim3 grid, dim3 block, F&& kernel) {
    const unsigned n = block.x * block.y * block.z;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                std::barrier<> bar((std::ptrdiff_t) n);
                emu_block = &bar;
                emu_warp_barriers.clear();
                for (unsigned w = 0; w < (n + 31) / 32; ++w)
                    emu_warp_barriers.emplace_back(new std::barrier<>((std::ptrdiff_t) std::min(32u, n - w * 32)));
                std::vector<std::thread> pool;
                pool.reserve(n);
                for (unsigned t = 0; t < n; ++t)
                    pool.emplace_back([&, t] {
                        threadIdx = dim3(t % block.x, (t / block.x) % block.y, t / (block.x * block.y));
                        blockIdx = dim3(bx, by, bz);
                        blockDim = block;
                        gridDim = grid;
                        kernel();
                    });
                for (auto& th : pool) th.join();
            }
}
