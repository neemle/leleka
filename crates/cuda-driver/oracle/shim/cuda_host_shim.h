// Host emulation of the small part of CUDA the ported kernels use, so their .cu text can be (a) syntax-checked and
// (b) EXECUTED block by block on a machine without nvcc (one std::thread per CUDA thread, real __syncthreads and
// warp shuffles). It is a test aid, not a GPU model: no memory-ordering subtleties, no mma, no cp.async.
// Numerics: float arithmetic is host IEEE (fmad contraction disabled by the build script), expf/exp2f are libm,
// so results can differ from nvcc's by library ULPs; structure (indexing, lane mapping, reduction order) is exact.
#pragma once
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __constant__ static
#define __shared__ static
#define __launch_bounds__(...)
#define __align__(n) alignas(n)
#define SHIM_ASM(...) ((void)0)
using std::min;
using std::max;

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using uint3 = dim3;
inline thread_local dim3 threadIdx(0, 0, 0);
inline thread_local dim3 blockIdx(0, 0, 0);
inline dim3 blockDim(1, 1, 1);
inline dim3 gridDim(1, 1, 1);

struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline float2 make_float2(float x, float y) { return {x, y}; }

// ---- half: storage is the IEEE binary16 bit pattern; arithmetic through _Float16 (round to nearest even)
struct __half {
    uint16_t bits;
    __half() : bits(0) {}
    __half(int v) { *this = from_float((float) v); }
    static __half from_float(float f) { _Float16 h = (_Float16) f; __half r; std::memcpy(&r.bits, &h, 2); return r; }
    float to_float() const { _Float16 h; std::memcpy(&h, &bits, 2); return (float) h; }
};
using half = __half;
struct __half2 { __half x, y; };
inline __half __float2half(float f) { return __half::from_float(f); }
inline __half __float2half_rn(float f) { return __half::from_float(f); }
inline float __half2float(__half h) { return h.to_float(); }
inline __half __ushort_as_half(unsigned short v) { __half h; h.bits = v; return h; }
inline __half2 __floats2half2_rn(float a, float b) { return {__float2half_rn(a), __float2half_rn(b)}; }
inline __half2 __halves2half2(__half a, __half b) { return {a, b}; }
inline float __low2float(__half2 h) { return __half2float(h.x); }
inline float __high2float(__half2 h) { return __half2float(h.y); }
inline float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }
inline __half2 __hsub2(__half2 a, __half2 b) {
    return {__float2half_rn(__half2float(a.x) - __half2float(b.x)), __float2half_rn(__half2float(a.y) - __half2float(b.y))};
}

// ---- scalar intrinsics
inline float __int_as_float(int v) { float f; std::memcpy(&f, &v, 4); return f; }
inline int __float_as_int(float f) { int v; std::memcpy(&v, &f, 4); return v; }
inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float __fmul_rn(float a, float b) { volatile float r = a * b; return r; }
inline float __fadd_rn(float a, float b) { volatile float r = a + b; return r; }
inline float __expf(float x) { return std::exp(x); }
inline float __frcp_rn(float x) { return 1.0f / x; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline unsigned __cvta_generic_to_shared(const void*) { return 0; }
inline int atomicOr(int* p, int v) { int old = *p; *p = old | v; return old; }  // single-threaded callers only
inline unsigned atomicOr(unsigned* p, unsigned v) { unsigned old = *p; *p = old | v; return old; }

// ---- block / warp synchronisation (threads that finished no longer count)
class ShimBarrier {
public:
    explicit ShimBarrier(int n) : expected_(n), waiting_(0), gen_(0) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(m_);
        const unsigned long g = gen_;
        if (++waiting_ >= expected_) { waiting_ = 0; ++gen_; cv_.notify_all(); return; }
        cv_.wait(lk, [&] { return gen_ != g; });
    }
    void drop() {
        std::unique_lock<std::mutex> lk(m_);
        --expected_;
        if (expected_ > 0 && waiting_ >= expected_) { waiting_ = 0; ++gen_; cv_.notify_all(); }
    }
private:
    std::mutex m_;
    std::condition_variable cv_;
    int expected_, waiting_;
    unsigned long gen_;
};
struct ShimWarp {
    ShimBarrier barrier;
    uint64_t slot[32];
    uint32_t regs[32][8];
    explicit ShimWarp(int n) : barrier(n) {}
};
struct ShimBlock {
    ShimBarrier barrier;
    std::vector<ShimWarp*> warps;
    explicit ShimBlock(int n) : barrier(n) {}
};
inline ShimBlock* g_shim_block = nullptr;
inline thread_local int shim_linear_tid = 0;
inline std::vector<unsigned char> g_shim_dynamic;
inline unsigned char* shim_dynamic_smem() { return g_shim_dynamic.data(); }

inline void __syncthreads() { g_shim_block->barrier.arrive_and_wait(); }
inline void __syncwarp(unsigned = 0xffffffffu) { g_shim_block->warps[shim_linear_tid / 32]->barrier.arrive_and_wait(); }
template <typename T> inline uint64_t shim_bits(T v) { uint64_t b = 0; static_assert(sizeof(T) <= 8, ""); std::memcpy(&b, &v, sizeof(T)); return b; }
template <typename T> inline T shim_from(uint64_t b) { T v; std::memcpy(&v, &b, sizeof(T)); return v; }
template <typename T> inline T shim_shfl(T v, int src_of_lane_fn_dummy, int mode, int arg, int width) {
    ShimWarp& w = *g_shim_block->warps[shim_linear_tid / 32];
    const int lane = shim_linear_tid % 32;
    w.slot[lane] = shim_bits(v);
    w.barrier.arrive_and_wait();
    int src;
    if (mode == 0) {   // xor
        src = lane ^ arg;
        if ((src & ~(width - 1)) != (lane & ~(width - 1))) src = lane;
    } else if (mode == 2) {   // down: lane + delta, out of the width segment -> own value
        src = lane + arg;
        if (src >= (lane & ~(width - 1)) + width) src = lane;
    } else {           // idx
        src = (lane & ~(width - 1)) + (arg & (width - 1));
    }
    const T out = shim_from<T>(w.slot[src]);
    w.barrier.arrive_and_wait();
    return out;
}
template <typename T> inline T __shfl_xor_sync(unsigned, T v, int lane_mask, int width = 32) { return shim_shfl(v, 0, 0, lane_mask, width); }
template <typename T> inline T __shfl_sync(unsigned, T v, int src_lane, int width = 32) { return shim_shfl(v, 0, 1, src_lane, width); }
template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned delta, int width = 32) { return shim_shfl(v, 0, 2, (int) delta, width); }

// ---- launch: grid blocks run one after another, each CUDA thread on its own std::thread
template <typename F>
void shim_launch(dim3 grid, dim3 block, size_t dynamic_shared, F kernel) {
    blockDim = block;
    gridDim = grid;
    g_shim_dynamic.assign(dynamic_shared + 64, 0);
    const int n = (int) (block.x * block.y * block.z);
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                ShimBlock blk(n);
                const int nwarps = (n + 31) / 32;
                for (int w = 0; w < nwarps; ++w) blk.warps.push_back(new ShimWarp(std::min(32, n - 32 * w)));
                g_shim_block = &blk;
                std::vector<std::thread> threads;
                for (int t = 0; t < n; ++t)
                    threads.emplace_back([&, t, bx, by, bz] {
                        shim_linear_tid = t;
                        threadIdx = dim3(t % block.x, (t / block.x) % block.y, t / (block.x * block.y));
                        blockIdx = dim3(bx, by, bz);
                        kernel();
                        blk.barrier.drop();
                        blk.warps[t / 32]->barrier.drop();
                    });
                for (auto& th : threads) th.join();
                for (auto* w : blk.warps) delete w;
                g_shim_block = nullptr;
            }
}

// ---- m16n8k16 f16 MMA with f32 accumulation, emulated with the documented PTX fragment layout:
//   A (16x16 row-major): a0 (row gid,   k 2*tig..+1)  a1 (row gid+8, same k)  a2 (row gid,   k 2*tig+8..+9)  a3 (row gid+8, k 2*tig+8..+9)
//   B (16x8):            b0 (k 2*tig..+1, n gid)      b1 (k 2*tig+8..+9, n gid)
//   C/D (16x8):          c0 (gid, 2*tig)  c1 (gid, 2*tig+1)  c2 (gid+8, 2*tig)  c3 (gid+8, 2*tig+1)     lane = 4*gid + tig
// Products of f16 values are exact in f32; the accumulation order of the hardware is unspecified, here it is done in f64.
inline float shim_half_bits_to_float(uint16_t b) { _Float16 h; std::memcpy(&h, &b, 2); return (float) h; }
inline void shim_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    ShimWarp& w = *g_shim_block->warps[shim_linear_tid / 32];
    const int lane = shim_linear_tid % 32;
    for (int i = 0; i < 4; ++i) w.regs[lane][i] = a[i];
    for (int i = 0; i < 2; ++i) w.regs[lane][4 + i] = b[i];
    w.barrier.arrive_and_wait();
    auto A = [&](int row, int k) -> double {
        const int gid = row % 8, hi = row / 8, tig = (k % 8) / 2, kh = k / 8;
        const uint32_t r = w.regs[gid * 4 + tig][kh * 2 + hi];
        return shim_half_bits_to_float((k % 2) ? (uint16_t) (r >> 16) : (uint16_t) (r & 0xffff));
    };
    auto B = [&](int k, int n) -> double {
        const int tig = (k % 8) / 2, kh = k / 8;
        const uint32_t r = w.regs[n * 4 + tig][4 + kh];
        return shim_half_bits_to_float((k % 2) ? (uint16_t) (r >> 16) : (uint16_t) (r & 0xffff));
    };
    const int gid = lane / 4, tig = lane % 4;
    const int rows[4] = {gid, gid, gid + 8, gid + 8}, cols[4] = {2 * tig, 2 * tig + 1, 2 * tig, 2 * tig + 1};
    float out[4];
    for (int i = 0; i < 4; ++i) {
        double acc = c[i];
        for (int k = 0; k < 16; ++k) acc += A(rows[i], k) * B(k, cols[i]);
        out[i] = (float) acc;
    }
    w.barrier.arrive_and_wait();
    for (int i = 0; i < 4; ++i) c[i] = out[i];
}

// cp.async.cg.shared.global [smem], [gmem], 16, src_size : the copy is made at once (commit / wait are no-ops), a
// source size of 0 zero-fills the 16 bytes.
inline void shim_cp_async16(void* smem, const void* gmem, bool valid) {
    if (valid) std::memcpy(smem, gmem, 16); else std::memset(smem, 0, 16);
}
