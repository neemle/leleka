#pragma once
#include <cstdint>
#include <cmath>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>
#include <functional>
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(x)
#define __restrict__ __restrict
struct dim3 { unsigned x = 1, y = 1, z = 1; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
inline thread_local dim3 threadIdx, blockIdx;
inline dim3 blockDim, gridDim;
struct Barrier {
  std::mutex m; std::condition_variable cv; unsigned n = 0, count = 0, gen = 0;
  void wait() { std::unique_lock<std::mutex> l(m); unsigned g = gen; if (++count == n) { count = 0; ++gen; cv.notify_all(); } else cv.wait(l, [&]{ return g != gen; }); }
};
inline Barrier g_barrier;
inline void __syncthreads() { g_barrier.wait(); }
inline unsigned atomicOr(unsigned* p, unsigned v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
inline float __fmul_rn(float a, float b) { volatile float r = a * b; return r; }
inline float __fadd_rn(float a, float b) { volatile float r = a + b; return r; }
inline float __uint_as_float(unsigned u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
template <class F> void launch(dim3 grid, dim3 block, F f) {
  gridDim = grid; blockDim = block;
  for (unsigned z = 0; z < grid.z; ++z) for (unsigned y = 0; y < grid.y; ++y) for (unsigned x = 0; x < grid.x; ++x) {
    unsigned nt = block.x * block.y * block.z;
    g_barrier.n = nt; g_barrier.count = 0;
    std::vector<std::thread> ts;
    for (unsigned t = 0; t < nt; ++t) ts.emplace_back([&, t] { threadIdx = dim3(t, 0, 0); blockIdx = dim3(x, y, z); f(); });
    for (auto& th : ts) th.join();
  }
}
