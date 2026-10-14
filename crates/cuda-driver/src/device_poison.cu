#include <cuda_runtime.h>
#include <cstdint>
// Literal Original src/core/device.cu poison_kernel: a NaN pattern, not zero. Zeros read from uninitialised memory
// are indistinguishable from real zeros in a dequantized weight or a masked attention score, which is exactly the
// kind of wrong-but-plausible value the Phase 1 harnesses kept catching. Only the export name changes.
// Original launch loop (DeviceArena ctor): 256 threads, blocks = ceil(n / 256), launched in slices of at most
// 0x7FFFFFFF blocks, slice b covering floats [b * 256, ...) with n - b * 256 remaining (see device_arena.rs).
// Original build flags: default (device.cu is not in the fast-math list). STATUS: NOT COMPILED OR RUN.
extern "C" __global__ void leleka_poison_f32(float* p, uint64_t n_floats) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_floats) p[i] = __int_as_float(0x7fc00000);
}
