// Offline compilation source; not a runtime/toolkit dependency.
// KAR-2 NESTED bit-plane decode at a runtime level 2..=5, plus the plain F32
// row multiply that gpu/kar/src/kar_expert.cu pairs with it.
//
// Format: r08/docs/format-kar-v2.md as mirrored by control-plane/src/kar_codec.rs
// (decode_range) and crates/model-format/src/kar.rs. Planes are MSB first:
//   code = (code << 1) | bit(plane j, element), j = 0 .. level-1
//   value = f32(f16 book[code]) * f32(f16 scale[element / group])
// Level L uses the 2^L entry table stored at f16 index (2^L - 2) of the book
// section; the host stages it at packet offset 0. Arithmetic is one binary32
// multiply, exactly the oracle's.
//
// Literal CPU specification (index math, guards, reduction order, status bits):
//   crates/model-format/src/kar_kernel_model.rs  (tested on macOS against the
//   CPU oracle). Rust constants in crates/cuda-driver/src/kar_decode_levels.rs
//   must equal the k* constants below; a unit test reads this file to check.
//
// Packet (one device allocation staged by the host):
//   +0                 level-L book, 2^L f16, region of 64 bytes
//   +scales_offset     window_groups f16 scales (first group = start / group)
//   +planes_offset     `level` planes, each plane_stride_words u32 (multiple of
//                      4) apart, window_words used (first word = start / 32)
// Element start+i reads bit (head32+i)%32 of staged word (head32+i)/32 and
// staged scale (head_group+i)/group.
//
// Status word (device atomicOr; the host zeroes it before the first launch):
//   1 bad argument (no output written), 2 non-finite f16 scale/book entry,
//   4 non-finite multiply result.
//
// STATUS: NOT COMPILED OR RUN. There is no nvcc on the authoring host. The PTX
// pin in kar_decode_levels.rs is zero until Root compiles this file with the
// pinned toolchain and freezes its digests; the driver refuses to load an
// unpinned asset.
// Intended offline compile (same pins as the other kernels): pinned NVCC
// 12.8.93, -std=c++17 -O3 -ptx -arch=sm_120 --ftz=false --prec-div=true
// --prec-sqrt=true --fmad=true.
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {
constexpr uint32_t kMinLevel = 2;
constexpr uint32_t kMaxLevel = 5;
constexpr uint32_t kBlockThreads = 256;
constexpr uint32_t kMaxCount = 16777216u;
constexpr uint32_t kMaxTokens = 8;
constexpr uint32_t kMaxColumns = 1048576u;
constexpr uint32_t kMaxSwiglu = 1048576u;
constexpr uint32_t kBookRegionBytes = 64;
constexpr uint32_t kStatusBadArgument = 1;
constexpr uint32_t kStatusNonfiniteInput = 2;
constexpr uint32_t kStatusNonfiniteOutput = 4;
constexpr uint32_t kNanBits = 0x7fc00000u;

__device__ __forceinline__ bool nonfinite_f16(uint16_t bits) { return (bits & 0x7c00u) == 0x7c00u; }
__device__ __forceinline__ uint16_t load_u16(const uint8_t* base, uint64_t byte) {
    return *reinterpret_cast<const uint16_t*>(base + byte);
}
__device__ __forceinline__ uint32_t load_u32(const uint8_t* base, uint64_t byte) {
    return *reinterpret_cast<const uint32_t*>(base + byte);
}

// Mirrors kar_kernel_model::decode_params_valid, evaluated in 64-bit before any
// packet byte is read. All arguments are uniform across the grid.
__device__ bool decode_arguments_valid(const uint8_t* packet, uint32_t level, uint32_t staged_planes,
                                       uint32_t count, uint32_t head32, uint32_t head_group,
                                       uint32_t group, uint32_t scales_offset, uint32_t planes_offset,
                                       uint32_t plane_stride_words, uint32_t window_words,
                                       uint32_t window_groups, uint32_t packet_bytes) {
    if (blockDim.x != kBlockThreads || (reinterpret_cast<uintptr_t>(packet) & 3u) != 0) return false;
    if (level < kMinLevel || level > kMaxLevel || level > staged_planes) return false;
    if (count == 0 || count > kMaxCount) return false;
    if (group == 0 || group > 1024u || (group % 32u) != 0) return false;
    if (head32 >= 32u || head_group >= group) return false;
    if ((scales_offset & 1u) != 0 || (planes_offset & 3u) != 0 || (plane_stride_words & 3u) != 0)
        return false;
    if (window_words > plane_stride_words || packet_bytes < kBookRegionBytes) return false;
    if (gridDim.x != (count + kBlockThreads - 1) / kBlockThreads) return false;
    const uint64_t words_needed = (uint64_t(head32) + count + 31u) / 32u;
    const uint64_t groups_needed = (uint64_t(head_group) + count - 1u) / group + 1u;
    if (words_needed > window_words || groups_needed > window_groups) return false;
    if (uint64_t(scales_offset) + 2u * uint64_t(window_groups) > packet_bytes) return false;
    if (uint64_t(planes_offset) + uint64_t(level) * uint64_t(plane_stride_words) * 4u > packet_bytes)
        return false;
    return true;
}
}  // namespace

extern "C" __global__ __launch_bounds__(256) void leleka_kar_decode_levels_f32(
    const uint8_t* __restrict__ packet, float* __restrict__ out, uint32_t* __restrict__ status,
    uint32_t level, uint32_t staged_planes, uint32_t count, uint32_t head32, uint32_t head_group,
    uint32_t group, uint32_t scales_offset, uint32_t planes_offset, uint32_t plane_stride_words,
    uint32_t window_words, uint32_t window_groups, uint32_t packet_bytes) {
    __shared__ float book[32];
    // The predicate is grid-uniform, so every thread leaves before the barrier.
    if (!decode_arguments_valid(packet, level, staged_planes, count, head32, head_group, group,
                                scales_offset, planes_offset, plane_stride_words, window_words,
                                window_groups, packet_bytes)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(status, kStatusBadArgument);
        return;
    }
    if (threadIdx.x < (1u << level)) {
        const uint16_t bits = load_u16(packet, 2ull * threadIdx.x);
        book[threadIdx.x] = __half2float(__ushort_as_half(bits));
        if (nonfinite_f16(bits)) atomicOr(status, kStatusNonfiniteInput);
    }
    __syncthreads();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t position = head32 + i;
    const uint32_t word = position / 32u;
    const uint32_t bit = position % 32u;
    const uint32_t group_index = (head_group + i) / group;
    uint32_t code = 0;
    for (uint32_t plane = 0; plane < level; ++plane) {
        const uint64_t at = uint64_t(planes_offset) + (uint64_t(plane) * plane_stride_words + word) * 4u;
        code = (code << 1) | ((load_u32(packet, at) >> bit) & 1u);
    }
    const uint16_t scale_bits = load_u16(packet, uint64_t(scales_offset) + 2ull * group_index);
    if (nonfinite_f16(scale_bits)) {
        atomicOr(status, kStatusNonfiniteInput);
        out[i] = __uint_as_float(kNanBits);
        return;
    }
    out[i] = __fmul_rn(book[code], __half2float(__ushort_as_half(scale_bits)));
}

// Plain F32 reduction, a literal copy of kar_expert.cu `multiply` with explicit
// round-to-nearest operations: 256 lanes stride the columns, then the fixed
// 128..1 shared-memory tree. Grid = (rows, tokens). Output is [token][row].
extern "C" __global__ __launch_bounds__(256) void leleka_kar_multiply_f32(
    const float* __restrict__ weights, const float* __restrict__ input, float* __restrict__ output,
    uint32_t* __restrict__ status, uint32_t cols, uint32_t rows) {
    __shared__ float partial[256];
    const uint32_t row = blockIdx.x, token = blockIdx.y, lane = threadIdx.x;
    // Uniform per block: no thread reaches __syncthreads on a rejected launch.
    if (blockDim.x != kBlockThreads || cols == 0 || cols > kMaxColumns || rows == 0 ||
        uint64_t(cols) * rows > kMaxCount || gridDim.x != rows || gridDim.y == 0 ||
        gridDim.y > kMaxTokens || gridDim.z != 1) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0) atomicOr(status, kStatusBadArgument);
        return;
    }
    float sum = 0.0f;
    for (uint32_t c = lane; c < cols; c += blockDim.x)
        sum = __fadd_rn(sum, __fmul_rn(weights[uint64_t(row) * cols + c],
                                      input[uint64_t(token) * cols + c]));
    partial[lane] = sum;
    __syncthreads();
    for (uint32_t stride = 128; stride; stride >>= 1) {
        if (lane < stride) partial[lane] = __fadd_rn(partial[lane], partial[lane + stride]);
        __syncthreads();
    }
    if (lane == 0) {
        const float result = partial[0];
        if (!isfinite(result)) atomicOr(status, kStatusNonfiniteOutput);
        output[uint64_t(token) * rows + row] = result;
    }
}

// SwiGLU as in kar_expert.cu `activate` (silu(gate) * up), out of place so the
// multiply outputs stay intact. expf is the device libm; this kernel is checked
// against the CPU with a tolerance, not bit-for-bit.
extern "C" __global__ __launch_bounds__(256) void leleka_kar_swiglu_f32(
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ act,
    uint32_t* __restrict__ status, uint32_t values) {
    if (blockDim.x != kBlockThreads || values == 0 || values > kMaxSwiglu ||
        gridDim.x != (values + kBlockThreads - 1) / kBlockThreads) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(status, kStatusBadArgument);
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    const float g = gate[i];
    const float result = (g / (1.0f + expf(-g))) * up[i];
    if (!isfinite(result)) atomicOr(status, kStatusNonfiniteOutput);
    act[i] = result;
}
