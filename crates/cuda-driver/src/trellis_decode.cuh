// The decoder of trellis expert weights on the device.
//
// A block is 256 weights of a matrix row: 96 code bytes (3 bits a weight, a little-endian tail-biting stream) and one
// f16 scale. Weight t of a block is levels[(state(t) * golden) >> 24] * scale, state(t) the 12 bits from bit 3t
// (wrapping at the end of the block) and levels the 256 Gaussian mid-quantiles (the outermost 127). The CPU decoder of
// the same rule is trellis_block.rs of model-format; a test compares the table below with it.
//
// A matrix is held as its weight file holds it, in VRAM, RAM and on disk: the code blocks of the whole matrix
// (row-major block order) and then the scales of the same blocks, 98 bytes a block in all.
#pragma once

#include <cstdint>

constexpr uint32_t TRELLIS_GOLDEN = 0x9E3779B1u;
constexpr int TRELLIS_CODE_BYTES = 96;
constexpr int TRELLIS_CODE_WORDS = 24;
constexpr int TRELLIS_BLOCK_BYTES = 98;
constexpr int TRELLIS_TABLE_WORDS = 64;

// The 256 int8 levels, four to a word, ascending (little-endian).
__constant__ uint32_t trellis_level_words[TRELLIS_TABLE_WORDS] = {
    0x9f999181u, 0xadaaa7a3u, 0xb5b3b1afu, 0xbcbab9b7u, 0xc1c0bfbdu, 0xc5c4c3c2u, 0xc9c8c7c7u, 0xcdcccbcau,
    0xd0cfcfceu, 0xd3d2d2d1u, 0xd6d5d5d4u, 0xd9d8d7d7u, 0xdbdbdad9u, 0xdedddcdcu, 0xe0dfdfdeu, 0xe2e1e1e0u,
    0xe4e4e3e3u, 0xe6e6e5e5u, 0xe8e8e7e7u, 0xeaeae9e9u, 0xececebebu, 0xeeeeededu, 0xf0efefefu, 0xf2f1f1f0u,
    0xf4f3f3f2u, 0xf5f5f4f4u, 0xf7f7f6f6u, 0xf9f8f8f8u, 0xfbfafaf9u, 0xfcfcfbfbu, 0xfefefdfdu, 0x00fffffeu,
    0x02010100u, 0x03030202u, 0x05050404u, 0x07060605u, 0x08080807u, 0x0a0a0909u, 0x0c0c0b0bu, 0x0e0d0d0cu,
    0x100f0f0eu, 0x11111110u, 0x13131212u, 0x15151414u, 0x17171616u, 0x19191818u, 0x1b1b1a1au, 0x1d1d1c1cu,
    0x201f1f1eu, 0x22212120u, 0x24242322u, 0x27262525u, 0x29292827u, 0x2c2b2b2au, 0x2f2e2e2du, 0x32313130u,
    0x36353433u, 0x39393837u, 0x3e3d3c3bu, 0x4341403fu, 0x49474644u, 0x514f4d4bu, 0x5d595653u, 0x7f6f6761u,
};

// The calling warp copies the table into `shared` (64 words of static shared memory of the kernel) and waits for its
// own lanes only: every warp stores the same words, so what a lane reads is the table whoever wrote it last.
static __device__ __forceinline__ void trellis_share_table(uint32_t * shared) {
    const int lane = threadIdx.x & 31;
    shared[lane] = trellis_level_words[lane];
    shared[32 + lane] = trellis_level_words[32 + lane];
    __syncwarp();
}

// The 32 int8 values of weights 32p .. 32p + 31 of a block, packed four to a word. w holds the code words 3p, 3p + 1,
// 3p + 2 and (3p + 3) mod 24.
static __device__ __forceinline__ void trellis_unpack(
        const uint32_t * w, const uint8_t * __restrict__ levels, int * __restrict__ out) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        uint32_t v[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int bit = 3 * (4 * q + m);
            const uint32_t state = __funnelshift_r(w[bit >> 5], w[(bit >> 5) + 1], bit & 31) & 0xFFFu;
            v[m] = levels[(state * TRELLIS_GOLDEN) >> 24];
        }
        out[q] = (int) __byte_perm(__byte_perm(v[0], v[1], 0x0040u), __byte_perm(v[2], v[3], 0x0040u), 0x5410u);
    }
}
