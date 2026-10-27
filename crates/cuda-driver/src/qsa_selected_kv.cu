// Closed byte-only transport. No arithmetic, conversion, query or attention change.
#include <stdint.h>
extern "C" __global__ void leleka_qsa_selected_scatter(
    unsigned char *cache_k, unsigned char *cache_v,
    const unsigned char *packed_k, const unsigned char *packed_v,
    const uint32_t *slots, uint32_t layer, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * 1024u) {
        uint32_t cell = i / 1024u, byte = i % 1024u;
        uint32_t destination = ((layer * 2051u + slots[cell]) * 1024u) + byte;
        cache_k[destination] = packed_k[i];
        cache_v[destination] = packed_v[i];
    }
}
extern "C" __global__ void leleka_qsa_selected_gather(
    const unsigned char *cache_k, const unsigned char *cache_v,
    unsigned char *packed_k, unsigned char *packed_v,
    const uint32_t *slots, uint32_t layer, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * 1024u) {
        uint32_t cell = i / 1024u, byte = i % 1024u;
        uint32_t source = ((layer * 2051u + slots[cell]) * 1024u) + byte;
        packed_k[i] = cache_k[source];
        packed_v[i] = cache_v[source];
    }
}
