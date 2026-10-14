// Integer-only transport and compact complete finite witnesses. No inference arithmetic.
extern "C" __global__ void leleka_mmq_zero(unsigned* out, unsigned words) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) out[i] = 0;
}
extern "C" __global__ void leleka_mmq_finite(const unsigned* source, unsigned* status, unsigned mode, unsigned amount, unsigned tail_bytes) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned payload_words = mode ? amount * 36u : amount;
    unsigned words = payload_words + (mode ? tail_bytes / 4u : 0u);
    if (i >= words) return;
    unsigned value = source[i];
    if (i < payload_words) {
        if ((!mode || i % 36u < 4u) && (value & 0x7f800000u) == 0x7f800000u) atomicOr(status, 1u);
    } else if (value != 0u) atomicOr(status, 2u);
}
extern "C" __global__ void leleka_mmq_gather(const unsigned* source, const unsigned* ids, unsigned* out, unsigned source_tokens, unsigned group_tokens, unsigned blocks) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned words = blocks * group_tokens * 36u;
    if (i >= words) return;
    unsigned lane = i % 36u;
    unsigned row = (i / 36u) % group_tokens;
    unsigned block = i / (36u * group_tokens);
    out[i] = source[(block * source_tokens + ids[row]) * 36u + lane];
}
