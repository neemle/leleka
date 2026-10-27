// Independent fixed KAR2 L2 format implementation, Apache-2.0 (repository license).
// Format/reference: gpu/kar/src/kar_ple_cache.cu SHA256
// ab059207bdd67f3e0e9dc8ea7250116c91452b35334af4b091f8c502b410169e.
// No libkar/Strata headers or serving link dependency. Valid-domain arithmetic:
// exact F16->F32 codebook * exact F16->F32 scale, preserving signed zero.
// Offline compile: pinned NVCC12.8.93, sm_120, ordinary math,
// --ftz=false --prec-div=true --prec-sqrt=true --fmad=true.
#include <cuda_fp16.h>
#include <stdint.h>
static __device__ uint16_t u16le(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1])<<8);
}
static __device__ uint32_t u32le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1])<<8) | (uint32_t(p[2])<<16) | (uint32_t(p[3])<<24);
}
extern "C" __global__ void leleka_kar_ple_scatter(uint8_t* cache,const uint8_t* updates,uint32_t count) {
    const uint32_t row=blockIdx.x, byte=threadIdx.x;
    if (count>16 || row>=count) return;
    const uint8_t* update=updates+uint64_t(row)*56;
    const uint32_t slot=u32le(update);
    if (slot>=1048576) return;
    // Payload plus little-endian partition; remaining slot padding is never read.
    if (byte<52) cache[uint64_t(slot)*64+byte]=update[4+byte];
}
extern "C" __global__ void leleka_kar_ple_decode(const uint8_t* cache,const uint32_t* slots,
                                               const uint16_t* books,float* output,uint32_t partition_count) {
    const uint32_t row=blockIdx.x,value=threadIdx.x;
    if (row>=16 || value>=160) return;
    const uint32_t slot=slots[row];
    const uint64_t at=uint64_t(row)*160+value;
    if (slot>=1048576 || partition_count==0 || partition_count>65535) { output[at]=__int_as_float(0x7fc00000); return; }
    const uint8_t* bytes=cache+uint64_t(slot)*64;
    const uint32_t part=u16le(bytes+50);
    if (part>=partition_count) { output[at]=__int_as_float(0x7fc00000); return; }
    const uint32_t word=value/32,bit=value%32;
    const uint32_t code=(((u32le(bytes+10+word*4)>>bit)&1)<<1) | ((u32le(bytes+30+word*4)>>bit)&1);
    const uint16_t scale=u16le(bytes+word*2),book=books[part*4+code];
    if ((scale&0x7c00)==0x7c00 || (book&0x7c00)==0x7c00) { output[at]=__int_as_float(0x7fc00000); return; }
    output[at]=__half2float(__ushort_as_half(book))*__half2float(__ushort_as_half(scale));
}
