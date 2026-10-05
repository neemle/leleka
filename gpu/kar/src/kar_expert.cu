#include "kar_expert.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace strata::kar {
namespace {
bool check(cudaError_t rc, const char* what, std::string& error) {
    if (rc == cudaSuccess) return true;
    error = std::string(what) + ": " + cudaGetErrorString(rc);
    return false;
}
bool within(uint64_t base, uint64_t relative, uint64_t length, size_t bytes) {
    return base <= bytes && relative <= bytes - base && length <= bytes - base - relative;
}
uint64_t align256(uint64_t n) { return (n + 255) & ~uint64_t(255); }

__global__ void decode(const uint8_t* packet, float* weights, uint32_t values,
                       uint32_t level, uint32_t words, uint32_t book_bytes) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    const auto* book = reinterpret_cast<const __half*>(packet);
    const auto* scale = reinterpret_cast<const __half*>(packet + book_bytes);
    const auto* planes = reinterpret_cast<const uint32_t*>(packet + book_bytes + words * 2);
    uint32_t code = 0;
    for (uint32_t p = 0; p < level; ++p)
        code = (code << 1) | ((planes[p * words + i / 32] >> (i % 32)) & 1u);
    weights[i] = __half2float(book[code]) * __half2float(scale[i / 32]);
}

// A deliberately plain F32 reduction. This establishes the integration contract,
// not a fast kernel or parity with the native quantized activation arithmetic.
__global__ void multiply(const float* weights, const float* input, float* output,
                         uint32_t cols, uint32_t rows) {
    __shared__ float partial[256];
    const uint32_t row = blockIdx.x, token = blockIdx.y, lane = threadIdx.x;
    float sum = 0;
    for (uint32_t c = lane; c < cols; c += blockDim.x)
        sum = __fadd_rn(sum, __fmul_rn(weights[uint64_t(row) * cols + c],
                                      input[uint64_t(token) * cols + c]));
    partial[lane] = sum;
    __syncthreads();
    for (uint32_t stride = 128; stride; stride >>= 1) {
        if (lane < stride) partial[lane] = __fadd_rn(partial[lane], partial[lane + stride]);
        __syncthreads();
    }
    if (lane == 0) output[uint64_t(token) * rows + row] = partial[0];
}
__global__ void activate(float* gate, const float* up, uint32_t values) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < values) gate[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
}
}

struct ResidentExpert::Impl {
    uint32_t hidden=0, ff=0, level=0, max_tokens=0, tokens=0, words=0, books=0;
    uint64_t packet=0, scratch=0;
    bool staged=false, pending=false, failed=false;
    cudaStream_t stream=nullptr;
    cudaEvent_t done=nullptr;
    uint8_t* compressed=nullptr;
    uint8_t* host_packet=nullptr;
    float *weights=nullptr, *x=nullptr, *gate=nullptr, *up=nullptr, *out=nullptr;
    float *host_x=nullptr, *host_out=nullptr;
    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (done) cudaEventDestroy(done);
        for (void* p : {static_cast<void*>(compressed), static_cast<void*>(weights),
                       static_cast<void*>(x), static_cast<void*>(gate),
                       static_cast<void*>(up), static_cast<void*>(out)}) if (p) cudaFree(p);
        if (host_packet) cudaFreeHost(host_packet);
        if (host_x) cudaFreeHost(host_x);
        if (host_out) cudaFreeHost(host_out);
        if (stream) cudaStreamDestroy(stream);
    }
};
ResidentExpert::ResidentExpert() = default;
ResidentExpert::~ResidentExpert() = default;
uint64_t ResidentExpert::resident_bytes() const { return impl_ ? impl_->packet * 3 : 0; }
uint64_t ResidentExpert::scratch_bytes() const { return impl_ ? impl_->scratch : 0; }

bool ResidentExpert::open(uint32_t hidden, uint32_t ff, uint32_t level,
                          uint32_t max_tokens, std::string& error) {
    if (impl_) { error="expert is already open"; return false; }
    if (!hidden || !ff || hidden > 16384 || ff > 16384 || hidden % 32 || ff % 32 ||
        level < 1 || level > 8 || !max_tokens || max_tokens > 8 ||
        uint64_t(hidden) * ff > 16'777'216) {
        error="unsupported bounded expert geometry/level/token count"; return false;
    }
    auto p=std::make_unique<Impl>();
    p->hidden=hidden; p->ff=ff; p->level=level; p->max_tokens=max_tokens;
    p->words=hidden*ff/32; p->books=(1u<<level)*2;
    p->packet=align256(p->books + uint64_t(p->words)*(2+4*level));
    p->scratch=uint64_t(hidden)*ff*4 + uint64_t(max_tokens)*(hidden*2+ff*2)*4;
    size_t free=0,total=0;
    if (!check(cudaMemGetInfo(&free,&total),"expert memory query",error)) return false;
    const uint64_t headroom=std::max<uint64_t>(512ull<<20,total/16);
    if (free < headroom || p->packet*3+p->scratch > free-headroom) {
        error="expert budget would cross GPU headroom"; return false;
    }
    if (!check(cudaStreamCreateWithFlags(&p->stream,cudaStreamNonBlocking),"expert stream",error) ||
        !check(cudaEventCreateWithFlags(&p->done,cudaEventDisableTiming),"expert event",error) ||
        !check(cudaMalloc(&p->compressed,p->packet*3),"expert compressed allocation",error) ||
        !check(cudaMalloc(&p->weights,uint64_t(hidden)*ff*4),"expert matrix scratch",error) ||
        !check(cudaMalloc(&p->x,uint64_t(max_tokens)*hidden*4),"expert input",error) ||
        !check(cudaMalloc(&p->out,uint64_t(max_tokens)*hidden*4),"expert output",error) ||
        !check(cudaMalloc(&p->gate,uint64_t(max_tokens)*ff*4),"expert gate",error) ||
        !check(cudaMalloc(&p->up,uint64_t(max_tokens)*ff*4),"expert up",error) ||
        !check(cudaMallocHost(&p->host_packet,p->packet*3),"expert host staging",error) ||
        !check(cudaMallocHost(&p->host_x,uint64_t(max_tokens)*hidden*4),"expert host input",error) ||
        !check(cudaMallocHost(&p->host_out,uint64_t(max_tokens)*hidden*4),"expert host output",error)) return false;
    impl_=std::move(p); return true;
}

bool ResidentExpert::stage(const uint8_t* archive, size_t bytes,
                           const kar_tensor_info& gate, const kar_tensor_info& up,
                           const kar_tensor_info& down, uint32_t expert, std::string& error) {
    if (!impl_ || impl_->pending || impl_->failed || !archive) {
        error="expert staging requires an idle healthy instance"; return false;
    }
    auto& p=*impl_; p.staged=false;
    const kar_tensor_info* records[]={&gate,&up,&down};
    // Validate all slices before touching staging or enqueuing a copy.
    for (uint32_t role=0;role<3;++role) {
        const auto& t=*records[role];
        const uint32_t cols=role==2?p.ff:p.hidden, rows=role==2?p.hidden:p.ff;
        const uint64_t first_word=uint64_t(expert)*p.words;
        if (t.storage_class!=KAR_NESTED || t.nesting!=KAR_TOPDOWN || t.group!=32 ||
            t.n_dims!=3 || t.dims[0]!=cols || t.dims[1]!=rows || t.dims[2]>65536 ||
            expert>=t.dims[2] || p.level<t.planes_min || p.level>t.planes_max ||
            t.n_elements!=uint64_t(cols)*rows*t.dims[2] ||
            !within(t.books_offset,((1ull<<p.level)-2)*2,p.books,bytes) ||
            !within(t.scales_offset,first_word*2,uint64_t(p.words)*2,bytes)) {
            error="KAR expert tensor geometry or archive bounds mismatch"; return false;
        }
        for (uint32_t plane=0;plane<p.level;++plane)
            if (!within(t.planes_offset,uint64_t(plane)*t.plane_stride_bytes+first_word*4,
                        uint64_t(p.words)*4,bytes)) {
                error="KAR expert plane outside archive"; return false;
            }
    }
    std::memset(p.host_packet,0,p.packet*3);
    for (uint32_t role=0;role<3;++role) {
        const auto& t=*records[role]; auto* dst=p.host_packet+role*p.packet;
        const uint64_t first_word=uint64_t(expert)*p.words;
        std::memcpy(dst,archive+t.books_offset+((1ull<<p.level)-2)*2,p.books);
        std::memcpy(dst+p.books,archive+t.scales_offset+first_word*2,uint64_t(p.words)*2);
        for (uint32_t plane=0;plane<p.level;++plane)
            std::memcpy(dst+p.books+uint64_t(p.words)*(2+plane*4),
                        archive+t.planes_offset+uint64_t(plane)*t.plane_stride_bytes+first_word*4,
                        uint64_t(p.words)*4);
    }
    // Blocking on this stream's copy protects host staging reuse on consecutive stage calls.
    if (!check(cudaMemcpyAsync(p.compressed,p.host_packet,p.packet*3,cudaMemcpyHostToDevice,p.stream),"expert upload",error) ||
        !check(cudaStreamSynchronize(p.stream),"expert upload completion",error)) {
        p.failed=true; return false;
    }
    p.staged=true; return true;
}

bool ResidentExpert::run(const float* input, uint32_t tokens, std::string& error) {
    if (!impl_ || impl_->pending || impl_->failed || !impl_->staged || !input ||
        !tokens || tokens>impl_->max_tokens) { error="expert run state/shape invalid"; return false; }
    auto& p=*impl_;
    for (uint64_t i=0;i<uint64_t(tokens)*p.hidden;++i)
        if (!std::isfinite(input[i])) { error="expert input contains nonfinite values"; return false; }
    std::memcpy(p.host_x,input,uint64_t(tokens)*p.hidden*4); p.tokens=tokens;
    p.pending=true;
    if (!check(cudaMemcpyAsync(p.x,p.host_x,uint64_t(tokens)*p.hidden*4,cudaMemcpyHostToDevice,p.stream),"expert input upload",error)) {
        p.failed=true; return false;
    }
    for (uint32_t role=0;role<3;++role) {
        decode<<<(p.hidden*p.ff+255)/256,256,0,p.stream>>>(p.compressed+role*p.packet,p.weights,
            p.hidden*p.ff,p.level,p.words,p.books);
        const uint32_t cols=role==2?p.ff:p.hidden, rows=role==2?p.hidden:p.ff;
        multiply<<<dim3(rows,tokens),256,0,p.stream>>>(p.weights,role==2?p.gate:p.x,
            role==0?p.gate:(role==1?p.up:p.out),cols,rows);
        if (role==1) activate<<<(tokens*p.ff+255)/256,256,0,p.stream>>>(p.gate,p.up,tokens*p.ff);
    }
    if (!check(cudaGetLastError(),"expert kernels",error) ||
        !check(cudaMemcpyAsync(p.host_out,p.out,uint64_t(tokens)*p.hidden*4,cudaMemcpyDeviceToHost,p.stream),"expert result",error) ||
        !check(cudaEventRecord(p.done,p.stream),"expert completion",error)) {
        p.failed=true; return false;
    }
    return true;
}
bool ResidentExpert::finish(float* output, std::string& error) {
    if (!impl_ || !impl_->pending || impl_->failed || !output) {
        error="expert finish without a healthy pending run"; return false;
    }
    auto& p=*impl_;
    if (!check(cudaEventSynchronize(p.done),"expert wait",error)) { p.failed=true; return false; }
    p.pending=false;
    for (uint64_t i=0;i<uint64_t(p.tokens)*p.hidden;++i)
        if (!std::isfinite(p.host_out[i])) { p.failed=true; error="expert produced nonfinite output"; return false; }
    std::memcpy(output,p.host_out,uint64_t(p.tokens)*p.hidden*4); return true;
}
bool ResidentExpert::inspect_matrix(uint32_t role, float* output, std::string& error) {
    if (!impl_ || impl_->pending || impl_->failed || !impl_->staged || role>2 || !output) {
        error="expert matrix inspection requires idle resident state"; return false;
    }
    auto& p=*impl_;
    decode<<<(p.hidden*p.ff+255)/256,256,0,p.stream>>>(p.compressed+role*p.packet,p.weights,
        p.hidden*p.ff,p.level,p.words,p.books);
    if (!check(cudaGetLastError(),"expert inspection decode",error) ||
        !check(cudaMemcpyAsync(output,p.weights,uint64_t(p.hidden)*p.ff*4,cudaMemcpyDeviceToHost,p.stream),"expert inspection copy",error) ||
        !check(cudaStreamSynchronize(p.stream),"expert inspection wait",error)) {
        p.failed=true; return false;
    }
    return true;
}
} // namespace strata::kar
