// Host-only stand-in for <cuda_runtime.h> so the Original's sampler_parity.cpp host reference
// (host_philox_uniform, sampled_reference, mirror_select, mirror_pick) can be compiled UNMODIFIED
// on a machine without CUDA. Nothing here is ever called by the fixture generator; every entry
// point aborts. The declarations only have to be enough for the file to parse.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstddef>

typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeThreadLocal = 1 };

[[noreturn]] inline void oracle_stub_abort() { std::fprintf(stderr, "cuda stub called\n"); std::abort(); }
inline const char* cudaGetErrorString(cudaError_t) { oracle_stub_abort(); }
template <class T> inline cudaError_t cudaMalloc(T**, size_t) { oracle_stub_abort(); }
inline cudaError_t cudaFree(void*) { oracle_stub_abort(); }
inline cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { oracle_stub_abort(); }
inline cudaError_t cudaMemset(void*, int, size_t) { oracle_stub_abort(); }
inline cudaError_t cudaStreamCreate(cudaStream_t*) { oracle_stub_abort(); }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { oracle_stub_abort(); }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { oracle_stub_abort(); }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { oracle_stub_abort(); }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*) { oracle_stub_abort(); }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, unsigned long long) { oracle_stub_abort(); }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { oracle_stub_abort(); }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { oracle_stub_abort(); }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { oracle_stub_abort(); }
inline cudaError_t cudaEventCreate(cudaEvent_t*) { oracle_stub_abort(); }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { oracle_stub_abort(); }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr) { oracle_stub_abort(); }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { oracle_stub_abort(); }
inline cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t) { oracle_stub_abort(); }
