// Stub of <cuda_fp8.h>.
#pragma once
#include "cuda_stub.h"
#if defined(__CUDA__)
#pragma clang force_cuda_host_device begin
#endif
typedef unsigned char __nv_fp8_storage_t;
struct __nv_fp8_e4m3 { __nv_fp8_storage_t __x; __nv_fp8_e4m3() = default; __nv_fp8_e4m3(float); __nv_fp8_e4m3(double); __nv_fp8_e4m3(int); operator float() const; };
struct __nv_fp8_e5m2 { __nv_fp8_storage_t __x; __nv_fp8_e5m2() = default; __nv_fp8_e5m2(float); __nv_fp8_e5m2(double); operator float() const; };
#if defined(__CUDA__)
#pragma clang force_cuda_host_device end
#endif
