// Stub of <cublas_v2.h>: only the handle and status names ggml-cuda/common.cuh mentions.
#pragma once
#include "cuda_stub.h"
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasComputeType_t;
typedef int cudaDataType_t;
enum { CUBLAS_STATUS_SUCCESS = 0 };
#define CUBLAS_TF32_TENSOR_OP_MATH 3
cublasStatus_t cublasCreate(cublasHandle_t*);
cublasStatus_t cublasDestroy(cublasHandle_t);
cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t);
cublasStatus_t cublasSetMathMode(cublasHandle_t, int);
