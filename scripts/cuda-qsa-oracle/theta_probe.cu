// Diagnostic only. Same powf word through a runtime parameter or fixed literal;
// compare CUDA12.8 cubin and driver PTX JIT without changing either oracle.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
__device__ void report(float scale,float*out){
 float log=__log2f(scale),power=powf(scale,3.0f),angle=power;
 out[0]=scale;out[1]=log;out[2]=power;out[3]=cosf(angle);out[4]=sinf(angle);
}
extern "C" __global__ void probe_dynamic(float scale,float*out){report(scale,out);}
extern "C" __global__ void probe_literal(float*out){report(__uint_as_float(0x3f1ab32bu),out);}
int main(int argc,char**argv){
 if(argc!=2)return 2;cudaSetDevice(0);cudaFree(nullptr);cudaStream_t stream;cudaStreamCreate(&stream);
 float*output;cudaMalloc(&output,20);float scale;uint32_t word=0x3f1ab32bu;std::memcpy(&scale,&word,4);float values[5];
 auto print=[&](const char*name){cudaDeviceSynchronize();cudaMemcpy(values,output,20,cudaMemcpyDeviceToHost);std::printf("%s",name);for(float x:values){uint32_t b;std::memcpy(&b,&x,4);std::printf(" %08x",b);}std::puts("");};
 probe_dynamic<<<1,1,0,stream>>>(scale,output);print("cubin_dynamic");probe_literal<<<1,1,0,stream>>>(output);print("cubin_literal");
 CUmodule module;if(cuModuleLoad(&module,argv[1])!=CUDA_SUCCESS)return 3;CUfunction f;
 cuModuleGetFunction(&f,module,"probe_dynamic");void*dynamic[]={&scale,&output};cuLaunchKernel(f,1,1,1,1,1,1,0,reinterpret_cast<CUstream>(stream),dynamic,nullptr);print("jit_dynamic");
 cuModuleGetFunction(&f,module,"probe_literal");void*literal[]={&output};cuLaunchKernel(f,1,1,1,1,1,1,0,reinterpret_cast<CUstream>(stream),literal,nullptr);print("jit_literal");
 cudaFree(output);cuModuleUnload(module);cudaStreamDestroy(stream);return cudaGetLastError()==cudaSuccess?0:4;
}
