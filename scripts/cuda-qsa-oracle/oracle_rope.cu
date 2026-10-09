#include "../../engine/strata/src/kernels/cuda/native_rope.cu"
extern "C" void oracle_rope(const float*x,float*y,int c,int n,const int*p,cudaStream_t s) {
 strata::kernels::native_rope_apply(x,y,n,c,64,strata::kernels::RopeScaling{},p,s);
}
