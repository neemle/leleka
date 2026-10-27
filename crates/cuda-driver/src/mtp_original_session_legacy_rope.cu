#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "strata/kernels/rope.hpp"
#include "strata/kernels/mrope.hpp"
using namespace strata::kernels;
extern "C" __global__ void mtp_session_legacy(const float* x,float* out,int rows,int width,int n_rot,float theta_scale,float freq_scale,float corr_low,float corr_high,float ext_factor,float mscale,const int* positions,const int32_t* mtab,RopeTab rt) {
 const int head_dim=width;const float* cos_tab=rt.cos;const float* sin_tab=rt.sin;const int* pos=positions;
    const long long r = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int half = n_rot / 2;
    const float* xr = x + r * head_dim;
    float* orow = out + r * head_dim;

    for (int d = n_rot; d < head_dim; ++d) orow[d] = xr[d];      // the PARTIAL rotation's untouched tail
    for (int i = 0; i < half; ++i) {
        const size_t toff = (size_t) mrope_pos(mtab, pos[r], i) * half;   // the image path's per-pair position
        // THE PAIRING AND THE SIGNS COME FROM `rope_neox_pair`, shared with the indexer's pooling kernel.
        rope_neox_pair(xr[i], xr[half + i], cos_tab[toff + i], sin_tab[toff + i], orow[i], orow[half + i]);
    }
}

