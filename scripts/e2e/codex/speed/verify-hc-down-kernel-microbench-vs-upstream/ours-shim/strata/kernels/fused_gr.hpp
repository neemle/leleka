// Shim for the microbench only: the 112-byte FusedGrArgs ABI that the sealed chain_window.ptx was built against
// (crates/cuda-driver static_asserts sizeof(FusedGrArgs) == 112 and sizeof(GrMulti) == 912); the header in engine/strata/include
// has later fields (q8_*, s_*), 168 bytes, which the sealed kernels do not know. Only the fields chain_window.cu uses.
#pragma once
#include <cstdint>
namespace strata::kernels {
struct FusedGrArgs {
    const float* R = nullptr;
    float* R_out = nullptr;
    bool apply = false;
    const float* bo_prev = nullptr;
    const float* inj_prev = nullptr;
    const float* w_norm = nullptr;
    const uint16_t* w_down = nullptr;
    const uint16_t* w_up = nullptr;
    const uint16_t* w_inject = nullptr;
    float eps = 1e-6f;
    float* lo = nullptr;
    float* rs = nullptr;
    float* inject_out = nullptr;
    float* mixed = nullptr;
};
constexpr int kFusedGrMaxT = 8;
}  // namespace strata::kernels
