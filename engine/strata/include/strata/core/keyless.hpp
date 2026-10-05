#pragma once
#include "strata/core/layout.hpp"
#include <string>
namespace strata::core {
bool keyless_load(const char* path, const WeightTable& weights, const ModelGeometry& g, std::string& error);
const float* keyless_routing(int64_t layer);
}
namespace strata::kernels {
// In-place, one independent matrix for each query head. No cached keys are produced.
void keyless_route_query(float* q, const float* output_major_matrices, int64_t tokens, int heads, int dim, void* stream);
}
