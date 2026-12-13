// Tail-biting bitshift trellis encoder (STRA-412): one block of 256 weights per thread block of 512 threads, one
// thread per trellis node. The arithmetic and its order are those of the CPU encoder in leleka-kar-codec, with no
// contraction to FMA, so both write the same bytes.
//
// Thread t owns node t: it reads the costs of the 8 predecessors o*512+t and writes those of its 8 successors 8t+c.
// A cost of state s lives at slot(s), which keeps both accesses of a warp free of bank conflicts. Each thread keeps
// the predecessor it chose at every step, 3 bits each, and hands it over when the path is traced back.
#include <cuda_fp16.h>
#include <stdint.h>

#define WEIGHTS 256
#define STATES 4096
#define NODES 512
#define THREADS 512
#define BACK_WORDS 26
#define CODE_WORDS 24

struct block_memory {
    float        cost[2][STATES];
    int8_t       table[STATES];
    float        weight[WEIGHTS];
    float        target[WEIGHTS];
    float        importance[WEIGHTS]; // of each weight's squared error, in weight order
    uint16_t     path[WEIGHTS];
    uint16_t     chosen[WEIGHTS];
    double       warp_sum[16];
    float        warp_cost[16];
    uint32_t     warp_state[16];
    uint32_t     hand[2];
    uint32_t     end_state;
    uint32_t     flag;
    float        scale;
};

struct node_thread {
    uint32_t t;
    uint32_t from[8];  // slots of the predecessors, by oldest symbol
    uint32_t to[8];    // slots of the successors, by newest symbol
    float    value[8]; // the code's value of each successor
    uint32_t back[BACK_WORDS];
};

static __device__ __forceinline__ uint32_t slot(const uint32_t s) {
    return (s & ~31u) | ((s ^ (s >> 3)) & 31u);
}

static __device__ __forceinline__ float stored_form(const float scale) {
    return __half2float(__float2half(scale));
}

// Sum of one term per thread; the result is valid in thread 0.
static __device__ __forceinline__ double sum_terms(block_memory & shared, const uint32_t t, double term) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        term = __dadd_rn(term, __shfl_down_sync(0xFFFFFFFFu, term, offset));
    }
    if ((t & 31u) == 0) {
        shared.warp_sum[t / 32] = term;
    }
    __syncthreads();
    double total = 0.0;
    if (t == 0) {
        for (int w = 0; w < 16; ++w) {
            total = __dadd_rn(total, shared.warp_sum[w]);
        }
    }
    return total;
}

// One pass over the 256 targets, read from `shift` on; the costs end in cost[0].
static __device__ __forceinline__ void forward(block_memory & shared, node_thread & node, const uint32_t shift) {
    uint32_t word = 0;
    for (uint32_t step = 0; step < WEIGHTS; ++step) {
        const float * now  = shared.cost[step & 1u];
        float *       next = shared.cost[(step & 1u) ^ 1u];
        float    best   = now[node.from[0]];
        uint32_t oldest = 0;
#pragma unroll
        for (uint32_t o = 1; o < 8; ++o) {
            const float cost = now[node.from[o]];
            if (cost < best) {
                best   = cost;
                oldest = o;
            }
        }
        const float target = shared.target[(step + shift) & (WEIGHTS - 1)];
        const float importance = shared.importance[WEIGHTS - 1 - ((step + shift) & (WEIGHTS - 1))];
#pragma unroll
        for (uint32_t c = 0; c < 8; ++c) {
            const float distance = __fsub_rn(target, node.value[c]);
            next[node.to[c]] = __fadd_rn(best, __fmul_rn(importance, __fmul_rn(distance, distance)));
        }
        word |= oldest << (3 * (step % 10));
        if (step % 10 == 9 || step == WEIGHTS - 1) {
            node.back[step / 10] = word;
            word = 0;
        }
        __syncthreads();
    }
}

// The first state of the smallest final cost among those of node `end` (any node if `end` is not one).
static __device__ __forceinline__ void cheapest_end(block_memory & shared, const node_thread & node, const uint32_t end) {
    float    best  = __int_as_float(0x7f800000);
    uint32_t state = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t c = 0; c < 8; ++c) {
        const uint32_t s = node.t * 8 + c;
        const float cost = shared.cost[0][node.to[c]];
        if ((end >= NODES || (s & (NODES - 1)) == end) && cost < best) {
            best  = cost;
            state = s;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        const float    other_cost  = __shfl_down_sync(0xFFFFFFFFu, best, offset);
        const uint32_t other_state = __shfl_down_sync(0xFFFFFFFFu, state, offset);
        if (other_cost < best || (other_cost == best && other_state < state)) {
            best  = other_cost;
            state = other_state;
        }
    }
    if ((node.t & 31u) == 0) {
        shared.warp_cost[node.t / 32]  = best;
        shared.warp_state[node.t / 32] = state;
    }
    __syncthreads();
    if (node.t == 0) {
        for (int w = 1; w < 16; ++w) {
            if (shared.warp_cost[w] < best || (shared.warp_cost[w] == best && shared.warp_state[w] < state)) {
                best  = shared.warp_cost[w];
                state = shared.warp_state[w];
            }
        }
        shared.end_state = state == 0xFFFFFFFFu ? (end >= NODES ? 0 : end) : state;
    }
    __syncthreads();
}

// Writes path[step] for every step from the last down to `stop`.
static __device__ __forceinline__ void trace_back(block_memory & shared, const node_thread & node, const int stop) {
    uint32_t state = shared.end_state;
    for (int step = WEIGHTS - 1; step >= stop; --step) {
        const uint32_t at = state >> 3;
        if (node.t == at) {
            shared.hand[step & 1] = (node.back[step / 10] >> (3 * (step % 10))) & 7u;
        }
        if (node.t == 0) {
            shared.path[step] = (uint16_t) state;
        }
        __syncthreads();
        state = shared.hand[step & 1] * NODES + at;
    }
}

static __device__ __forceinline__ void start_costs(block_memory & shared, const node_thread & node, const uint32_t end) {
#pragma unroll
    for (uint32_t c = 0; c < 8; ++c) {
        const uint32_t s = node.t * 8 + c;
        const bool allowed = end >= NODES || (s & (NODES - 1)) == end;
        shared.cost[0][node.to[c]] = allowed ? 0.0f : __int_as_float(0x7f800000);
    }
    __syncthreads();
}

// The path that closes on itself: a free pass over the targets rotated by half puts the seam in the middle, and its
// node at the seam is then fixed at both ends of the real pass.
static __device__ __forceinline__ void search_tail_biting(block_memory & shared, node_thread & node) {
    start_costs(shared, node, NODES);
    forward(shared, node, WEIGHTS / 2);
    cheapest_end(shared, node, NODES);
    trace_back(shared, node, WEIGHTS / 2 - 1);
    const uint32_t seam = shared.path[WEIGHTS / 2 - 1] & (NODES - 1);
    __syncthreads();
    start_costs(shared, node, seam);
    forward(shared, node, 0);
    cheapest_end(shared, node, seam);
    trace_back(shared, node, 0);
}

struct best_found {
    double   error;
    uint16_t scale;
};

// Keeps the path at `scale` (as stored in f16) if it is the closest encoding so far.
static __device__ __forceinline__ void offer(
        block_memory & shared, const uint32_t t, const float scale, best_found & best) {
    const __half stored = __float2half(scale);
    double term = 0.0;
    if (t < WEIGHTS) {
        const float value = __fmul_rn((float) shared.table[shared.path[t]], __half2float(stored));
        const double distance = (double) __fsub_rn(shared.weight[WEIGHTS - 1 - t], value);
        term = __dmul_rn((double) shared.importance[WEIGHTS - 1 - t], __dmul_rn(distance, distance));
    }
    const double error = sum_terms(shared, t, term);
    if (t == 0) {
        shared.flag = error < best.error ? 1u : 0u;
        if (shared.flag != 0) {
            best.error = error;
            best.scale = __half_as_ushort(stored);
        }
    }
    __syncthreads();
    if (t < WEIGHTS && shared.flag != 0) {
        shared.chosen[t] = shared.path[t];
    }
    __syncthreads();
}

// The least-squares scale of the path; valid in thread 0.
static __device__ __forceinline__ float least_squares_scale(block_memory & shared, const uint32_t t) {
    double cross = 0.0, power = 0.0;
    if (t < WEIGHTS) {
        const double value = (double) shared.table[shared.path[t]];
        const double weighted = __dmul_rn((double) shared.importance[WEIGHTS - 1 - t], value);
        cross = __dmul_rn((double) shared.weight[WEIGHTS - 1 - t], weighted);
        power = __dmul_rn(value, weighted);
    }
    const double cross_sum = sum_terms(shared, t, cross);
    __syncthreads();
    const double power_sum = sum_terms(shared, t, power);
    if (power_sum <= 0.0) {
        return 0.0f;
    }
    const double ratio = cross_sum / power_sum;
    return (float) (ratio > 0.0 ? ratio : 0.0);
}

static __device__ __forceinline__ float publish_scale(block_memory & shared, const uint32_t t, const float scale) {
    __syncthreads();
    if (t == 0) {
        shared.scale = scale;
    }
    __syncthreads();
    return shared.scale;
}

// The scale the search starts at: the block's root mean square over the code's, summed in weight order.
static __device__ __forceinline__ float natural_scale(const block_memory & shared, const float code_rms) {
    float sum = 0.0f;
    for (int i = 0; i < WEIGHTS; ++i) {
        sum = __fadd_rn(sum, __fmul_rn(shared.weight[i], shared.weight[i]));
    }
    return __fdiv_rn(__fsqrt_rn(__fdiv_rn(sum, (float) WEIGHTS)), code_rms);
}

static __device__ __forceinline__ void set_up(
        block_memory & shared, node_thread & node, const float * weights, const float * importance,
        const int8_t * values) {
    const uint32_t t = node.t;
    if (t < WEIGHTS) {
        shared.weight[t] = weights[t];
        shared.importance[t] = importance[t];
    }
    for (uint32_t i = t; i < STATES; i += THREADS) {
        shared.table[i] = values[i];
    }
#pragma unroll
    for (uint32_t n = 0; n < 8; ++n) {
        node.from[n]  = slot(n * NODES + t);
        node.to[n]    = slot(t * 8 + n);
        node.value[n] = (float) values[t * 8 + n];
    }
    __syncthreads();
}

// The symbols of the chosen path, weight 0 first, as a little-endian bit stream.
static __device__ __forceinline__ void pack(const block_memory & shared, const uint32_t t, uint32_t * codes) {
    if (t >= CODE_WORDS) {
        return;
    }
    uint32_t word = 0;
    for (int i = (int) (32 * t) / 3; i < WEIGHTS && 3 * i < (int) (32 * t + 32); ++i) {
        const uint32_t symbol = shared.chosen[WEIGHTS - 1 - i] & 7u;
        const int at = 3 * i - (int) (32 * t);
        word |= at >= 0 ? symbol << at : symbol >> -at;
    }
    codes[t] = word;
}

// Noise shaping (STRA-412): the error e = w - s q counts sum_j d_j e_j^2 + sum_r (v_r . e)^2, for the importance d
// and `rank` directions v_r of 256 values. A target shifted by sum_r a_r v_r / d makes the weighted search minimise
// sum d e^2 + 2 sum_r a_r (v_r . e); a_r is stepped towards v_r . e over `iterations` searches and the path of the
// smallest true cost is kept.
#define MAX_RANK 16

struct shaping {
    double  dot_weights[MAX_RANK]; // v_r . w
    double  dot_path[MAX_RANK];    // v_r . (the path's values)
    double  norm[MAX_RANK];        // sum v_r^2 / d
    float   alpha[MAX_RANK];
    double  cross, power, energy;  // sums of d w values, d values^2, d w^2
};

// Keeps the current path at `scale` (as stored in f16) if its shaped cost is the smallest so far; thread 0 decides.
static __device__ __forceinline__ void offer_shaped(
        block_memory & shared, const shaping & shape, const uint32_t t, const int rank, const float scale,
        best_found & best) {
    __syncthreads();
    if (t == 0) {
        const __half stored = __float2half(scale);
        const double s = (double) __half2float(stored);
        double cost = shape.energy;
        cost = cost - 2.0 * s * shape.cross;
        cost = cost + s * s * shape.power;
        for (int r = 0; r < rank; ++r) {
            const double along = shape.dot_weights[r] - s * shape.dot_path[r];
            cost = cost + along * along;
        }
        shared.flag = cost < best.error ? 1u : 0u;
        if (shared.flag != 0) {
            best.error = cost;
            best.scale = __half_as_ushort(stored);
        }
    }
    __syncthreads();
    if (t < WEIGHTS && shared.flag != 0) {
        shared.chosen[t] = shared.path[t];
    }
    __syncthreads();
}

// The sums of the current path that its cost and the next shift need.
static __device__ __forceinline__ void project_path(
        block_memory & shared, shaping & shape, const uint32_t t, const int rank, const float * __restrict__ vectors) {
    double value = 0.0, weight = 0.0, weighted = 0.0;
    if (t < WEIGHTS) {
        value    = (double) shared.table[shared.path[t]];
        weight   = (double) shared.weight[WEIGHTS - 1 - t];
        weighted = (double) shared.importance[WEIGHTS - 1 - t] * value;
    }
    const double cross = sum_terms(shared, t, weight * weighted);
    __syncthreads();
    const double power = sum_terms(shared, t, value * weighted);
    __syncthreads();
    if (t == 0) {
        shape.cross = cross;
        shape.power = power;
    }
    for (int r = 0; r < rank; ++r) {
        const double along = t < WEIGHTS ? (double) vectors[r * WEIGHTS + (WEIGHTS - 1 - t)] : 0.0;
        __syncthreads();
        const double total = sum_terms(shared, t, along * value);
        if (t == 0) {
            shape.dot_path[r] = total;
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ void prepare_shaping(
        block_memory & shared, shaping & shape, const uint32_t t, const int rank, const float * __restrict__ vectors) {
    const double weight = t < WEIGHTS ? (double) shared.weight[t] : 0.0;
    const double inverse = t < WEIGHTS ? 1.0 / (double) shared.importance[t] : 0.0;
    const double importance = t < WEIGHTS ? (double) shared.importance[t] : 0.0;
    const double energy = sum_terms(shared, t, weight * (importance * weight));
    if (t == 0) {
        shape.energy = energy;
    }
    for (int r = 0; r < rank; ++r) {
        const double along = t < WEIGHTS ? (double) vectors[r * WEIGHTS + t] : 0.0;
        __syncthreads();
        const double dot = sum_terms(shared, t, along * weight);
        __syncthreads();
        const double norm = sum_terms(shared, t, along * along * inverse);
        if (t == 0) {
            shape.dot_weights[r] = dot;
            shape.norm[r] = norm;
            shape.alpha[r] = 0.0f;
        }
    }
    __syncthreads();
}

// Grid: one thread block of 32 x 16 per block of weights; `which[block]` picks the block's `rank` directions.
extern "C" __global__ void __launch_bounds__(THREADS) kar_trellis_encode_shaped(
        const float * __restrict__ weights, const int8_t * __restrict__ values, uint32_t * __restrict__ codes,
        uint16_t * __restrict__ scales, const float code_rms, const float * __restrict__ importance,
        const float * __restrict__ directions, const uint32_t * __restrict__ which, const uint32_t rank_given,
        const uint32_t iterations) {
    __shared__ block_memory shared;
    __shared__ shaping shape;
    node_thread node;
    node.t = threadIdx.x + 32 * threadIdx.y;
    const uint32_t t = node.t;
    const size_t first = (size_t) blockIdx.x * WEIGHTS;
    const int rank = rank_given < MAX_RANK ? (int) rank_given : MAX_RANK;
    const float * vectors = directions + (size_t) which[blockIdx.x] * rank * WEIGHTS;
    set_up(shared, node, weights + first, importance + first, values);
    prepare_shaping(shared, shape, t, rank, vectors);
    best_found best = { __hiloint2double(0x7ff00000, 0), 0 };
    float scale = publish_scale(shared, t, t == 0 ? stored_form(natural_scale(shared, code_rms)) : 0.0f);
    for (uint32_t round = 0; round < iterations && scale > 0.0f; ++round) {
        if (t < WEIGHTS) {
            const int column = WEIGHTS - 1 - t;
            float shift = 0.0f;
            for (int r = 0; r < rank; ++r) {
                shift = __fadd_rn(shift, __fmul_rn(shape.alpha[r], vectors[r * WEIGHTS + column]));
            }
            const float goal = __fadd_rn(shared.weight[column], __fdiv_rn(shift, shared.importance[column]));
            shared.target[t] = __fdiv_rn(goal, scale);
        }
        __syncthreads();
        search_tail_biting(shared, node);
        project_path(shared, shape, t, rank, vectors);
        offer_shaped(shared, shape, t, rank, scale, best);
        float fitted = 0.0f, plain = 0.0f;
        if (t == 0) {
            double cross = shape.cross, power = shape.power;
            if (power > 0.0) {
                const double ratio = cross / power;
                plain = (float) (ratio > 0.0 ? ratio : 0.0);
            }
            for (int r = 0; r < rank; ++r) {
                cross = cross + shape.dot_weights[r] * shape.dot_path[r];
                power = power + shape.dot_path[r] * shape.dot_path[r];
                const double along = shape.dot_weights[r] - (double) scale * shape.dot_path[r];
                const double alpha = (double) shape.alpha[r];
                shape.alpha[r] = (float) (alpha + (along - alpha) / (1.0 + shape.norm[r]));
            }
            if (power > 0.0) {
                const double ratio = cross / power;
                fitted = (float) (ratio > 0.0 ? ratio : 0.0);
            }
        }
        fitted = publish_scale(shared, t, fitted);
        offer_shaped(shared, shape, t, rank, fitted, best);
        plain = publish_scale(shared, t, plain);
        offer_shaped(shared, shape, t, rank, plain, best);
        // The search's scale is refitted once, by the plain error; later searches differ by their shift only.
        if (round == 0 && stored_form(plain) > 0.0f) {
            scale = stored_form(plain);
        }
    }
    const bool nothing = publish_scale(shared, t, __isinf(best.error) ? 1.0f : 0.0f) != 0.0f;
    if (nothing && t < WEIGHTS) {
        shared.chosen[t] = 0;
    }
    __syncthreads();
    pack(shared, t, codes + (size_t) blockIdx.x * CODE_WORDS);
    if (t == 0) {
        scales[blockIdx.x] = best.scale;
    }
}

// Grid: one thread block of 32 x 16 per block of weights.
extern "C" __global__ void __launch_bounds__(THREADS) kar_trellis_encode(
        const float * __restrict__ weights, const int8_t * __restrict__ values, uint32_t * __restrict__ codes,
        uint16_t * __restrict__ scales, const float code_rms, const float * __restrict__ importance) {
    __shared__ block_memory shared;
    node_thread node;
    node.t = threadIdx.x + 32 * threadIdx.y;
    const uint32_t t = node.t;
    const size_t first = (size_t) blockIdx.x * WEIGHTS;
    set_up(shared, node, weights + first, importance + first, values);
    best_found best = { __hiloint2double(0x7ff00000, 0), 0 };
    float scale = publish_scale(shared, t, t == 0 ? stored_form(natural_scale(shared, code_rms)) : 0.0f);
    // One encode and one refit, each path offered at its own scale and at its least-squares scale.
    for (int round = 0; round < 2 && scale > 0.0f; ++round) {
        if (t < WEIGHTS) {
            shared.target[t] = __fdiv_rn(shared.weight[WEIGHTS - 1 - t], scale);
        }
        __syncthreads();
        search_tail_biting(shared, node);
        offer(shared, t, scale, best);
        const float fitted = publish_scale(shared, t, least_squares_scale(shared, t));
        offer(shared, t, fitted, best);
        const float next = stored_form(fitted);
        if (next == scale) {
            break;
        }
        scale = next;
    }
    // A block of zeros, or one too small for any f16 scale.
    const bool nothing = publish_scale(shared, t, __isinf(best.error) ? 1.0f : 0.0f) != 0.0f;
    if (nothing && t < WEIGHTS) {
        shared.chosen[t] = 0;
    }
    __syncthreads();
    pack(shared, t, codes + (size_t) blockIdx.x * CODE_WORDS);
    if (t == 0) {
        scales[blockIdx.x] = best.scale;
    }
}
