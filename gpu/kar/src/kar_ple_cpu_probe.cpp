// Checks the experimental Strata PLE reader against the independent Rust KAR oracle.
// The archive is validated by PleTable::open_kar before any row is decoded.
#include "strata/kernels/ngram.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
bool parse_u32(const char* input, uint32_t& value) {
    const std::string text(input);
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

uint64_t fnv_f32(const float* values, size_t count) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < count; ++i) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(&values[i]);
        for (size_t byte = 0; byte < sizeof(float); ++byte) {
            hash ^= bytes[byte];
            hash *= 0x100000001b3ULL;
        }
    }
    return hash;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

int compare_random(int argc, char** argv) {
    if (argc != 9) {
        std::fprintf(stderr, "usage: strata_next_kar_ple_probe --compare-random ARCHIVE LEVEL GGUF ROW_COUNT SEED REPEATS MAX_ROW\n");
        return 2;
    }
    uint32_t level = 0, count = 0, seed = 0, repeats = 0, max_row = 0;
    if (!parse_u32(argv[3], level) || level < 1 || level > 8 ||
        !parse_u32(argv[5], count) || count < 16 || count > 100000 || count % 16 ||
        !parse_u32(argv[6], seed) || !parse_u32(argv[7], repeats) ||
        repeats < 1 || repeats > 30 || !parse_u32(argv[8], max_row) || max_row == 0) return 2;
    strata::kernels::PleTable native, kar;
    std::string err;
    if (!native.open(argv[4], err) || !kar.open_kar(argv[2], level, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (max_row > native.rows() || max_row > kar.rows()) return 2;
    std::vector<uint32_t> rows;
    rows.reserve(count);
    uint64_t state = (uint64_t{seed} << 32) | 0x9e3779b97f4a7c15ull;
    for (uint32_t i = 0; i < count; ++i) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        rows.push_back(static_cast<uint32_t>(
            (state * 0x2545f4914f6cdd1dull) % max_row));
    }
    std::vector<float> native_values(size_t(count) * strata::kernels::PLE_HEAD_DIM);
    std::vector<float> kar_values(native_values.size());
    auto run = [&](strata::kernels::PleTable& table, std::vector<float>& values,
                   double& elapsed_ms) -> bool {
        const auto start = std::chrono::steady_clock::now();
        if (!table.gather_batch(rows.data(), count / 16, values.data(), err)) return false;
        elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return true;
    };
    double native_warmup = 0, kar_warmup = 0;
    if (!run(native, native_values, native_warmup) ||
        !run(kar, kar_values, kar_warmup)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<double> native_times, kar_times;
    for (uint32_t i = 0; i < repeats; ++i) {
        double native_ms = 0, kar_ms = 0;
        if (i % 2 == 0) {
            if (!run(native, native_values, native_ms) || !run(kar, kar_values, kar_ms)) break;
        } else if (!run(kar, kar_values, kar_ms) || !run(native, native_values, native_ms)) break;
        native_times.push_back(native_ms);
        kar_times.push_back(kar_ms);
    }
    if (native_times.size() != repeats || kar_times.size() != repeats) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("rows=%u seed=%u max_row=%u repeats=%u\n", count, seed, max_row, repeats);
    std::printf("native_first_ms=%.6f kar_first_ms=%.6f native_warm_median_ms=%.6f kar_warm_median_ms=%.6f\n",
                native_warmup, kar_warmup, median(native_times), median(kar_times));
    std::printf("native_fnv1a64=%016llx kar_fnv1a64=%016llx\n",
                static_cast<unsigned long long>(fnv_f32(native_values.data(), native_values.size())),
                static_cast<unsigned long long>(fnv_f32(kar_values.data(), kar_values.size())));
    return 0;
}

int compare_gpu_batch(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: strata_next_kar_ple_probe --compare-gpu-batch ARCHIVE CACHE_MIB ROW_COUNT START_ROW\n");
        return 2;
    }
    uint32_t cache_mib = 0, count = 0, start_row = 0;
    if (!parse_u32(argv[3], cache_mib) || cache_mib < 1 || cache_mib > 1024 ||
        !parse_u32(argv[4], count) || count == 0 || count > 131072 || count % 16 ||
        !parse_u32(argv[5], start_row)) return 2;
    strata::kernels::PleTable table;
    std::string err;
    if (!table.open_kar(argv[2], 2, err) || !table.enable_kar_gpu_cache(cache_mib, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (uint64_t(start_row) + count > table.rows()) return 2;
    std::vector<uint32_t> rows(count);
    for (uint32_t i = 0; i < count; ++i) rows[i] = start_row + i;
    std::vector<float> cpu(size_t(count) * strata::kernels::PLE_HEAD_DIM);
    std::vector<float> gpu(cpu.size());
    if (!table.gather_batch(rows.data(), count / 16, cpu.data(), err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    float* device = nullptr;
    cudaStream_t stream = nullptr;
    int result = 1;
    do {
        if (cudaMalloc(&device, gpu.size() * sizeof(float)) != cudaSuccess ||
            cudaStreamCreate(&stream) != cudaSuccess) break;
        if (!table.gather_batch_device(rows.data(), count / 16, device, stream, err) ||
            cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpy(gpu.data(), device, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "GPU gather: %s\n", err.c_str());
            break;
        }
        if (std::memcmp(gpu.data(), cpu.data(), gpu.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "CPU/GPU PLE batch mismatch\n");
            break;
        }
        std::printf("rows=%u start=%u cache_mib=%u cpu_gpu_parity=exact fnv1a64=%016llx\n%s\n",
                    count, start_row, cache_mib,
                    static_cast<unsigned long long>(fnv_f32(gpu.data(), gpu.size())),
                    table.io_report().c_str());
        result = 0;
    } while (false);
    if (stream) cudaStreamDestroy(stream);
    if (device) cudaFree(device);
    return result;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--compare-random")
        return compare_random(argc, argv);
    if (argc > 1 && std::string(argv[1]) == "--compare-gpu-batch")
        return compare_gpu_batch(argc, argv);
    if (argc < 4) {
        std::fprintf(stderr, "usage: strata_next_kar_ple_probe ARCHIVE LEVEL [--expected-rows N] ROW [ROW...]\n");
        return 2;
    }
    uint32_t level = 0;
    if (!parse_u32(argv[2], level) || level < 1 || level > 8) return 2;
    uint32_t expected_rows = strata::kernels::PLE_TABLE_ROWS;
    int first_row = 3;
    if (argc >= 6 && std::string(argv[3]) == "--expected-rows") {
        if (!parse_u32(argv[4], expected_rows) || expected_rows == 0) return 2;
        first_row = 5;
    }
    strata::kernels::PleTable table;
    std::string err;
    if (!table.open_kar(argv[1], level, err, expected_rows)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<uint32_t> rows;
    for (int i = first_row; i < argc; ++i) {
        uint32_t row = 0;
        if (!parse_u32(argv[i], row) || row >= table.rows()) return 2;
        rows.push_back(row);
    }
    std::array<float, strata::kernels::PLE_HEAD_DIM> decoded{};
    for (uint32_t row : rows) {
        table.read_row(row, decoded.data());
        std::printf("row=%u fnv1a64=%016llx\n", row,
                    static_cast<unsigned long long>(fnv_f32(decoded.data(), decoded.size())));
    }
    return 0;
}
