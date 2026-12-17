#include "libkar.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

bool cuda_ok(cudaError_t status, const char* where) {
    if (status == cudaSuccess) return true;
    std::cerr << where << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

bool kar_ok(kar_status status, const char* where) {
    if (status == KAR_OK) return true;
    std::cerr << where << ": " << kar_strerror(status) << ": " << kar_last_error() << '\n';
    return false;
}

bool parse_uint(const char* text, uint32_t* out) {
    if (!text || !*text) return false;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (*end != '\0' || parsed > std::numeric_limits<uint32_t>::max()) return false;
    *out = static_cast<uint32_t>(parsed);
    return true;
}

struct SourceDirectory {
    std::ifstream file;
    std::array<unsigned char, 168> header{};
    uint64_t directory_offset = 0;

    bool open(const char* path) {
        file.open(path, std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(header.data()), header.size())) return false;
        for (int byte = 7; byte >= 0; --byte)
            directory_offset = (directory_offset << 8) | header[24 + byte];
        return true;
    }

    bool source_record(uint32_t index, std::array<unsigned char, 40>& out) {
        // KAR-2 record: source SHA-256 at +128, virtual source offset at +160.
        // libkar has already validated the directory digest and index bounds.
        file.clear();
        file.seekg(static_cast<std::streamoff>(directory_offset + uint64_t(index) * 192 + 128));
        return bool(file.read(reinterpret_cast<char*>(out.data()), out.size()));
    }
};

bool same_source_identity(const SourceDirectory& base, const SourceDirectory& overlay) {
    // The source digest names the complete virtual-F32 stream, including
    // records absent from the overlay.
    if (std::memcmp(base.header.data() + 88, overlay.header.data() + 88, 8) != 0 ||
        std::memcmp(base.header.data() + 128, overlay.header.data() + 128, 32) != 0) {
        std::cerr << "base and overlay have different virtual-F32 source identities\n";
        return false;
    }
    return true;
}

bool overlay_matches_base(const kar_archive* base, const kar_archive* overlay,
                          SourceDirectory& base_source, SourceDirectory& overlay_source) {
    for (uint32_t i = 0; i < kar_tensor_count(overlay); ++i) {
        const kar_tensor_info* replacement = kar_tensor(overlay, i);
        const int base_index = kar_find(base, replacement->name);
        if (base_index < 0) {
            std::cerr << "overlay tensor absent from base: " << replacement->name << '\n';
            return false;
        }
        const kar_tensor_info* original = kar_tensor(base, static_cast<uint32_t>(base_index));
        if (replacement->n_dims != original->n_dims ||
            replacement->source_dtype != original->source_dtype ||
            replacement->n_elements != original->n_elements ||
            !std::equal(replacement->dims, replacement->dims + 4, original->dims)) {
            std::cerr << "overlay tensor shape or source dtype differs: " << replacement->name << '\n';
            return false;
        }
        std::array<unsigned char, 40> original_source{}, replacement_source{};
        if (!base_source.source_record(static_cast<uint32_t>(base_index), original_source) ||
            !overlay_source.source_record(i, replacement_source) ||
            original_source != replacement_source) {
            std::cerr << "overlay tensor virtual source digest or offset differs: "
                      << replacement->name << '\n';
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t row_id = 0;
    uint32_t row_count = 0, row_seed = 0;
    const char* row_option = argc >= 8 ? argv[argc - 3] : "";
    const bool ple_rows = std::strcmp(row_option, "--rows-ple") == 0 ||
                          std::strcmp(row_option, "--rows-ple-vary") == 0;
    const bool vary_rows = std::strcmp(row_option, "--rows-ple-vary") == 0;
    const bool batch_rows = std::strcmp(row_option, "--rows") == 0 || ple_rows;
    const bool single_row = argc >= 7 && std::strcmp(argv[argc - 2], "--row") == 0;
    const bool row_mode = single_row || batch_rows;
    const int positional_end = batch_rows ? argc - 3 : (single_row ? argc - 2 : argc);
    if ((positional_end != 5 && positional_end != 6) ||
        (single_row && !parse_uint(argv[argc - 1], &row_id)) ||
        (batch_rows && (!parse_uint(argv[argc - 2], &row_count) ||
                        !parse_uint(argv[argc - 1], &row_seed) ||
                        row_count == 0 || row_count > 100'000))) {
        std::cerr << "usage: leleka-kar-gpu-smoke BASE.kar TENSOR LEVEL ITERATIONS "
                     "[OVERLAY.kar] [--row ROW_ID | --rows COUNT SEED | "
                     "--rows-ple COUNT SEED | --rows-ple-vary COUNT SEED]\n";
        return 2;
    }
    if (single_row) row_count = 1;
    uint32_t level = 0, iterations = 0;
    if (!parse_uint(argv[3], &level) || !parse_uint(argv[4], &iterations) ||
        level < KAR_MIN_PLANES || level > KAR_MAX_PLANES || iterations == 0 || iterations > 1000) {
        std::cerr << "level must be 1..8 and iterations must be 1..1000\n";
        return 2;
    }
    kar_archive* raw_base = nullptr;
    if (!kar_ok(kar_open(argv[1], KAR_OPEN_VERIFY_PAYLOAD, &raw_base), "kar_open base")) return 1;
    std::unique_ptr<kar_archive, decltype(&kar_close)> base(raw_base, kar_close);
    kar_archive* raw_overlay = nullptr;
    if (positional_end == 6 && !kar_ok(kar_open(argv[5], KAR_OPEN_VERIFY_PAYLOAD, &raw_overlay),
                             "kar_open overlay")) return 1;
    std::unique_ptr<kar_archive, decltype(&kar_close)> overlay(raw_overlay, kar_close);
    SourceDirectory base_source, overlay_source;
    if (overlay && (!base_source.open(argv[1]) || !overlay_source.open(argv[5]) ||
                    !same_source_identity(base_source, overlay_source) ||
                    !overlay_matches_base(base.get(), overlay.get(),
                                          base_source, overlay_source))) return 1;
    kar_archive* archive = overlay && kar_find(overlay.get(), argv[2]) >= 0
                               ? overlay.get() : base.get();
    const char* selected_source = archive == base.get() ? "base" : "overlay";
    const int index = kar_find(archive, argv[2]);
    if (index < 0) {
        std::cerr << "tensor not found: " << argv[2] << '\n';
        return 1;
    }
    const kar_tensor_info* tensor = kar_tensor(archive, static_cast<uint32_t>(index));
    if (!tensor || tensor->n_elements == 0) {
        std::cerr << "smoke tensor must contain at least one element\n";
        return 1;
    }
    if (tensor->storage_class == KAR_RAW) {
        std::cerr << "smoke requires a compressed KAR record\n";
        return 1;
    }
    if (level < tensor->planes_min || level > tensor->planes_max) {
        std::cerr << "level outside the selected record's declared dial\n";
        return 1;
    }
    if (row_mode && (!tensor->row_words || tensor->row_count > UINT32_MAX ||
                     (single_row && row_id >= tensor->row_count))) {
        std::cerr << "row mode requires a compressed record with an addressable row ID\n";
        return 1;
    }
    const uint64_t output_elements = row_mode ? uint64_t(row_count) * tensor->row_len : tensor->n_elements;
    if (output_elements == 0 || output_elements > 100'000'000ull) {
        std::cerr << "smoke output must contain 1..100 million elements\n";
        return 1;
    }
    cudaDeviceProp device{};
    int driver = 0, runtime = 0;
    if (!cuda_ok(cudaGetDeviceProperties(&device, 0), "cudaGetDeviceProperties") ||
        !cuda_ok(cudaDriverGetVersion(&driver), "cudaDriverGetVersion") ||
        !cuda_ok(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion")) {
        return 1;
    }
    const size_t output_bytes = static_cast<size_t>(output_elements) * sizeof(float);
    const kar_cost cost = row_mode
                              ? kar_decode_rows_cost(archive, static_cast<uint32_t>(index), level, row_count)
                              : kar_decode_cost(archive, static_cast<uint32_t>(index), level);
    const uint64_t row_id_bytes = row_mode ? uint64_t(row_count) * sizeof(uint32_t) : 0;
    if (cost.resident_bytes == 0 || cost.output_bytes != output_bytes ||
        cost.resident_bytes > std::numeric_limits<uint64_t>::max() - cost.output_bytes -
                                  row_id_bytes) {
        std::cerr << "selected KAR level has invalid GPU memory geometry\n";
        return 1;
    }
    const uint64_t required_bytes = cost.resident_bytes + cost.output_bytes + row_id_bytes;
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuda_ok(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo")) return 1;
    const uint64_t headroom = std::max<uint64_t>(512ull << 20, total_bytes / 16);
    if (free_bytes <= headroom || required_bytes > free_bytes - headroom) {
        std::cerr << "insufficient GPU memory for isolated KAR smoke: required=" << required_bytes
                  << " free=" << free_bytes << " reserved_headroom=" << headroom << '\n';
        return 1;
    }
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    float* output = nullptr;
    uint32_t* device_row_id = nullptr;
    uint32_t* pinned_row_ids = nullptr;
    cudaEvent_t uploaded = nullptr;
    std::vector<uint32_t> row_ids;
    if (single_row) row_ids.push_back(row_id);
    if (batch_rows) {
        row_ids.reserve(row_count);
    }
    std::mt19937_64 random(row_seed);
    uint64_t ple_state = (uint64_t{row_seed} << 32) | 0x9e3779b97f4a7c15ull;
    const auto next_row = [&]() -> uint32_t {
        if (!ple_rows) return static_cast<uint32_t>(random() % tensor->row_count);
        ple_state ^= ple_state >> 12;
        ple_state ^= ple_state << 25;
        ple_state ^= ple_state >> 27;
        return static_cast<uint32_t>((ple_state * 0x2545f4914f6cdd1dull) % tensor->row_count);
    };
    if (batch_rows)
        for (uint32_t i = 0; i < row_count; ++i) row_ids.push_back(next_row());
    int result = 1;
    do {
        if (!cuda_ok(cudaStreamCreate(&stream), "cudaStreamCreate") ||
            !cuda_ok(cudaEventCreate(&start), "cudaEventCreate") ||
            !cuda_ok(cudaEventCreate(&stop), "cudaEventCreate") ||
            (vary_rows && !cuda_ok(cudaEventCreate(&uploaded), "cudaEventCreate upload"))) break;
        if (!cuda_ok(cudaMalloc(&output, output_bytes), "cudaMalloc")) break;
        if (vary_rows && !cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&pinned_row_ids),
                                                row_id_bytes, cudaHostAllocDefault),
                                   "cudaHostAlloc row IDs")) break;
        if (row_mode &&
            (!cuda_ok(cudaMalloc(&device_row_id, row_id_bytes), "cudaMalloc row IDs") ||
             !cuda_ok(cudaMemcpyAsync(device_row_id, row_ids.data(), row_id_bytes,
                                      cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync row ID"))) {
            break;
        }
        const kar_row_request row_request{
            static_cast<uint32_t>(index), level, row_count, device_row_id, output};
        const auto decode = [&]() {
            return row_mode ? kar_decode_rows(archive, &row_request, stream)
                            : kar_decode(archive, static_cast<uint32_t>(index), level, output, stream);
        };
        if (!cuda_ok(cudaEventRecord(start, stream), "reserve start") ||
            !kar_ok(kar_reserve(archive, static_cast<uint32_t>(index), level, stream), "kar_reserve") ||
            !cuda_ok(cudaEventRecord(stop, stream), "reserve stop") ||
            !cuda_ok(cudaEventSynchronize(stop), "reserve synchronize")) break;
        float reserve_ms = 0.0f;
        if (!cuda_ok(cudaEventElapsedTime(&reserve_ms, start, stop), "reserve elapsed")) break;
        if (!kar_ok(decode(), "kar_decode warmup") ||
            !cuda_ok(cudaStreamSynchronize(stream), "decode warmup synchronize")) break;
        std::vector<float> samples;
        std::vector<float> upload_samples;
        std::vector<float> combined_samples;
        samples.reserve(iterations);
        bool failed = false;
        for (uint32_t run = 0; run < iterations; ++run) {
            if (vary_rows) {
                for (uint32_t& id : row_ids) id = next_row();
                std::copy(row_ids.begin(), row_ids.end(), pinned_row_ids);
            }
            if (!cuda_ok(cudaEventRecord(start, stream), "decode start") ||
                (vary_rows &&
                 (!cuda_ok(cudaMemcpyAsync(device_row_id, pinned_row_ids, row_id_bytes,
                                           cudaMemcpyHostToDevice, stream), "upload row IDs") ||
                  !cuda_ok(cudaEventRecord(uploaded, stream), "upload stop"))) ||
                !kar_ok(decode(), "kar_decode") ||
                !cuda_ok(cudaEventRecord(stop, stream), "decode stop") ||
                !cuda_ok(cudaEventSynchronize(stop), "decode synchronize")) {
                failed = true;
                break;
            }
            float milliseconds = 0.0f;
            if (!cuda_ok(cudaEventElapsedTime(&milliseconds, vary_rows ? uploaded : start,
                                              stop), "decode elapsed")) {
                failed = true;
                break;
            }
            samples.push_back(milliseconds);
            if (vary_rows) {
                float upload_ms = 0.0f, combined_ms = 0.0f;
                if (!cuda_ok(cudaEventElapsedTime(&upload_ms, start, uploaded), "upload elapsed") ||
                    !cuda_ok(cudaEventElapsedTime(&combined_ms, start, stop), "combined elapsed")) {
                    failed = true;
                    break;
                }
                upload_samples.push_back(upload_ms);
                combined_samples.push_back(combined_ms);
            }
        }
        if (failed) break;
        std::vector<float> host(output_elements);
        if (!cuda_ok(cudaMemcpy(host.data(), output, output_bytes, cudaMemcpyDeviceToHost),
                     "cudaMemcpy output")) break;
        uint64_t checksum = 14695981039346656037ull;
        const auto* bytes = reinterpret_cast<const uint8_t*>(host.data());
        for (size_t byte = 0; byte < output_bytes; ++byte) {
            checksum = (checksum ^ bytes[byte]) * 1099511628211ull;
        }
        std::sort(samples.begin(), samples.end());
        const float median_ms = samples[samples.size() / 2];
        if (vary_rows) {
            std::sort(upload_samples.begin(), upload_samples.end());
            std::sort(combined_samples.begin(), combined_samples.end());
        }
        std::cout << std::setprecision(9)
                  << "device=" << device.name << " driver_api=" << driver
                  << " cuda_runtime=" << runtime << '\n'
                  << "tensor=" << tensor->name << " source=" << selected_source
                  << " elements=" << output_elements
                  << " mode=" << (vary_rows ? "batch-rows-ple-vary" :
                                   (ple_rows ? "batch-rows-ple" :
                                    (batch_rows ? "batch-rows" : (single_row ? "row" : "full"))))
                  << (single_row ? " row_id=" + std::to_string(row_id) : "")
                  << (batch_rows ? " row_count=" + std::to_string(row_count) +
                                       " seed=" + std::to_string(row_seed) +
                                       " first_row=" + std::to_string(row_ids.front()) : "")
                  << " level=" << level << " resident_bytes=" << kar_resident_bytes(archive)
                  << "\nreserve_ms=" << reserve_ms << " decode_median_ms=" << median_ms
                  << (vary_rows ? " id_upload_median_ms=" +
                                      std::to_string(upload_samples[upload_samples.size() / 2]) +
                                      " upload_decode_median_ms=" +
                                      std::to_string(combined_samples[combined_samples.size() / 2]) : "")
                  << " iterations=" << iterations << "\noutput_fnv1a64=" << std::hex << checksum
                  << std::dec << " first=" << host.front() << " last=" << host.back() << '\n';
        result = 0;
    } while (false);
    if (device_row_id) cudaFree(device_row_id);
    if (pinned_row_ids) cudaFreeHost(pinned_row_ids);
    if (output) cudaFree(output);
    if (uploaded) cudaEventDestroy(uploaded);
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    if (stream) cudaStreamDestroy(stream);
    return result;
}
