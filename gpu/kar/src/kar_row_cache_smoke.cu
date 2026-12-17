#include "libkar.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

// This first cache prototype supports the target PLE geometry only. Keeping
// these constants explicit prevents accidental use with another KAR record.
constexpr uint32_t kRowValues = 160;
constexpr uint32_t kWords = 5;
constexpr uint32_t kLevel = 2;
constexpr uint32_t kRowBytes = kWords * (2 + kLevel * 4);
constexpr uint32_t kSlotBytes = 64;
constexpr uint32_t kMaxBatch = 128;

struct Update {
    uint32_t slot;
    uint8_t bytes[kRowBytes];
};
static_assert(sizeof(Update) == 56);

bool cuda_ok(cudaError_t code, const char* where) {
    if (code == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(code));
    return false;
}

bool inside(uint64_t offset, uint64_t size, uint64_t total) {
    return offset <= total && size <= total - offset;
}

bool parse_u32(const char* text, uint32_t& value) {
    if (!text || !*text || *text == '-') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (errno || *end || parsed > std::numeric_limits<uint32_t>::max()) return false;
    value = static_cast<uint32_t>(parsed);
    return true;
}

struct MappedFile {
    int fd = -1;
    const uint8_t* data = nullptr;
    size_t size = 0;
    ~MappedFile() {
        if (data) munmap(const_cast<uint8_t*>(data), size);
        if (fd >= 0) close(fd);
    }
    bool open_read(const char* path) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat info {};
        if (fstat(fd, &info) || info.st_size <= 0 ||
            uint64_t(info.st_size) > std::numeric_limits<size_t>::max()) return false;
        size = static_cast<size_t>(info.st_size);
        void* mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) return false;
        data = static_cast<const uint8_t*>(mapped);
        return true;
    }
};

struct Entry {
    uint32_t slot;
    std::list<uint32_t>::iterator age;
};

struct Lru {
    explicit Lru(uint32_t slots) : slots(slots) {}
    uint32_t slots;
    uint32_t next_slot = 0;
    std::list<uint32_t> recent;
    std::unordered_map<uint32_t, Entry> entries;

    bool lookup(uint32_t row, uint32_t& slot) {
        const auto found = entries.find(row);
        if (found == entries.end()) return false;
        slot = found->second.slot;
        recent.splice(recent.begin(), recent, found->second.age);
        return true;
    }

    uint32_t admit(uint32_t row) {
        uint32_t slot = 0;
        if (next_slot < slots) {
            slot = next_slot++;
        } else {
            const uint32_t victim = recent.back();
            slot = entries.at(victim).slot;
            entries.erase(victim);
            recent.pop_back();
        }
        recent.push_front(row);
        entries.emplace(row, Entry{slot, recent.begin()});
        return slot;
    }
};

__global__ void scatter_updates(uint8_t* cache, const Update* updates, uint32_t count) {
    const uint32_t i = blockIdx.x;
    const uint32_t byte = threadIdx.x;
    if (i < count && byte < kRowBytes)
        cache[uint64_t(updates[i].slot) * kSlotBytes + byte] = updates[i].bytes[byte];
}

__global__ void decode_rows(const uint8_t* cache, const uint32_t* slots,
                            const __half* book, float* output, uint32_t count) {
    const uint32_t row = blockIdx.x;
    const uint32_t value = threadIdx.x;
    if (row >= count || value >= kRowValues) return;
    const uint8_t* source = cache + uint64_t(slots[row]) * kSlotBytes;
    const uint32_t word = value / 32;
    const uint32_t bit = value % 32;
    const uint16_t scale_bits = uint16_t(source[word * 2]) |
                                (uint16_t(source[word * 2 + 1]) << 8);
    uint32_t p0 = 0, p1 = 0;
    memcpy(&p0, source + 10 + word * 4, 4);
    memcpy(&p1, source + 30 + word * 4, 4);
    const uint32_t index = (((p0 >> bit) & 1u) << 1) | ((p1 >> bit) & 1u);
    output[uint64_t(row) * kRowValues + value] =
        __half2float(book[index]) * __half2float(__ushort_as_half(scale_bits));
}

uint64_t fnv1a(const float* values, size_t count) {
    uint64_t hash = 0xcbf29ce484222325ull;
    const auto* bytes = reinterpret_cast<const uint8_t*>(values);
    for (size_t i = 0; i < count * sizeof(float); ++i)
        hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    return hash;
}

bool load_row(Update& update, uint32_t row, const kar_tensor_info& tensor,
              const MappedFile& file) {
    const uint64_t scale = tensor.scales_offset + uint64_t(row) * 10;
    if (!inside(scale, 10, file.size)) return false;
    std::memcpy(update.bytes, file.data + scale, 10);
    for (uint32_t plane = 0; plane < kLevel; ++plane) {
        const uint64_t start = tensor.planes_offset + uint64_t(plane) *
            tensor.plane_stride_bytes + uint64_t(row) * 20;
        if (!inside(start, 20, file.size)) return false;
        std::memcpy(update.bytes + 10 + plane * 20, file.data + start, 20);
    }
    return true;
}

void decode_cpu(const Update& update, const uint8_t* book_bytes, float* output) {
    for (uint32_t value = 0; value < kRowValues; ++value) {
        const uint32_t word = value / 32, bit = value % 32;
        uint16_t scale_bits = 0, book_bits = 0;
        uint32_t p0 = 0, p1 = 0;
        std::memcpy(&scale_bits, update.bytes + word * 2, 2);
        std::memcpy(&p0, update.bytes + 10 + word * 4, 4);
        std::memcpy(&p1, update.bytes + 30 + word * 4, 4);
        const uint32_t index = (((p0 >> bit) & 1u) << 1) | ((p1 >> bit) & 1u);
        std::memcpy(&book_bits, book_bytes + index * 2, 2);
        output[value] = __half2float(__ushort_as_half(book_bits)) *
                        __half2float(__ushort_as_half(scale_bits));
    }
}

bool read_trace(const char* path, uint64_t rows, std::vector<std::vector<uint32_t>>& batches) {
    std::ifstream input(path);
    if (!input) return false;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        std::vector<uint32_t> batch;
        std::string field;
        while (fields >> field) {
            uint32_t row = 0;
            if (!parse_u32(field.c_str(), row) || uint64_t(row) >= rows ||
                batch.size() == kMaxBatch) return false;
            batch.push_back(row);
        }
        if (!batch.empty()) batches.push_back(std::move(batch));
        if (batches.size() > 1'000'000) return false;
    }
    return !batches.empty() && !input.bad();
}

}  // namespace

int main(int argc, char** argv) {
    const bool trust_verified = argc == 7 &&
        std::strcmp(argv[6], "--trust-previously-verified-archive") == 0;
    if (argc != 6 && !trust_verified) {
        std::fprintf(stderr, "usage: leleka-kar-row-cache-smoke ARCHIVE.kar TENSOR LEVEL CACHE_MIB|slots:N TRACE.txt [--trust-previously-verified-archive]\n");
        return 2;
    }
    uint32_t level = 0, budget_mib = 0;
    const bool explicit_slots = std::strncmp(argv[4], "slots:", 6) == 0;
    if (!parse_u32(argv[3], level) || level != kLevel ||
        !parse_u32(argv[4] + (explicit_slots ? 6 : 0), budget_mib) ||
        budget_mib < 1 || budget_mib > (explicit_slots ? 65536u : 1024u)) {
        std::fprintf(stderr, "this prototype requires level=2 and cache_mib=1..1024 or slots:1..65536\n");
        return 2;
    }
    kar_archive* raw = nullptr;
    const auto open_begin = std::chrono::steady_clock::now();
    if (kar_open(argv[1], trust_verified ? KAR_OPEN_DEFAULT : KAR_OPEN_VERIFY_PAYLOAD, &raw) != KAR_OK) {
        std::fprintf(stderr, "kar_open: %s\n", kar_last_error());
        return 1;
    }
    const double archive_open_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - open_begin).count();
    std::unique_ptr<kar_archive, decltype(&kar_close)> archive(raw, kar_close);
    const int index = kar_find(archive.get(), argv[2]);
    if (index < 0) return 1;
    const kar_tensor_info* tensor = kar_tensor(archive.get(), static_cast<uint32_t>(index));
    if (tensor->storage_class != KAR_NESTED || tensor->group != 32 ||
        tensor->row_words != kWords || tensor->row_len != kRowValues ||
        tensor->planes_min > kLevel || tensor->planes_max < kLevel ||
        tensor->row_count > std::numeric_limits<uint32_t>::max()) {
        std::fprintf(stderr, "record is not the target group-32, 160-value PLE geometry\n");
        return 1;
    }
    MappedFile file;
    if (!file.open_read(argv[1]) || file.size != kar_info(archive.get())->archive_bytes)
        return 1;
    const uint64_t book_offset = tensor->books_offset + 4;
    if (!inside(book_offset, 8, file.size)) return 1;
    std::vector<std::vector<uint32_t>> batches;
    if (!read_trace(argv[5], tensor->row_count, batches)) {
        std::fprintf(stderr, "invalid row trace; expected one batch of up to 128 IDs per line\n");
        return 1;
    }
    const uint32_t slots = std::min<uint64_t>(explicit_slots ? uint64_t(budget_mib) :
                                               ((uint64_t(budget_mib) << 20) / kSlotBytes),
                                               tensor->row_count);
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuda_ok(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo")) return 1;
    const uint64_t headroom = std::max<uint64_t>(512ull << 20, total_bytes / 16);
    const uint64_t needed = uint64_t(slots) * kSlotBytes +
                            kMaxBatch * (sizeof(Update) + sizeof(uint32_t) +
                                         kRowValues * sizeof(float)) + 8;
    if (free_bytes <= headroom || needed > free_bytes - headroom) {
        std::fprintf(stderr, "insufficient free VRAM with required headroom\n");
        return 1;
    }
    uint8_t* device_cache = nullptr;
    Update* device_updates = nullptr;
    uint32_t* device_slots = nullptr;
    __half* device_book = nullptr;
    float* device_output = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    int result = 1;
    do {
        if (!cuda_ok(cudaMalloc(&device_cache, uint64_t(slots) * kSlotBytes), "cache allocation") ||
            !cuda_ok(cudaMalloc(&device_updates, kMaxBatch * sizeof(Update)), "update allocation") ||
            !cuda_ok(cudaMalloc(&device_slots, kMaxBatch * sizeof(uint32_t)), "slot allocation") ||
            !cuda_ok(cudaMalloc(&device_book, 8), "book allocation") ||
            !cuda_ok(cudaMalloc(&device_output, kMaxBatch * kRowValues * sizeof(float)),
                     "output allocation") ||
            !cuda_ok(cudaStreamCreate(&stream), "stream create") ||
            !cuda_ok(cudaEventCreate(&start), "start event") ||
            !cuda_ok(cudaEventCreate(&stop), "stop event") ||
            !cuda_ok(cudaMemcpyAsync(device_book, file.data + book_offset, 8,
                                     cudaMemcpyHostToDevice, stream), "book upload") ||
            !cuda_ok(cudaStreamSynchronize(stream), "book synchronize")) break;
        Lru lru(slots);
        std::array<Update, kMaxBatch> updates{};
        std::array<uint32_t, kMaxBatch> slot_ids{};
        std::vector<float> output(kMaxBatch * kRowValues);
        std::vector<float> expected(kMaxBatch * kRowValues);
        uint64_t hits = 0, misses = 0, compressed_upload = 0, actual_upload = 0;
        double host_prepare_ms = 0, gpu_stage_ms = 0;
        uint64_t output_hash = 0xcbf29ce484222325ull;
        bool failed = false;
        for (const auto& batch : batches) {
            const auto host_begin = std::chrono::steady_clock::now();
            uint32_t update_count = 0;
            // Accesses move their rows to the MRU end, so each batch's slot IDs
            // remain valid if the batch has at most one distinct row per slot.
            // Reject an overfull batch before changing the cache: otherwise a
            // later miss can evict a slot already named in this decode launch.
            std::unordered_set<uint32_t> distinct(batch.begin(), batch.end());
            if (distinct.size() > slots) {
                std::fprintf(stderr, "a batch needs more distinct rows than cache slots\n");
                failed = true; break;
            }
            for (size_t i = 0; i < batch.size(); ++i) {
                uint32_t slot = 0;
                if (lru.lookup(batch[i], slot)) {
                    ++hits;
                } else {
                    ++misses;
                    slot = lru.admit(batch[i]);
                    updates[update_count].slot = slot;
                    if (!load_row(updates[update_count], batch[i], *tensor, file)) {
                        failed = true; break;
                    }
                    ++update_count;
                }
                slot_ids[i] = slot;
            }
            if (failed) break;
            host_prepare_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - host_begin).count();
            compressed_upload += uint64_t(update_count) * kRowBytes;
            actual_upload += uint64_t(update_count) * sizeof(Update) +
                             batch.size() * sizeof(uint32_t);
            if (!cuda_ok(cudaEventRecord(start, stream), "start record") ||
                (update_count && !cuda_ok(cudaMemcpyAsync(device_updates, updates.data(),
                    update_count * sizeof(Update), cudaMemcpyHostToDevice, stream), "update upload")) ||
                !cuda_ok(cudaMemcpyAsync(device_slots, slot_ids.data(),
                    batch.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "slot upload")) {
                failed = true; break;
            }
            if (update_count) {
                scatter_updates<<<update_count, 64, 0, stream>>>(device_cache, device_updates,
                                                                  update_count);
                if (!cuda_ok(cudaGetLastError(), "scatter launch")) { failed = true; break; }
            }
            decode_rows<<<static_cast<unsigned>(batch.size()), 256, 0, stream>>>(
                device_cache, device_slots, device_book, device_output,
                static_cast<uint32_t>(batch.size()));
            if (!cuda_ok(cudaGetLastError(), "decode launch") ||
                !cuda_ok(cudaEventRecord(stop, stream), "stop record") ||
                !cuda_ok(cudaEventSynchronize(stop), "stop synchronize")) {
                failed = true; break;
            }
            float elapsed = 0;
            if (!cuda_ok(cudaEventElapsedTime(&elapsed, start, stop), "event elapsed")) {
                failed = true; break;
            }
            gpu_stage_ms += elapsed;
            const size_t value_count = batch.size() * kRowValues;
            if (!cuda_ok(cudaMemcpy(output.data(), device_output, value_count * sizeof(float),
                                    cudaMemcpyDeviceToHost), "output copy")) {
                failed = true; break;
            }
            Update reference{};
            for (size_t i = 0; i < batch.size(); ++i) {
                if (!load_row(reference, batch[i], *tensor, file)) {
                    failed = true; break;
                }
                decode_cpu(reference, file.data + book_offset,
                           expected.data() + i * kRowValues);
            }
            if (failed) break;
            if (std::memcmp(output.data(), expected.data(), value_count * sizeof(float)) != 0) {
                std::fprintf(stderr, "cached CUDA rows differ from independent CPU row decode\n");
                failed = true; break;
            }
            const uint64_t batch_hash = fnv1a(output.data(), value_count);
            output_hash = (output_hash ^ batch_hash) * 0x100000001b3ull;
        }
        if (failed) break;
        std::printf("batches=%zu row_accesses=%llu cache_slots=%u cache_allocated_bytes=%llu archive_open_ms=%.3f payload_crc_verified=%s\n",
                    batches.size(), static_cast<unsigned long long>(hits + misses), slots,
                    static_cast<unsigned long long>(uint64_t(slots) * kSlotBytes),
                    archive_open_ms, trust_verified ? "no" : "yes");
        std::printf("hits=%llu misses=%llu hit_rate=%.6f compressed_row_bytes=%llu actual_upload_bytes=%llu\n",
                    static_cast<unsigned long long>(hits), static_cast<unsigned long long>(misses),
                    double(hits) / double(hits + misses),
                    static_cast<unsigned long long>(compressed_upload),
                    static_cast<unsigned long long>(actual_upload));
        std::printf("host_prepare_total_ms=%.6f gpu_stage_total_ms=%.6f cpu_parity=exact batch_hash_chain=%llx\n",
                    host_prepare_ms, gpu_stage_ms, static_cast<unsigned long long>(output_hash));
        result = 0;
    } while (false);
    if (stop) cudaEventDestroy(stop);
    if (start) cudaEventDestroy(start);
    if (stream) cudaStreamDestroy(stream);
    if (device_output) cudaFree(device_output);
    if (device_book) cudaFree(device_book);
    if (device_slots) cudaFree(device_slots);
    if (device_updates) cudaFree(device_updates);
    if (device_cache) cudaFree(device_cache);
    return result;
}
