// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/strata/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <memory>
#include <string>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <vector>
#include <stdexcept>

#if defined(STRATA_NEXT_EXPERIMENTAL_PLE_TRACE)
#include <cstdlib>
#include <mutex>
#endif

#if defined(STRATA_NEXT_EXPERIMENTAL_PLE_TRACE) || defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
#include "kar_ple_cache.hpp"
#include "libkar.h"
#include <sys/stat.h>
#endif

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+) is the whole point of the change in `gather` below.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace strata::kernels {

namespace {
/// The A/B arm.  Host-token-path only, so it needs no atomics; see the note on `ple_prefetch_enable`.
bool g_ple_prefetch = true;
#if defined(STRATA_NEXT_EXPERIMENTAL_PLE_TRACE)
struct PleRowTrace {
    int fd = -1;
    std::mutex lock;
    bool failed = false;

    PleRowTrace() {
        const char* path = std::getenv("STRATA_PLE_ROW_TRACE_PATH");
        if (!path) return;
        if (!*path) {
            std::fprintf(stderr, "PLE row trace needs a private output path\n");
            return;
        }
        fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) {
            std::perror("cannot create private PLE row trace");
            return;
        }
        constexpr char header[] = "# strata-ple-rows v1: 16 global u32 row IDs per line\n";
        if (write(fd, header, sizeof(header) - 1) != static_cast<ssize_t>(sizeof(header) - 1)) {
            std::fprintf(stderr, "cannot write PLE row trace header\n");
            failed = true;
        }
    }

    ~PleRowTrace() { if (fd >= 0) close(fd); }

    void emit(const uint32_t* rows) {
        if (fd < 0) return;
        std::lock_guard<std::mutex> guard(lock);
        if (failed) return;
        char line[PLE_N_HEADS * 12];
        size_t used = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            const int written = std::snprintf(line + used, sizeof(line) - used, "%u%c",
                                              rows[h], h + 1 == PLE_N_HEADS ? '\n' : ' ');
            if (written < 0 || static_cast<size_t>(written) >= sizeof(line) - used) {
                failed = true;
                std::fprintf(stderr, "PLE row trace line exceeded its buffer\n");
                return;
            }
            used += static_cast<size_t>(written);
        }
        size_t done = 0;
        while (done < used) {
            const ssize_t n = write(fd, line + done, used - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                failed = true;
                if (n < 0) std::perror("cannot write PLE row trace");
                else std::fprintf(stderr, "cannot write PLE row trace: short write\n");
                return;
            }
            done += static_cast<size_t>(n);
        }
    }
};

PleRowTrace& ple_row_trace() {
    static PleRowTrace trace;
    return trace;
}
#endif
}  // namespace

void ple_prefetch_enable(bool on) { g_ple_prefetch = on; }
bool ple_prefetch_enabled() { return g_ple_prefetch; }

PleConsts ple_artifact_consts() {
    // docs/gguf-dump-shard1.txt, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == PLE_EOS_TOKEN_ID;
            ctx[s] = cut ? PLE_EOS_TOKEN_ID : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
#if defined(STRATA_NEXT_EXPERIMENTAL_PLE_TRACE)
        ple_row_trace().emit(out + i * PLE_N_HEADS);
#endif
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

namespace {
struct Fp8Table {
    float v[256];
    Fp8Table() {
        for (int x = 0; x < 256; ++x) {
            const int s = x >> 7, e = (x >> 3) & 15, m = x & 7;
            float f;
            if (e == 15 && m == 7) f = 0.0f;                     // NaN in e4m3fn; never in a real table, read as 0
            else if (e == 0) f = std::ldexp((float) m / 8.0f, -6);
            else f = std::ldexp(1.0f + (float) m / 8.0f, e - 7);
            v[x] = s ? -f : f;
        }
    }
};
const Fp8Table kFp8;
}  // namespace

void fp8_e4m3_dequant_row(const uint8_t* row, float scale, float* out160) {
    for (int j = 0; j < PLE_HEAD_DIM; ++j) out160[j] = kFp8.v[row[j]] * scale;
}

// ---------------------------------------------------------------------------------------------------
struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    bool q5_0 = false;                // #296: Q5_0 rows (110 B), the mapped reader only
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    strata::ngram::PleReader reader;
    strata::ngram::PleReader::Ticket ticket;
    bool pending = false;
    bool locked = false;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    bool fp8 = false;                 // F8_E4M3 rows (tools/ple_fp8_pack.py); else IQ4_NL
    float scale = 1.0f;               // the FP8 table's one scale
    uint32_t rb = PLE_ROW_BYTES;      // bytes per row
#if defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    struct KarPart {
        uint32_t number = 0;
        uint64_t row_base = 0;
        const kar_tensor_info* tensor = nullptr;
    };
    kar_archive* kar = nullptr;
    int kar_fd = -1;
    const uint8_t* kar_map = nullptr;
    size_t kar_bytes = 0;
    uint32_t kar_level = 0;
    std::string kar_format;
    std::vector<KarPart> kar_parts;
    std::unique_ptr<strata::kar::PleRowCache> kar_gpu_cache;
    void decode_kar_row(uint32_t row, float* out160) const {
        const auto part = std::lower_bound(kar_parts.begin(), kar_parts.end(), row,
            [](const KarPart& item, uint32_t wanted) {
                return item.row_base + item.tensor->row_count <= wanted;
            });
        const kar_tensor_info* t = part->tensor;
        const uint64_t local_row = uint64_t(row) - part->row_base;
        const uint64_t first_word = local_row * t->row_words;
        const uint64_t book_offset = t->books_offset + ((uint64_t{1} << kar_level) - 2) * 2;
        for (uint32_t word = 0; word < t->row_words; ++word) {
            const uint64_t source_word = first_word + word;
            const uint64_t scale_offset = t->scales_offset + 2 * (source_word / (t->group / 32));
            const float scale = strata::fp16_to_fp32(strata::read_u16(kar_map + scale_offset));
            uint32_t bits[8] = {};
            for (uint32_t level = 0; level < kar_level; ++level) {
                const uint8_t* p = kar_map + t->planes_offset + uint64_t(level) * t->plane_stride_bytes
                                   + source_word * 4;
                bits[level] = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                              (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
            }
            for (uint32_t bit = 0; bit < 32; ++bit) {
                uint32_t code = 0;
                for (uint32_t level = 0; level < kar_level; ++level)
                    code = (code << 1) | ((bits[level] >> bit) & 1u);
                const float book = strata::fp16_to_fp32(strata::read_u16(kar_map + book_offset + code * 2));
                out160[word * 32 + bit] = book * scale;
            }
        }
        bytes_read += t->row_words * (uint64_t(kar_level) * 4 + 2);
    }
#endif
    void decode(const uint8_t* row, float* out160) const {
        if (fp8) fp8_e4m3_dequant_row(row, scale, out160);
        else if (q5_0)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) strata::dequantize_q5_0(row + (size_t) b * 22, out160 + b * 32);
        else iq4nl_dequant_row(row, out160);
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open_kar(const std::string& kar_path, uint32_t level, std::string& err,
                        uint64_t expected_rows) {
#if !defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    (void) kar_path; (void) level; (void) expected_rows;
    err = "experimental KAR PLE support is not compiled into this engine";
    return false;
#else
    close();
    if (level < 1 || level > 8 || expected_rows == 0) {
        err = "KAR PLE level or expected row count is invalid";
        return false;
    }
    kar_archive* archive = nullptr;
    const kar_status status = kar_open(kar_path.c_str(), KAR_OPEN_VERIFY_PAYLOAD, &archive);
    if (status != KAR_OK) {
        err = std::string("KAR PLE archive: ") + kar_strerror(status) + ": " + kar_last_error();
        return false;
    }
    impl_->kar = archive;
    impl_->kar_fd = ::open(kar_path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat file_info {};
    if (impl_->kar_fd < 0 || fstat(impl_->kar_fd, &file_info) || file_info.st_size <= 0 ||
        uint64_t(file_info.st_size) != kar_info(impl_->kar)->archive_bytes) {
        err = "KAR PLE cannot reopen the verified archive at its expected length";
        close();
        return false;
    }
    impl_->kar_bytes = size_t(file_info.st_size);
    void* map = mmap(nullptr, impl_->kar_bytes, PROT_READ, MAP_PRIVATE, impl_->kar_fd, 0);
    if (map == MAP_FAILED) {
        err = "KAR PLE cannot map the verified archive";
        close();
        return false;
    }
    impl_->kar_map = static_cast<const uint8_t*>(map);
    const std::string parent = "per_layer_token_embd.weight";
    const std::string prefix = parent + "#strata-part-";
    uint32_t declared_parts = 0;
    for (uint32_t i = 0; i < kar_tensor_count(impl_->kar); ++i) {
        const kar_tensor_info* t = kar_tensor(impl_->kar, i);
        const std::string name = t->name;
        uint32_t number = 0, total = 0;
        if (name == parent) {
            number = total = 1;
        } else if (name.rfind(prefix, 0) == 0) {
            char extra = 0;
            if (std::sscanf(name.c_str() + prefix.size(), "%u-of-%u%c", &number, &total, &extra) != 2) {
                err = "KAR PLE part name is malformed";
                close();
                return false;
            }
        } else {
            continue;
        }
        if (!number || !total || number > total || (declared_parts && declared_parts != total) ||
            t->storage_class != KAR_NESTED || t->source_dtype != KAR_F32 ||
            t->nesting != KAR_TOPDOWN || t->n_dims != 2 ||
            t->dims[0] != PLE_HEAD_DIM || t->row_words != PLE_HEAD_DIM / 32 ||
            t->n_elements % PLE_HEAD_DIM || t->group < 32 || t->group % 32 ||
            level < t->planes_min || level > t->planes_max) {
            err = "KAR PLE part geometry or precision level differs from the model";
            close();
            return false;
        }
        declared_parts = total;
        impl_->kar_parts.push_back({number, 0, t});
    }
    std::sort(impl_->kar_parts.begin(), impl_->kar_parts.end(),
              [](const Impl::KarPart& left, const Impl::KarPart& right) {
                  return left.number < right.number;
              });
    if (!declared_parts || impl_->kar_parts.size() != declared_parts) {
        err = "KAR PLE parts are absent or incomplete";
        close();
        return false;
    }
    uint64_t rows = 0;
    for (uint32_t i = 0; i < impl_->kar_parts.size(); ++i) {
        auto& part = impl_->kar_parts[i];
        if (part.number != i + 1 || part.tensor->row_count == 0 ||
            part.tensor->row_count > expected_rows - rows) {
            err = "KAR PLE parts are out of order or exceed expected rows";
            close();
            return false;
        }
        part.row_base = rows;
        rows += part.tensor->row_count;
    }
    if (rows != expected_rows) {
        err = "KAR PLE row count differs from the model";
        close();
        return false;
    }
    impl_->n_rows = rows;
    impl_->kar_level = level;
    impl_->kar_format = "KAR-L" + std::to_string(level) + "-CPU";
    impl_->mode = PleIo::Mmap;
    return true;
#endif
}

bool PleTable::enable_kar_gpu_cache(uint32_t cache_mib, std::string& err) {
#if !defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    (void) cache_mib;
    err = "experimental KAR PLE support is not compiled into this engine";
    return false;
#else
    if (!impl_->kar || impl_->kar_level != 2 || impl_->kar_gpu_cache) {
        err = "KAR PLE GPU cache requires an open level-2 archive and no existing cache";
        return false;
    }
    std::vector<strata::kar::PlePart> parts;
    parts.reserve(impl_->kar_parts.size());
    for (const auto& part : impl_->kar_parts) parts.push_back({part.row_base, part.tensor});
    auto cache = std::make_unique<strata::kar::PleRowCache>();
    if (!cache->open(impl_->kar_map, impl_->kar_bytes, parts, cache_mib, 65536, err)) return false;
    impl_->kar_gpu_cache = std::move(cache);
    impl_->kar_format = "KAR-L2-GPU-cache";
    return true;
#endif
}

bool PleTable::kar_gpu_cache_enabled() const {
#if defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    return impl_->kar_gpu_cache != nullptr;
#else
    return false;
#endif
}

bool PleTable::collect_device(float* device_out2560, void* stream, std::string& err) {
#if !defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    (void) device_out2560; (void) stream;
    err = "experimental KAR PLE support is not compiled into this engine";
    return false;
#else
    if (!impl_->kar_gpu_cache || !impl_->pending) {
        err = "KAR PLE GPU collect requires a cache and an issued token";
        return false;
    }
    if (!impl_->kar_gpu_cache->enqueue(impl_->rows, PLE_N_HEADS, device_out2560,
                                       reinterpret_cast<cudaStream_t>(stream), err)) return false;
    impl_->pending = false;
    return true;
#endif
}

bool PleTable::gather_batch_device(const uint32_t* rows, size_t n_tokens, float* device_out,
                                    void* stream, std::string& err) {
#if !defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    (void) rows; (void) n_tokens; (void) device_out; (void) stream;
    err = "experimental KAR PLE support is not compiled into this engine";
    return false;
#else
    if (!impl_->kar_gpu_cache || impl_->pending || !rows || !device_out ||
        n_tokens == 0 || n_tokens > 65536) {
        err = "KAR PLE GPU gather requires a cache, no pending token, and 1..65536 tokens";
        return false;
    }
    const size_t count = n_tokens * PLE_N_HEADS;
    const size_t chunk_rows = std::min<size_t>(65536, impl_->kar_gpu_cache->slots());
    for (size_t offset = 0; offset < count; offset += chunk_rows) {
        const size_t length = std::min(chunk_rows, count - offset);
        if (!impl_->kar_gpu_cache->enqueue(rows + offset, length,
                                            device_out + offset * PLE_HEAD_DIM,
                                            reinterpret_cast<cudaStream_t>(stream), err)) return false;
    }
    return true;
#endif
}

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.
    if (t->shape.size() != 2 || t->shape[0] != (uint64_t) PLE_HEAD_DIM) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    // IQ4_NL (ISTA-DASLab's shard 2, the original's own GGUF), Q5_0 (#296: OrcaRouter's GGUF), or the FP8 table as
    // shipped: I8 bytes marked strata.ple.format = f8_e4m3 with strata.ple.scale (tools/ple_fp8_pack.py)
    impl_->fp8 = false;
    impl_->q5_0 = std::strcmp(t->type_name(), "Q5_0") == 0;
    impl_->rb = impl_->q5_0 ? (PLE_HEAD_DIM / 32) * 22 : PLE_ROW_BYTES;
    if (std::strcmp(t->type_name(), "I8") == 0) {
        const MetaValue* f = impl_->file->get("strata.ple.format");
        const MetaValue* s = impl_->file->get("strata.ple.scale");
        if (f == nullptr || f->s != "f8_e4m3" || s == nullptr || !(s->num() > 0.0)) {
            err = "per_layer_token_embd.weight is I8 without strata.ple.format = f8_e4m3 and a positive strata.ple.scale";
            close();
            return false;
        }
        impl_->fp8 = true;
        impl_->scale = (float) s->num();
        impl_->rb = PLE_ROW_BYTES_FP8;
    } else if (!impl_->q5_0 && std::strcmp(t->type_name(), "IQ4_NL") != 0) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not IQ4_NL, Q5_0 or FP8 (I8)";
        close();
        return false;
    }
    // The direct reader has fixed 90-byte rows. Keep it for IQ4_NL; Q5_0's
    // 110-byte rows use the mapped path until that reader supports variable rows.
    if (impl_->q5_0 && io.mode == PleIo::Direct) {
        err = "Q5_0 PLE requires --ple-io mmap";
        close();
        return false;
    }
    impl_->n_rows = t->shape[1];
    impl_->data = impl_->file->tensor_data(*t);

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (alone ? need != have : t->offset + need > have) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        close();
        return false;
    }
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                impl_->rb)) {
            close();
            return false;
        }
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->n_rows = n_rows;
    }
    if (io.mode == PleIo::Mmap && io.lock && impl_->data != nullptr) {
#if !defined(_WIN32)
        const uint64_t page = 4096;
        const uintptr_t a0 = (uintptr_t) impl_->data & ~(uintptr_t) (page - 1);
        const uintptr_t a1 = (uintptr_t) impl_->data + (uintptr_t) need;
        madvise((void*) a0, a1 - a0, MADV_WILLNEED);
        if (mlock((const void*) a0, a1 - a0) == 0) {
            impl_->locked = true;
        } else {
            std::fprintf(stderr, "strata: PLE table mlock failed (%s; raise `ulimit -l`): touching its pages instead\n",
                         std::strerror(errno));
            volatile uint8_t sink = 0;
            for (uintptr_t p = a0; p < a1; p += page) sink = sink + *(const volatile uint8_t*) p;
            (void) sink;
        }
#endif
    }
    impl_->mode = io.mode;
    return true;
}

void PleTable::close() {
#if defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    impl_->kar_gpu_cache.reset();
    if (impl_->kar_map) munmap(const_cast<uint8_t*>(impl_->kar_map), impl_->kar_bytes);
    impl_->kar_map = nullptr;
    impl_->kar_bytes = 0;
    if (impl_->kar_fd >= 0) ::close(impl_->kar_fd);
    impl_->kar_fd = -1;
    if (impl_->kar) kar_close(impl_->kar);
    impl_->kar = nullptr;
    impl_->kar_parts.clear();
    impl_->kar_level = 0;
    impl_->kar_format.clear();
#endif
    impl_->reader.close();
    impl_->pending = false;
    impl_->locked = false;   // the unmap below releases the lock
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
    impl_->rb = PLE_ROW_BYTES;
    impl_->q5_0 = false;
    impl_->fp8 = false;
}

bool PleTable::is_open() const {
#if defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    if (impl_->kar) return true;
#endif
    return impl_->data != nullptr || impl_->reader.is_open();
}
bool PleTable::locked() const { return impl_->locked; }
const char* PleTable::format() const {
#if defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    if (impl_->kar) return impl_->kar_format.c_str();
#endif
    return impl_->fp8 ? "F8_E4M3" : impl_->q5_0 ? "Q5_0" : "IQ4_NL";
}
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out160) const {
#if defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    if (impl_->kar) {
        if (row >= impl_->n_rows) std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
        else impl_->decode_kar_row(row, out160);
        return;
    }
#endif
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
            return;
        }
        impl_->decode(raw, out160);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
        return;
    }
    impl_->decode(impl_->data + (size_t) row * impl_->rb, out160);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
    if (impl_->mode == PleIo::Direct) {
        if (impl_->pending) return false;              // one token in flight per table
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        impl_->pending = true;
        return true;
    }
#if defined(_WIN32)
    if (impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->decode(impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * PLE_HEAD_DIM);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out2560 + (size_t) h * PLE_HEAD_DIM);
    return true;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        std::vector<uint8_t> raw(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i) impl_->decode(raw.data() + i * impl_->rb, out + i * PLE_HEAD_DIM);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    for (size_t i = 0; i < n; ++i) read_row(rows[i], out + i * PLE_HEAD_DIM);
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
#if defined(STRATA_NEXT_EXPERIMENTAL_KAR_PLE)
    if (impl_->kar_gpu_cache) {
        const auto s = impl_->kar_gpu_cache->stats();
        char buf[300];
        std::snprintf(buf, sizeof buf,
                      "PLE GPU cache: %llu hits, %llu misses (%.2f%% hit), %u slots (%.1f MiB compressed), "
                      "%llu compressed bytes, %llu H2D argument bytes",
                      (unsigned long long) s.hits, (unsigned long long) s.misses,
                      s.hits + s.misses ? 100.0 * double(s.hits) / double(s.hits + s.misses) : 0.0,
                      impl_->kar_gpu_cache->slots(), double(impl_->kar_gpu_cache->slots()) * 64.0 / 1048576.0,
                      (unsigned long long) s.compressed_bytes,
                      (unsigned long long) s.host_to_device_bytes);
        return buf;
    }
#endif
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const strata::ngram::ReaderStats s = impl_->reader.snapshot();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) NG_N_EMBD * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS, MEASURED ================================
    //
    // **THIS COST 2.10-2.61 ms PER TOKEN AND HAD NEVER BEEN IN THE PLAN'S BUDGET AT ALL.**  The round-309
    // `token host phases` line put it second behind the layer loop among avoidable terms, and the arithmetic
    // says why: the table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB mapping, so the sixteen
    // rows a token needs are 1,440 B - **0.5 MB/s**.  That is not bandwidth, it is latency: sixteen reads into
    // sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and on this machine the PLE
    // shard is 26.8 GB against 63 GB of RAM that the 31.6 GB expert arena is also competing for, so they are
    // not in the OS cache.  Sixteen serial NVMe reads at ~150 us is 2.4 ms, which is the measurement.
    //
    // `PrefetchVirtualMemory` issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
#if defined(_WIN32)
    if (impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            // Out-of-range rows are handled by `read_row` as zeros and have no address to prefetch.
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * PLE_HEAD_DIM);
}

}  // namespace strata::kernels
