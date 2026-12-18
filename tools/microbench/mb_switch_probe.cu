// The model-switch probe: what each piece of a warm swap between two models costs on the 5090, measured before any of it is built.
//   mb_switch_probe [--list] [--dry-run] [--tier-gib F] [--tier-bytes N] [--piece-bytes N] [--small-piece-bytes N] [--margin-mib N] [--cubin PATH]
// STRA-502 S0. A switch is a free of the outgoing model's VRAM set plus a re-fill of the incoming model's pinned image, so these five
// numbers are its whole cost: the second CUDA context's own VRAM overhead against the profile's margin (safety_margin_mib 512 at
// crates/model-profile/profiles/flash-next-sm120-32g.yaml:60 plus reserve_mib 2048 at deploy/rust-runtime/profiles/rtx5090-32g.json:19);
// cuModuleLoad of the second kernel set; alloc/free of a tier-sized set; the H2D re-fill at tier shapes (the >= 8 MB runs and the 2 MB
// pieces); and the PINNED bulk D2H, the leg the exchange needs and the class never measured here (the pageable path runs at the
// 19.4 GB/s class). No model, no engine code, nothing loaded from a shard.
// RESULT switch_probe probe=... key=value ... - one line per probe, the format of the other microbenchmarks (mb_common.h:2).
// PLAN switch_probe probe=... bytes=... piece=... - the shapes a run WOULD use. Deliberately not RESULT lines: a dry run must never
// be read as a measurement.
#include <cuda_runtime.h>
#include <cuda.h>
#include "mb_common.h"

// The five probes, in the order main runs them. These names are the keys the job output is grepped by, so they are fixed here.
static const char* const kProbes[] = {"ctx_overhead", "module_load", "tier_alloc", "refill_h2d", "bulk_d2h"};
static const size_t kProbeCount = sizeof kProbes / sizeof kProbes[0];

// The shapes every probe runs at. The defaults are the live profile's own numbers, not invented ones:
//   tier_bytes         gpu_budget_bytes 32,819,404,800 (deploy/rust-runtime/profiles/rtx5090-32g.json:5) - the VRAM the resident set
//                      occupies, so the size a switch has to free and re-fill.
//   margin_bytes       safety_margin_mib 512 (crates/model-profile/profiles/flash-next-sm120-32g.yaml:60) + reserve_mib 2048
//                      (deploy/rust-runtime/profiles/rtx5090-32g.json:19) - the ceiling the second context's own VRAM must stay under.
//   piece_bytes        the >= 8 MB copy class mb_h2d.cu:124 already measures (the 51.3 GB/s class).
//   small_piece_bytes  2,046,400 B, the piece size on that same line (the 46.3 GB/s class).
struct Shape {
    uint64_t tier_bytes = 32819404800ull;
    uint64_t margin_bytes = 2560ull << 20;
    uint64_t piece_bytes = 8ull << 20;
    uint64_t small_piece_bytes = 2046400ull;
    const char* cubin = nullptr;  // the second kernel set as a file; null means the probe's own one-kernel PTX, which is the API floor (S0.3)
};

// One probe's answer, printed as one RESULT line. ok=0 when the probe refused or could not run, so a job can never read a failed
// probe as a measurement.
struct ProbeResult {
    const char* probe = nullptr;
    bool ok = false;
    uint64_t bytes = 0;
    uint64_t piece_bytes = 0;
    double seconds = 0.0;
    double gbps = 0.0;
    const char* note = "";
};

// The pinned host image both copy legs run against - the shape mb_h2d.cu builds: the host_alloc_allowed gate (mb_h2d.cu:26),
// cudaHostAlloc with cudaHostAllocPortable (mb_h2d.cu:29), the 0x5a touch (mb_h2d.cu:30), cudaFreeHost (mb_h2d.cu:66).
struct HostImage {
    uint8_t* p = nullptr;
    size_t bytes = 0;
};

// The seam fixed at S0.2: the signatures main calls, in the order of kProbes. S0.3 wrote the bodies below and changed none of them.
static bool make_host_image(HostImage& img, uint64_t bytes);
static void free_host_image(HostImage& img);
static ProbeResult probe_ctx_overhead(const Shape& s);
static ProbeResult probe_module_load(const Shape& s);
static ProbeResult probe_tier_alloc(const Shape& s);
static ProbeResult probe_refill_h2d(const Shape& s, const HostImage& img);
static ProbeResult probe_bulk_d2h(const Shape& s, const HostImage& img);

// Scale 3 (STRA-502 S0.3). Every driver entry point the bodies call is the one the live engine uses for the same job, read from
// the live driver surface and not from the engine's load path (0.17): cuCtxCreate with zero flags, cuCtxDestroy_v2,
// cuMemAlloc_v2, cuMemFree_v2 (crates/cuda-driver/src/ffi/driver_backed/device_context_memory_copies.rs:17,26,59,68),
// cuMemGetInfo_v2 (crates/cuda-driver/src/ffi/driver_backed/api.rs:19,24), cuModuleLoadData and cuModuleUnload
// (crates/cuda-driver/src/ffi/driver_backed/library_load_fixed_operations.rs:92,94). cuCtxCreate is the one exception and the
// header, not the loader, decides it: cuda.h of 13.2.2 maps the alias at :90 to cuCtxCreate_v4 and no longer declares
// cuCtxCreate_v2, which the engine still names by dlsym (library_load_fixed_operations.rs:80).
// A failed driver call is reported, never fatal: the other probes still run and the job reads ok=0 for this one.
static bool driver_ok(CUresult e, const char* what) {
    if (e == CUDA_SUCCESS) return true;
    const char* text = nullptr;
    if (cuGetErrorString(e, &text) != CUDA_SUCCESS || text == nullptr) text = "unknown driver error";
    std::fprintf(stderr, "mb_switch_probe: %s failed: %s\n", what, text);
    return false;
}

// The primary context, retained and made current: the context the runtime and the engine's first context live in, and the one
// probe_ctx_overhead adds a second context on top of.
static CUcontext primary_context() {
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    if (!driver_ok(cuInit(0), "cuInit")) return nullptr;
    if (!driver_ok(cuDeviceGet(&dev, 0), "cuDeviceGet")) return nullptr;
    if (!driver_ok(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain")) return nullptr;
    if (!driver_ok(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")) return nullptr;
    return ctx;
}

// The device's compute capability, so the synthetic module below names a target this driver accepts.
static bool device_cc(int& major, int& minor) {
    CUdevice dev = 0;
    if (!driver_ok(cuDeviceGet(&dev, 0), "cuDeviceGet")) return false;
    if (!driver_ok(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "cc major")) return false;
    if (!driver_ok(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "cc minor")) return false;
    return major > 0;
}

// A one-kernel PTX image for this device, used only when no --cubin was given. The .version must be one that admits the .target,
// so it follows the cc: sm_120 needs PTX ISA 8.7 (CUDA 12.8), sm_90 needs 8.0, older is covered by 7.0.
static std::vector<char> synthetic_ptx() {
    int major = 0, minor = 0;
    if (!device_cc(major, minor)) return {};
    const char* version = major >= 12 ? ".version 8.7" : (major >= 9 ? ".version 8.0" : ".version 7.0");
    char head[192];
    std::snprintf(head, sizeof head, "%s\n.target sm_%d%d\n.address_size 64\n\n.visible .entry mb_probe_noop()\n{\n    ret;\n}\n",
                  version, major, minor);
    return std::vector<char>(head, head + std::strlen(head) + 1);  // NUL-terminated: cuModuleLoadData reads PTX as a C string
}

// One RESULT line per probe, the grep target of the 910-roofline-switch job (tools/microbench/jobs/make_jobs.sh).
static void print_result(const ProbeResult& r) {
    char line[256];
    std::snprintf(line, sizeof line, "RESULT switch_probe probe=%s ok=%d bytes=%llu piece=%llu seconds=%.4f gbps=%.1f note=%s", r.probe,
                  r.ok ? 1 : 0, (unsigned long long)r.bytes, (unsigned long long)r.piece_bytes, r.seconds, r.gbps, r.note);
    std::puts(line);
    std::fflush(stdout);
}

static void report(const ProbeResult& r, int& not_ok) {
    print_result(r);
    if (!r.ok) ++not_ok;
}

// One PLAN line per measured class: --dry-run prints every probe's byte count and piece size with no CUDA call and no allocation.
static void print_plan(const Shape& s) {
    const struct { const char* probe; uint64_t bytes; uint64_t piece_bytes; } rows[] = {
        {kProbes[0], 0, 0},                              // the second context's own VRAM, against Shape::margin_bytes; no copy
        {kProbes[1], 0, 0},                              // its byte count is the cubin's own size, which only a run can read
        {kProbes[2], s.tier_bytes, 0},                   // one alloc/free of the whole resident set, not per piece
        {kProbes[3], s.tier_bytes, s.piece_bytes},       // the re-fill at >= 8 MB runs
        {kProbes[3], s.tier_bytes, s.small_piece_bytes}, // the re-fill at 2 MB pieces
        {kProbes[4], s.tier_bytes, s.piece_bytes},       // the pinned bulk D2H at >= 8 MB runs
        {kProbes[4], s.tier_bytes, s.small_piece_bytes}, // the pinned bulk D2H at 2 MB pieces
    };
    for (const auto& row : rows) {
        char line[128];
        std::snprintf(line, sizeof line, "PLAN switch_probe probe=%s bytes=%llu piece=%llu", row.probe, (unsigned long long)row.bytes,
                      (unsigned long long)row.piece_bytes);
        std::puts(line);
    }
    std::fflush(stdout);
}

// The five bodies (STRA-502 S0.3). The pinned host image both copy legs run against, built the way mb_h2d.cu builds one: the
// host_alloc_allowed gate (:26), cudaHostAlloc with cudaHostAllocPortable (:29), the 0x5a touch (:30), cudaFreeHost (:66).
static bool make_host_image(HostImage& img, uint64_t bytes) {
    if (bytes == 0) return false;
    if (!host_alloc_allowed(bytes)) return false;
    if (!CKS(cudaHostAlloc((void**)&img.p, (size_t)bytes, cudaHostAllocPortable))) return false;
    img.bytes = bytes;
    std::memset(img.p, 0x5a, (size_t)bytes);  // the image has to be resident before a switch is timed against it
    return true;
}

static void free_host_image(HostImage& img) {
    if (!img.p) return;
    cudaFreeHost(img.p);
    img.p = nullptr;
    img.bytes = 0;
}

// The second CUDA context's own VRAM against the profile's ceiling, plus what creating and destroying it costs. cuMemGetInfo_v2
// answers device-wide, so the delta is exactly what a second context takes away from the resident set.
static ProbeResult probe_ctx_overhead(const Shape& s) {
    ProbeResult r;
    r.probe = kProbes[0];
    const CUcontext primary = primary_context();
    if (!primary) { r.note = "no primary context"; return r; }
    CUdevice dev = 0;
    if (!driver_ok(cuDeviceGet(&dev, 0), "cuDeviceGet")) { r.note = "no device"; return r; }
    size_t free_before = 0, total = 0;
    if (!driver_ok(cuMemGetInfo_v2(&free_before, &total), "cuMemGetInfo_v2")) { r.note = "cuMemGetInfo_v2 refused"; return r; }
    CUcontext second = nullptr;
    const double t0 = now_s();
    // The 13.2.2 header decides this entry: cuda.h:90 maps cuCtxCreate to cuCtxCreate_v4, declared at :6461 as
    // (CUcontext*, CUctxCreateParams*, unsigned int, CUdevice). NULL params is the assumption this run tests: if the driver
    // refuses it, driver_ok prints the error string and the probe reports ok=0, never a number.
    const CUresult created = cuCtxCreate(&second, nullptr, 0, dev);
    const double t1 = now_s();
    if (!driver_ok(created, "cuCtxCreate(second)")) { r.note = "the second context was refused"; return r; }
    size_t free_with = 0;
    driver_ok(cuMemGetInfo_v2(&free_with, &total), "cuMemGetInfo_v2 after create");
    driver_ok(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary)");
    const double t2 = now_s();
    const CUresult destroyed = cuCtxDestroy_v2(second);
    const double t3 = now_s();
    size_t free_after = 0;
    driver_ok(cuMemGetInfo_v2(&free_after, &total), "cuMemGetInfo_v2 after destroy");
    const uint64_t overhead = free_before > free_with ? (uint64_t)(free_before - free_with) : 0;
    const uint64_t reclaimed = free_after > free_with ? (uint64_t)(free_after - free_with) : 0;
    r.ok = destroyed == CUDA_SUCCESS;
    r.bytes = overhead;
    r.seconds = (t1 - t0) + (t3 - t2);
    static char note[160];  // main prints each result before the next probe runs, so one buffer per body is enough
    std::snprintf(note, sizeof note, "create %.3f s destroy %.3f s reclaimed %llu MiB; overhead %llu MiB vs margin %llu MiB: %s",
                  t1 - t0, t3 - t2, (unsigned long long)(reclaimed >> 20), (unsigned long long)(overhead >> 20),
                  (unsigned long long)(s.margin_bytes >> 20), overhead <= s.margin_bytes ? "UNDER, A holds" : "OVER, moves to C");
    r.note = note;
    return r;
}

// cuModuleLoadData of the second kernel set. With --cubin the image is that file (PTX text or a cubin, the driver picks), which
// is the real second kernel set. Without it the probe loads its own one-kernel PTX: that measures the API floor only, and the
// note says so rather than letting the job read it as the real cost.
static ProbeResult probe_module_load(const Shape& s) {
    ProbeResult r;
    r.probe = kProbes[1];
    if (!primary_context()) { r.note = "no primary context"; return r; }
    std::vector<char> image;
    const char* source = "synthetic";
    if (s.cubin) {
        source = "file";
        FILE* f = std::fopen(s.cubin, "rb");
        if (!f) { r.note = "--cubin could not be opened"; return r; }
        std::fseek(f, 0, SEEK_END);
        const long long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (n <= 0) { std::fclose(f); r.note = "--cubin is empty"; return r; }
        image.resize((size_t)n + 1, 0);
        const size_t got = std::fread(image.data(), 1, (size_t)n, f);
        std::fclose(f);
        if ((long long)got != n) { r.note = "--cubin could not be read"; return r; }
    } else {
        image = synthetic_ptx();
        if (image.empty()) { r.note = "this device's compute capability is unknown"; return r; }
    }
    r.bytes = (uint64_t)image.size() - 1;
    CUmodule mod = nullptr;
    const double t0 = now_s();
    const CUresult loaded = cuModuleLoadData(&mod, image.data());
    const double t1 = now_s();
    if (!driver_ok(loaded, "cuModuleLoadData")) { r.note = "the image was refused"; return r; }
    r.ok = driver_ok(cuModuleUnload(mod), "cuModuleUnload");
    r.seconds = t1 - t0;
    static char note[160];
    std::snprintf(note, sizeof note, "%s image %llu B; %s", source, (unsigned long long)r.bytes,
                  s.cubin ? "the second kernel set as given" : "API FLOOR ONLY, pass --cubin for the real set");
    r.note = note;
    return r;
}

// One alloc/free of the resident set: what a switch frees, and the VRAM it re-fills into. gpu_budget_bytes is the whole device
// (deploy/rust-runtime/profiles/rtx5090-32g.json:5), so the full-tier alloc can be refused by the context's own footprint; then
// the probe measures the largest the device offers at run time and names the size it actually used.
static ProbeResult probe_tier_alloc(const Shape& s) {
    ProbeResult r;
    r.probe = kProbes[2];
    if (!primary_context()) { r.note = "no primary context"; return r; }
    size_t free_now = 0, total = 0;
    if (!driver_ok(cuMemGetInfo_v2(&free_now, &total), "cuMemGetInfo_v2")) { r.note = "cuMemGetInfo_v2 refused"; return r; }
    CUdeviceptr p = 0;
    double t0 = now_s();
    CUresult res = cuMemAlloc_v2(&p, (size_t)s.tier_bytes);
    double t1 = now_s();
    uint64_t bytes = s.tier_bytes;
    bool substituted = false;
    if (res != CUDA_SUCCESS) {
        driver_ok(res, "cuMemAlloc_v2(tier)");
        bytes = (uint64_t)free_now;
        substituted = true;
        t0 = now_s();
        res = cuMemAlloc_v2(&p, (size_t)bytes);
        t1 = now_s();
    }
    if (!driver_ok(res, "cuMemAlloc_v2")) { r.note = "refused at the tier size and at the free figure"; return r; }
    const double alloc_s = t1 - t0;
    t0 = now_s();
    const CUresult freed = cuMemFree_v2(p);
    t1 = now_s();
    r.ok = freed == CUDA_SUCCESS;
    r.bytes = bytes;
    r.seconds = alloc_s + (t1 - t0);
    static char note[160];
    std::snprintf(note, sizeof note, "alloc %.3f s free %.3f s; free at run %llu MiB of %llu MiB%s", alloc_s, t1 - t0,
                  (unsigned long long)(free_now >> 20), (unsigned long long)(total >> 20),
                  substituted ? " (tier refused: measured at the free figure)" : "");
    r.note = note;
    return r;
}

// The device side of both copy legs: a slab of at most 1 GiB and at least eight pieces of the class being measured. The set a
// switch frees and re-fills is what probe_tier_alloc measures; here only the bandwidth of the leg matters.
static uint8_t* make_slab(uint64_t max_piece, uint64_t& bytes_out) {
    uint64_t bytes = max_piece * 8;
    if (bytes > (1ull << 30)) bytes = max_piece > (1ull << 30) ? max_piece : (1ull << 30);
    uint8_t* p = nullptr;
    if (!CKS(cudaMalloc((void**)&p, (size_t)bytes))) return nullptr;
    bytes_out = bytes;
    return p;
}

// One leg: `total` bytes moved in runs of `piece` between the pinned image and the slab, on one non-blocking stream, sequential
// host offsets, then one stream synchronize - the method of mb_h2d.cu run_copy (:81-101) at ns=1, so its GB/s is comparable
// with the 51.3 / 46.3 GB/s already filed for these two classes.
static bool copy_leg(bool h2d, const HostImage& img, uint8_t* dev, uint64_t dev_bytes, uint64_t piece, uint64_t total,
                     cudaStream_t st, uint64_t& moved_out, double& seconds_out, double& gbps_out) {
    moved_out = 0;
    seconds_out = 0.0;
    gbps_out = 0.0;
    if (piece == 0 || total < piece || dev_bytes < piece || img.bytes <= piece) return false;
    const uint64_t nslots = dev_bytes / piece;
    const uint64_t ncopies = total / piece;
    if (!CKS(cudaStreamSynchronize(st))) return false;
    const double t0 = now_s();
    for (uint64_t i = 0; i < ncopies; ++i) {
        const size_t slot = (size_t)(i % nslots);
        const size_t hoff = (size_t)((i * piece) % (img.bytes - piece));
        const bool moved = h2d ? CKS(cudaMemcpyAsync(dev + slot * piece, img.p + hoff, (size_t)piece, cudaMemcpyHostToDevice, st))
                               : CKS(cudaMemcpyAsync(img.p + hoff, dev + slot * piece, (size_t)piece, cudaMemcpyDeviceToHost, st));
        if (!moved) return false;
    }
    if (!CKS(cudaStreamSynchronize(st))) return false;
    seconds_out = now_s() - t0;
    moved_out = ncopies * piece;
    gbps_out = seconds_out > 0.0 ? (double)moved_out / seconds_out / 1e9 : 0.0;
    return seconds_out > 0.0;
}

// The two copy legs of a switch, measured at both piece classes. The >= 8 MB class is the returned result; the 2 MB class prints
// its own RESULT line so the job reads both as fields, and a failed leg makes the probe report ok=0.
static ProbeResult probe_copy_legs(const Shape& s, const HostImage& img, const char* name, bool h2d) {
    ProbeResult r;
    r.probe = name;
    if (!img.p) { r.note = "no pinned host image (see stderr)"; return r; }
    uint64_t slab_bytes = 0;
    uint8_t* dev = make_slab(std::max(s.piece_bytes, s.small_piece_bytes), slab_bytes);
    if (!dev) { r.note = "no device slab for the copy legs"; return r; }
    cudaStream_t st = nullptr;
    if (!CKS(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking))) { cudaFree(dev); r.note = "no non-blocking stream"; return r; }
    uint64_t moved = 0, moved_small = 0;
    double sec = 0.0, gb = 0.0, sec_small = 0.0, gb_small = 0.0;
    const bool big = copy_leg(h2d, img, dev, slab_bytes, s.piece_bytes, s.tier_bytes, st, moved, sec, gb);
    const bool small = copy_leg(h2d, img, dev, slab_bytes, s.small_piece_bytes, s.tier_bytes, st, moved_small, sec_small, gb_small);
    cudaStreamDestroy(st);
    cudaFree(dev);
    r.bytes = moved;
    r.piece_bytes = s.piece_bytes;
    r.seconds = sec;
    r.gbps = gb;
    r.ok = big;
    ProbeResult other = r;
    other.bytes = moved_small;
    other.piece_bytes = s.small_piece_bytes;
    other.seconds = sec_small;
    other.gbps = gb_small;
    other.ok = small;
    static char note[160];  // one buffer per line, printed before the next probe runs
    std::snprintf(note, sizeof note, "%s leg at the %llu B piece class, %.3f s for %llu MiB", h2d ? "H2D" : "D2H",
                  (unsigned long long)s.piece_bytes, sec, (unsigned long long)(moved >> 20));
    r.note = note;
    static char other_note[160];  // a second buffer: main prints the returned result after this line has been printed
    std::snprintf(other_note, sizeof other_note, "%s leg at the %llu B piece class, %.3f s for %llu MiB", h2d ? "H2D" : "D2H",
                  (unsigned long long)s.small_piece_bytes, sec_small, (unsigned long long)(moved_small >> 20));
    other.note = other_note;
    print_result(other);
    if (!small) {
        r.ok = false;
        r.note = "the small-piece leg failed; the line above is the >= 8 MB leg";
    }
    return r;
}

static ProbeResult probe_refill_h2d(const Shape& s, const HostImage& img) { return probe_copy_legs(s, img, kProbes[3], true); }
static ProbeResult probe_bulk_d2h(const Shape& s, const HostImage& img) { return probe_copy_legs(s, img, kProbes[4], false); }

int main(int argc, char** argv) {
    Shape s;
    bool list = false, dry = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--list")) list = true;
        else if (!std::strcmp(argv[i], "--dry-run")) dry = true;
        else if (!std::strcmp(argv[i], "--tier-gib") && i + 1 < argc) s.tier_bytes = (uint64_t)(std::atof(argv[++i]) * (1ull << 30));
        else if (!std::strcmp(argv[i], "--tier-bytes") && i + 1 < argc) s.tier_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--piece-bytes") && i + 1 < argc) s.piece_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--small-piece-bytes") && i + 1 < argc) s.small_piece_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--margin-mib") && i + 1 < argc) s.margin_bytes = (uint64_t)std::atoll(argv[++i]) << 20;
        else if (!std::strcmp(argv[i], "--cubin") && i + 1 < argc) s.cubin = argv[++i];
        else {
            std::fprintf(stderr, "mb_switch_probe: unknown argument %s\n", argv[i]);
            return 4;
        }
    }
    if (list) {
        for (size_t i = 0; i < kProbeCount; ++i) std::printf("%s\n", kProbes[i]);
        return 0;
    }
    if (dry) {
        std::printf("# dry run: no CUDA call and no allocation on this path\n");
        print_plan(s);
        return 0;
    }
    // The five probes, in the order of kProbes. The pinned image is made only for the two copy legs and only after the three VRAM-side
    // probes, so a 30 GiB cudaHostAlloc cannot perturb what the context and module probes measure; S0.3 keeps that order.
    int not_ok = 0;
    report(probe_ctx_overhead(s), not_ok);
    report(probe_module_load(s), not_ok);
    report(probe_tier_alloc(s), not_ok);
    HostImage img;
    if (!make_host_image(img, s.tier_bytes))
        std::fprintf(stderr, "mb_switch_probe: no pinned host image of %.1f GiB, the copy legs report ok=0\n", s.tier_bytes / 1073741824.0);
    report(probe_refill_h2d(s, img), not_ok);
    report(probe_bulk_d2h(s, img), not_ok);
    free_host_image(img);
    if (not_ok) {
        std::fprintf(stderr, "mb_switch_probe: %d of %zu probes reported nothing\n", not_ok, kProbeCount);
        return 3;
    }
    return 0;
}
