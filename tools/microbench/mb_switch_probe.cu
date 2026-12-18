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
    const char* cubin = nullptr;  // the second kernel set; null means the engine's own module, located at run time (S0.3)
};

// One probe's answer, printed as one RESULT line. ok=0 when the probe refused or has no body yet, so a job can never read a pending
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

// Scale 2 (STRA-502 S0.2): the seam. These are the signatures main calls, in the order of kProbes; the bodies and the run are S0.3.
static bool make_host_image(HostImage& img, uint64_t bytes);
static void free_host_image(HostImage& img);
static ProbeResult probe_ctx_overhead(const Shape& s);
static ProbeResult probe_module_load(const Shape& s);
static ProbeResult probe_tier_alloc(const Shape& s);
static ProbeResult probe_refill_h2d(const Shape& s, const HostImage& img);
static ProbeResult probe_bulk_d2h(const Shape& s, const HostImage& img);

static ProbeResult pending(const char* name) {
    ProbeResult r;
    r.probe = name;
    r.note = "probe body pending (STRA-502 S0.3)";
    return r;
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

// The five bodies are S0.3. Until then each reports ok=0, so the 5090 job cannot print a pending probe as a number.
static bool make_host_image(HostImage&, uint64_t) { return false; }
static void free_host_image(HostImage&) {}
static ProbeResult probe_ctx_overhead(const Shape&) { return pending(kProbes[0]); }
static ProbeResult probe_module_load(const Shape&) { return pending(kProbes[1]); }
static ProbeResult probe_tier_alloc(const Shape&) { return pending(kProbes[2]); }
static ProbeResult probe_refill_h2d(const Shape&, const HostImage&) { return pending(kProbes[3]); }
static ProbeResult probe_bulk_d2h(const Shape&, const HostImage&) { return pending(kProbes[4]); }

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
    // probes, so a 30 GiB cudaHostAlloc cannot perturb what the context and module probes measure; S0.3 keeps or corrects that order.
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
        std::fprintf(stderr, "mb_switch_probe: %d of %zu probes reported nothing (their bodies are STRA-502 S0.3)\n", not_ok, kProbeCount);
        return 3;
    }
    return 0;
}
