// The model-switch probe: what each piece of a warm swap between two models costs on the 5090, measured before any of it is built.
//   mb_switch_probe --list
// STRA-502 S0. A switch is a free of the outgoing model's VRAM set plus a re-fill of the incoming model's pinned image, so these five
// numbers are its whole cost: the second CUDA context's own VRAM overhead against the profile's margin (safety_margin_mib 512 at
// crates/model-profile/profiles/flash-next-sm120-32g.yaml:60 plus reserve_mib 2048 at deploy/rust-runtime/profiles/rtx5090-32g.json:19);
// cuModuleLoad of the second kernel set; alloc/free of a tier-sized set; the H2D re-fill at tier shapes (the >= 8 MB runs and the 2 MB
// pieces); and the PINNED bulk D2H, the leg the exchange needs and the class never measured here (the pageable path runs at the
// 19.4 GB/s class). No model, no engine code, nothing loaded from a shard.
// RESULT switch_probe probe=... key=value ... - one line per probe, the format of the other microbenchmarks (mb_common.h:2).
#include <cuda_runtime.h>
#include "mb_common.h"

// The five probes, in the order main will run them. These names are the keys the job output is grepped by, so they are fixed here.
static const char* const kProbes[] = {"ctx_overhead", "module_load", "tier_alloc", "refill_h2d", "bulk_d2h"};
static const size_t kProbeCount = sizeof kProbes / sizeof kProbes[0];

// Scale 1 (STRA-502 S0.1): the file, the probe table and the CLI, nothing else. The result struct, the five probe signatures, main
// calling them in order and the pinned-host-buffer shape (mb_h2d.cu:30 cudaHostAlloc) are S0.2; the bodies and the run are S0.3.
// Nothing here touches the GPU: without --list the program refuses, so a scale-1 binary can never be read as a measurement.
int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--list")) {
        for (size_t i = 0; i < kProbeCount; ++i) std::printf("%s\n", kProbes[i]);
        return 0;
    }
    std::fprintf(stderr, "mb_switch_probe: no probe body yet (STRA-502 S0.1); --list prints the %zu probe names\n", kProbeCount);
    return 4;
}