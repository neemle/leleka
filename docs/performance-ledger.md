# Performance ledger

**Status:** no controlled baseline has been measured in this repository. The numbers in `PROJECT_CHARTER.md` are preliminary reference points.

For each baseline or A/B result, store the machine-readable report under a documented artifact location and add a short entry here with its digest or permanent reference.

## Required record

- Date, benchmark harness commit, engine commit, and control-plane commit.
- Model name, quantization, and file digest.
- GPU, driver, CUDA toolkit, power limit, and relevant clock conditions.
- Context mode, KV format and residency, slots, batch size, speculation policy, and all other effective settings.
- Workload identity; prompt/output token counts; cold or warm cache state.
- TTFT, prefill tok/s, decode tok/s, end-to-end wall time, and aggregate throughput where applicable.
- Draft acceptance, expert-cache hit rate, KV-streaming hit rate, and RAM/VRAM/PCIe traffic where measured.
- Per-run data, mean, median, percentiles, confidence interval, and paired A/B method.
- Protocol, deterministic, model-quality, performance, and stability gate results as applicable.

## Entries

No verified entries yet.
