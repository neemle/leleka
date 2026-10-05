# Row-major PLE packet assembly probe, 2026-10-03

## Purpose and setup

The earlier [expert-cache pressure test](2026-10-03-expert-cache-pressure.md)
showed that keeping one 10 GiB compressed PLE record in 32 GB of VRAM
displaces 5,257 expert slots. This isolated probe asks whether a row-oriented
layout can instead assemble **small compressed packets** fast enough for GPU
transfer and CUDA decoding.

On the Linux RTX 5090, NVIDIA driver 595.91.07, a private Qwen3.8-Flash-Next
IQ3_S KAR v4 archive was opened with full payload CRC verification. The same
first PLE part, level 2, and deterministic random row IDs (seed 42) were used
in both arms. The code was built with CUDA 12.8.1 for `sm_120`. The archive's
model provenance and quality limits are in
[the prior paired report](2026-10-03-kar-ple-ab.md).

The control arm assembled row packets directly from KAR's separate scales and
bit-plane regions. The candidate transposed **all 200 million rows of this
part** into a 10,000,000,000-byte private RAM array: five scales and two sets
of five bit-plane words per 160-value row, or 50 bytes/row. The candidate
then assembled the same GPU packet from that array. The CUDA upload and
decoder were identical in both arms. No secondary archive was written and no
10 GiB GPU allocation was made. The RAM array is an **upper bound** for a
future row-oriented on-disk layout, not a deployable bounded cache.

| Rows per request | Source layout | First packet build | Warm packet build median | GPU upload + decode median | Packet bytes | F32 checksum |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 16 | Current KAR | 0.1140 ms | 0.000280 ms | 0.005952 ms | 808 | `37855ae97b50a8cf` |
| 16 | Row-major RAM | 0.00245 ms | 0.000080 ms | 0.005952 ms | 808 | `37855ae97b50a8cf` |
| 4,096 | Current KAR | 20.371 ms | 0.163799 ms | 0.021664 ms | 204,808 | `00cc55a3da2ef31b` |
| 4,096 | Row-major RAM | 1.036 ms | 0.027480 ms | 0.021632 ms | 204,808 | `00cc55a3da2ef31b` |

The 4,096-row checksum also matched the independent CPU KAR gather in the
[resident-row experiment](2026-10-03-gpu-resident-rows.md). The 16-row control
and candidate matched each other byte for byte, including each row checksum.
One-time row-major RAM construction took 2.37–3.97 s per invocation **after**
the archive scan; archive verification itself took 80–86 s. Neither cost is
included in packet or GPU stage timings. Each arm and row count had one
invocation with 100 warm GPU repetitions and five warm packet builds. These
short kernel timings do not establish end-to-end throughput.

For 4,096 scattered rows, the row-major array cut warm host packet assembly
from 0.164 to 0.027 ms. For a 16-row token it cut first assembly from 0.114
to 0.00245 ms, while the warm GPU stage stayed around 5.95 µs. Direct F32
upload of 16 rows took about 1.47 µs in this same smoke target, but that
comparison excludes the original PLE table's CPU read/dequantization. The
row-major array consumes 10 GB of **host RAM**, and all requests came from
warm memory after an archive-wide CRC scan. Cold random storage reads, PLE
projection, expert/KV cache interaction, scheduler overhead, and model
quality were not measured.

The next artifact should encode small row-major blocks inside a verified,
provenance-bound model format. A bounded GPU cache can then admit only
requested compressed blocks, decode them on the PLE stream, and evict them
without sacrificing most expert slots. Before choosing block size or a
production path, measure real PLE row reuse, cold storage page faults, full
request latency, and model/tool-call quality against the native baseline.
