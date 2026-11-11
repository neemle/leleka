# Codex comparison: LELK = Leleka, KAR PLE (rtx5090-32g, standalone stack; KAR on / off study), LELG = Leleka, GGUF PLE (rtx5090-32g-gguf-ple, standalone stack; KAR on / off study)

Temperature 0 is injected for every arm; same Codex CLI, same prompts, same limits; no AGENTS.md pad. Greedy sessions are not reproducible run to run, so read the repetitions, not one cell.

## nestng-crm

| variant | rep | accepted | checks | browser | rounds (failed) | tool calls | wall s | decode tok/s | ttfb s | s/request | in tokens (cached) | ctx peak | termination |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LELG | 1 | yes | 56/56 | - | 46 (0) | 51 | 473.1 | 166.6 | 0.01 | 9.13 | 2715439 (0.988) | 95303 | exited |
| LELG | 2 | yes | 56/56 | - | 69 (0) | 34 | 447.1 | 162.3 | 0.01 | 6.05 | 3577072 (0.994) | 93386 | exited |
| LELG | 3 | yes | 56/56 | - | 86 (0) | 51 | 711.2 | 159.4 | 0.01 | 6.82 | 5867168 (0.995) | 122973 | exited |
| LELK | 1 | yes | 56/56 | - | 108 (1) | 63 | 679.7 | 155.8 | 0.01 | 5.83 | 7877962 (0.995) | 129622 | exited |
| LELK | 2 | yes | 56/56 | - | 59 (0) | 58 | 444.6 | 166.6 | 0.01 | 7.05 | 3212731 (0.992) | 94684 | exited |
| LELK | 3 | yes | 56/56 | - | 87 (0) | 94 | 657.2 | 161.0 | 0.01 | 6.97 | 6316412 (0.995) | 129163 | exited |

| variant | n | accepted | rounds | tool calls | wall s | decode tok/s | s/request |
|---|---|---|---|---|---|---|---|
| LELK | 3 | 3/3 | 84.7 ± 24.6 | 71.7 ± 19.5 | 593.8 ± 129.7 | 161.1 ± 5.4 | 6.6 ± 0.7 |
| LELG | 3 | 3/3 | 67.0 ± 20.1 | 45.3 ± 9.8 | 543.8 ± 145.6 | 162.8 ± 3.6 | 7.3 ± 1.6 |

Paired by repetition, LELG - LELK GGUF PLE minus KAR PLE (same runtime, KAR on / off study) (3 pairs):

* rounds: -17.7 ± 38.8 (per pair: -62.0, +10.0, -1.0)
* tool calls: -26.3 ± 15.6 (per pair: -12.0, -24.0, -43.0)
* wall s: -50.0 ± 138.0 (per pair: -206.6, +2.5, +54.0)
* decode tok/s: 1.6 ± 8.1 (per pair: +10.8, -4.3, -1.6)

## ttt

| variant | rep | accepted | checks | browser | rounds (failed) | tool calls | wall s | decode tok/s | ttfb s | s/request | in tokens (cached) | ctx peak | termination |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LELG | 1 | yes | 14/14 | - | 15 (0) | 15 | 119.0 | 160.2 | 0.01 | 7.71 | 330727 (0.985) | 31174 | exited |
| LELG | 2 | yes | 14/14 | - | 19 (0) | 20 | 144.5 | 159.4 | 0.01 | 7.27 | 481036 (0.977) | 40880 | exited |
| LELG | 3 | yes | 14/14 | - | 29 (0) | 30 | 167.5 | 154.9 | 0.01 | 5.61 | 841273 (0.988) | 40617 | exited |
| LELK | 1 | yes | 14/14 | - | 19 (0) | 18 | 185.0 | 169.2 | 0.01 | 9.54 | 515237 (0.99) | 43341 | exited |
| LELK | 2 | yes | 14/14 | - | 21 (0) | 23 | 183.0 | 159.1 | 0.01 | 8.5 | 584656 (0.991) | 41255 | exited |
| LELK | 3 | yes | 14/14 | - | 22 (0) | 25 | 202.5 | 160.5 | 0.01 | 9.0 | 716701 (0.987) | 47622 | exited |

| variant | n | accepted | rounds | tool calls | wall s | decode tok/s | s/request |
|---|---|---|---|---|---|---|---|
| LELK | 3 | 3/3 | 20.7 ± 1.5 | 22.0 ± 3.6 | 190.2 ± 10.7 | 162.9 ± 5.5 | 9.0 ± 0.5 |
| LELG | 3 | 3/3 | 21.0 ± 7.2 | 21.7 ± 7.6 | 143.7 ± 24.3 | 158.2 ± 2.9 | 6.9 ± 1.1 |

Paired by repetition, LELG - LELK GGUF PLE minus KAR PLE (same runtime, KAR on / off study) (3 pairs):

* rounds: 0.3 ± 5.9 (per pair: -4.0, -2.0, +7.0)
* tool calls: -0.3 ± 4.6 (per pair: -3.0, -3.0, +5.0)
* wall s: -46.5 ± 17.0 (per pair: -66.0, -38.5, -35.0)
* decode tok/s: -4.8 ± 4.7 (per pair: -9.0, +0.3, -5.6)

## Sessions to read

* LELG nestng-crm r1: `/data/leleka-e2e/kar-off-ab/runs/codex/LELG/nestng-crm-r1/transcript.md` (yes, 46 rounds)
* LELG nestng-crm r2: `/data/leleka-e2e/kar-off-ab/runs/codex/LELG/nestng-crm-r2/transcript.md` (yes, 69 rounds)
* LELG nestng-crm r3: `/data/leleka-e2e/kar-off-ab/runs/codex/LELG/nestng-crm-r3/transcript.md` (yes, 86 rounds)
* LELK nestng-crm r1: `/data/leleka-e2e/kar-off-ab/runs/codex/LELK/nestng-crm-r1/transcript.md` (yes, 108 rounds)
* LELK nestng-crm r2: `/data/leleka-e2e/kar-off-ab/runs/codex/LELK/nestng-crm-r2/transcript.md` (yes, 59 rounds)
* LELK nestng-crm r3: `/data/leleka-e2e/kar-off-ab/runs/codex/LELK/nestng-crm-r3/transcript.md` (yes, 87 rounds)
* LELG ttt r1: `/data/leleka-e2e/kar-off-ab/runs/codex/LELG/ttt-r1/transcript.md` (yes, 15 rounds)
* LELG ttt r2: `/data/leleka-e2e/kar-off-ab/runs/codex/LELG/ttt-r2/transcript.md` (yes, 19 rounds)
* LELG ttt r3: `/data/leleka-e2e/kar-off-ab/runs/codex/LELG/ttt-r3/transcript.md` (yes, 29 rounds)
* LELK ttt r1: `/data/leleka-e2e/kar-off-ab/runs/codex/LELK/ttt-r1/transcript.md` (yes, 19 rounds)
* LELK ttt r2: `/data/leleka-e2e/kar-off-ab/runs/codex/LELK/ttt-r2/transcript.md` (yes, 21 rounds)
* LELK ttt r3: `/data/leleka-e2e/kar-off-ab/runs/codex/LELK/ttt-r3/transcript.md` (yes, 22 rounds)
