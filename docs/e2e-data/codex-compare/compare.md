# Codex comparison: LEL = Leleka (release package, KAR, shipped), VAN = vanilla Strata 0.2.6 (shipped defaults), VANL = vanilla Strata 0.2.6 (lossy defaults off)

Temperature 0 is injected for every arm; same Codex CLI, same prompts, same limits; no AGENTS.md pad. Greedy sessions are not reproducible run to run, so read the repetitions, not one cell.

## nestng-crm

| variant | rep | accepted | checks | browser | rounds (failed) | tool calls | wall s | decode tok/s | ttfb s | s/request | in tokens (cached) | ctx peak | termination |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LEL | 1 | yes | 56/56 | - | 47 (0) | 51 | 422.1 | 164.6 | 0.01 | 8.42 | 2511859 (0.988) | 90285 | exited |
| LEL | 2 | yes | 56/56 | - | 62 (0) | 66 | 506.6 | 162.1 | 0.01 | 7.55 | 3798562 (0.992) | 103329 | exited |
| LEL | 3 | yes | 56/56 | - | 53 (0) | 59 | 536.6 | 162.7 | 0.01 | 9.06 | 3495925 (0.99) | 103081 | exited |
| VAN | 1 | yes | 56/56 | - | 83 (0) | 57 | 529.7 | 219.7 | 0.02 | 4.6 | 4741349 (0.992) | 115954 | exited |
| VAN | 2 | yes | 56/56 | - | 81 (0) | 84 | 440.1 | 216.8 | 0.02 | 4.85 | 5623176 (0.994) | 122547 | exited |
| VAN | 3 | yes | 56/56 | - | 50 (0) | 33 | 332.1 | 227.8 | 0.02 | 6.18 | 2899464 (0.992) | 92765 | exited |
| VANL | 1 | yes | 56/56 | - | 67 (0) | 67 | 553.7 | 201.4 | 0.02 | 5.79 | 4618534 (0.991) | 107493 | exited |
| VANL | 2 | yes | 56/56 | - | 41 (0) | 52 | 345.6 | 206.2 | 0.02 | 7.76 | 2175093 (0.988) | 88382 | exited |
| VANL | 3 | yes | 56/56 | - | 78 (0) | 44 | 486.1 | 198.7 | 0.02 | 5.38 | 5092190 (0.991) | 113974 | exited |

| variant | n | accepted | rounds | tool calls | wall s | decode tok/s | s/request |
|---|---|---|---|---|---|---|---|
| LEL | 3 | 3/3 | 54.0 ± 7.5 | 58.7 ± 7.5 | 488.4 ± 59.4 | 163.1 ± 1.3 | 8.3 ± 0.8 |
| VAN | 3 | 3/3 | 71.3 ± 18.5 | 58.0 ± 25.5 | 434.0 ± 98.9 | 221.4 ± 5.7 | 5.2 ± 0.8 |
| VANL | 3 | 3/3 | 62.0 ± 19.0 | 54.3 ± 11.7 | 461.8 ± 106.2 | 202.1 ± 3.8 | 6.3 ± 1.3 |

Paired by repetition, LEL - VANL Leleka minus the reference (3 pairs):

* rounds: -8.0 ± 25.2 (per pair: -20.0, +21.0, -25.0)
* tool calls: 4.3 ± 17.6 (per pair: -16.0, +14.0, +15.0)
* wall s: 26.6 ± 147.8 (per pair: -131.6, +161.0, +50.5)
* decode tok/s: -39.0 ± 4.5 (per pair: -36.8, -44.1, -36.0)

Paired by repetition, VAN - VANL vanilla shipped minus the reference (the cost of vanilla's lossy defaults) (3 pairs):

* rounds: 9.3 ± 34.5 (per pair: +16.0, +40.0, -28.0)
* tool calls: 3.7 ± 24.5 (per pair: -10.0, +32.0, -11.0)
* wall s: -27.8 ± 124.3 (per pair: -24.0, +94.5, -154.0)
* decode tok/s: 19.3 ± 9.3 (per pair: +18.3, +10.6, +29.1)

Paired by repetition, LEL - VAN Leleka minus vanilla shipped (3 pairs):

* rounds: -17.3 ± 19.6 (per pair: -36.0, -19.0, +3.0)
* tool calls: 0.7 ± 22.7 (per pair: -6.0, -18.0, +26.0)
* wall s: 54.5 ± 156.4 (per pair: -107.6, +66.5, +204.5)
* decode tok/s: -58.3 ± 5.9 (per pair: -55.1, -54.7, -65.1)

## ttt

| variant | rep | accepted | checks | browser | rounds (failed) | tool calls | wall s | decode tok/s | ttfb s | s/request | in tokens (cached) | ctx peak | termination |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LEL | 1 | yes | 14/14 | - | 15 (0) | 15 | 140.5 | 163.5 | 0.01 | 9.25 | 373948 (0.985) | 35542 | exited |
| LEL | 2 | yes | 14/14 | - | 22 (0) | 25 | 226.6 | 162.1 | 0.01 | 9.64 | 787129 (0.985) | 53741 | exited |
| LEL | 3 | yes | 14/14 | - | 16 (0) | 19 | 166.5 | 167.4 | 0.01 | 10.21 | 446958 (0.982) | 41477 | exited |
| VAN | 1 | yes | 14/14 | - | 9 (0) | 11 | 104.5 | 226.3 | 0.01 | 11.32 | 214588 (0.949) | 34256 | exited |
| VAN | 2 | yes | 14/14 | - | 15 (0) | 15 | 93.0 | 225.2 | 0.01 | 5.97 | 355955 (0.989) | 31695 | exited |
| VAN | 3 | yes | 14/14 | - | 14 (0) | 15 | 100.5 | 225.5 | 0.01 | 6.85 | 324762 (0.987) | 33608 | exited |
| VANL | 1 | yes | 14/14 | - | 15 (0) | 15 | 146.5 | 203.3 | 0.02 | 9.57 | 474848 (0.977) | 42768 | exited |
| VANL | 2 | yes | 14/14 | - | 24 (0) | 23 | 137.0 | 202.6 | 0.01 | 5.55 | 723264 (0.99) | 41670 | exited |
| VANL | 3 | yes | 14/14 | - | 18 (0) | 17 | 126.5 | 200.1 | 0.01 | 6.84 | 462695 (0.986) | 38809 | exited |

| variant | n | accepted | rounds | tool calls | wall s | decode tok/s | s/request |
|---|---|---|---|---|---|---|---|
| LEL | 3 | 3/3 | 17.7 ± 3.8 | 19.7 ± 5.0 | 177.9 ± 44.2 | 164.3 ± 2.7 | 9.7 ± 0.5 |
| VAN | 3 | 3/3 | 12.7 ± 3.2 | 13.7 ± 2.3 | 99.3 ± 5.8 | 225.7 ± 0.6 | 8.0 ± 2.9 |
| VANL | 3 | 3/3 | 19.0 ± 4.6 | 18.3 ± 4.2 | 136.7 ± 10.0 | 202.0 ± 1.7 | 7.3 ± 2.1 |

Paired by repetition, LEL - VANL Leleka minus the reference (3 pairs):

* rounds: -1.3 ± 1.2 (per pair: +0.0, -2.0, -2.0)
* tool calls: 1.3 ± 1.2 (per pair: +0.0, +2.0, +2.0)
* wall s: 41.2 ± 47.8 (per pair: -6.0, +89.6, +40.0)
* decode tok/s: -37.7 ± 4.3 (per pair: -39.8, -40.5, -32.7)

Paired by repetition, VAN - VANL vanilla shipped minus the reference (the cost of vanilla's lossy defaults) (3 pairs):

* rounds: -6.3 ± 2.5 (per pair: -6.0, -9.0, -4.0)
* tool calls: -4.7 ± 3.1 (per pair: -4.0, -8.0, -2.0)
* wall s: -37.3 ± 9.9 (per pair: -42.0, -44.0, -26.0)
* decode tok/s: 23.7 ± 1.5 (per pair: +23.0, +22.6, +25.4)

Paired by repetition, LEL - VAN Leleka minus vanilla shipped (3 pairs):

* rounds: 5.0 ± 2.6 (per pair: +6.0, +7.0, +2.0)
* tool calls: 6.0 ± 3.5 (per pair: +4.0, +10.0, +4.0)
* wall s: 78.5 ± 50.0 (per pair: +36.0, +133.6, +66.0)
* decode tok/s: -61.3 ± 2.8 (per pair: -62.8, -63.1, -58.1)

## Sessions to read

* LEL nestng-crm r1: `/data/leleka-e2e/codex-compare/runs/main/LEL/nestng-crm-r1/transcript.md` (yes, 47 rounds)
* LEL nestng-crm r2: `/data/leleka-e2e/codex-compare/runs/main/LEL/nestng-crm-r2/transcript.md` (yes, 62 rounds)
* LEL nestng-crm r3: `/data/leleka-e2e/codex-compare/runs/main/LEL/nestng-crm-r3/transcript.md` (yes, 53 rounds)
* VAN nestng-crm r1: `/data/leleka-e2e/codex-compare/runs/main/VAN/nestng-crm-r1/transcript.md` (yes, 83 rounds)
* VAN nestng-crm r2: `/data/leleka-e2e/codex-compare/runs/main/VAN/nestng-crm-r2/transcript.md` (yes, 81 rounds)
* VAN nestng-crm r3: `/data/leleka-e2e/codex-compare/runs/main/VAN/nestng-crm-r3/transcript.md` (yes, 50 rounds)
* VANL nestng-crm r1: `/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r1/transcript.md` (yes, 67 rounds)
* VANL nestng-crm r2: `/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2/transcript.md` (yes, 41 rounds)
* VANL nestng-crm r3: `/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r3/transcript.md` (yes, 78 rounds)
* LEL ttt r1: `/data/leleka-e2e/codex-compare/runs/main/LEL/ttt-r1/transcript.md` (yes, 15 rounds)
* LEL ttt r2: `/data/leleka-e2e/codex-compare/runs/main/LEL/ttt-r2/transcript.md` (yes, 22 rounds)
* LEL ttt r3: `/data/leleka-e2e/codex-compare/runs/main/LEL/ttt-r3/transcript.md` (yes, 16 rounds)
* VAN ttt r1: `/data/leleka-e2e/codex-compare/runs/main/VAN/ttt-r1/transcript.md` (yes, 9 rounds)
* VAN ttt r2: `/data/leleka-e2e/codex-compare/runs/main/VAN/ttt-r2/transcript.md` (yes, 15 rounds)
* VAN ttt r3: `/data/leleka-e2e/codex-compare/runs/main/VAN/ttt-r3/transcript.md` (yes, 14 rounds)
* VANL ttt r1: `/data/leleka-e2e/codex-compare/runs/main/VANL/ttt-r1/transcript.md` (yes, 15 rounds)
* VANL ttt r2: `/data/leleka-e2e/codex-compare/runs/main/VANL/ttt-r2/transcript.md` (yes, 24 rounds)
* VANL ttt r3: `/data/leleka-e2e/codex-compare/runs/main/VANL/ttt-r3/transcript.md` (yes, 18 rounds)
