# Codex lossy-delta: index of 27 cells

Variants: V1 = vanilla lossy; V2 = vanilla lossless; V3 = ours lossy; V4 = ours lossless

## Cells

| set | variant | task | rep | rounds (ok/failed) | accepted | termination | wall s | ctx peak | in/round p50 | out/round p50 (max) | decode tok/s | skip entries | final message tail | transcript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | LEL | nestng-crm | 1 | 47 (47/0) | yes | exited | 422 | 90285 | 50176 | 573 (6186) | 164.6 | None | identically. `README.md` documents how to run the API, the app and the tests, plus the API contract. | /data/leleka-e2e/codex-compare/runs/main/LEL/nestng-crm-r1/transcript.md |
| - | LEL | nestng-crm | 2 | 62 (62/0) | yes | exited | 507 | 103329 | 59010 | 805 (10081) | 162.1 | None | im was removed from the repo. `README.md` documents how to run the API, the tests, and the frontend. | /data/leleka-e2e/codex-compare/runs/main/LEL/nestng-crm-r2/transcript.md |
| - | LEL | nestng-crm | 3 | 53 (53/0) | yes | exited | 537 | 103081 | 66118 | 950 (14898) | 162.7 | None |  `npm run test:e2e` runs as written. `README.md` documents how to build, run, test and curl the API. | /data/leleka-e2e/codex-compare/runs/main/LEL/nestng-crm-r3/transcript.md |
| - | VAN | nestng-crm | 1 | 83 (83/0) | yes | exited | 530 | 115954 | 50232 | 527 (10505) | 219.7 | 1588212 | t the top level documents how to run the API, the app and both test commands, plus the API contract. | /data/leleka-e2e/codex-compare/runs/main/VAN/nestng-crm-r1/transcript.md |
| - | VAN | nestng-crm | 2 | 81 (81/0) | yes | exited | 440 | 122547 | 72329 | 476 (8026) | 216.8 | 1506780 | to also commit this, or add a `curl` smoke script for when you run it on a machine where ports work? | /data/leleka-e2e/codex-compare/runs/main/VAN/nestng-crm-r2/transcript.md |
| - | VAN | nestng-crm | 3 | 50 (50/0) | yes | exited | 332 | 92765 | 62227 | 574 (9821) | 227.8 | 1630584 | ss. Please run `cd backend && npm run test:e2e` on your machine to confirm it green-lights normally. | /data/leleka-e2e/codex-compare/runs/main/VAN/nestng-crm-r3/transcript.md |
| - | VANL | nestng-crm | 1 | 67 (67/0) | yes | exited | 554 | 107493 | 80788 | 467 (5417) | 201.4 | None | s in a normal environment. `README.md` documents how to run the API, the app and both test commands. | /data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r1/transcript.md |
| - | VANL | nestng-crm | 2 | 41 (41/0) | yes | exited | 346 | 88382 | 53468 | 1175 (5640) | 206.2 | None | s. `README.md` documents how to run both apps, the endpoint table, and the validation/cascade rules. | /data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2/transcript.md |
| - | VANL | nestng-crm | 3 | 78 (78/0) | yes | exited | 486 | 113974 | 66579 | 663 (8301) | 198.7 | None | st:e2e` in `backend/` and `npm start` in `frontend/` on your machine to confirm the listening paths. | /data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r3/transcript.md |
| - | LEL | smoke-mini | 101 | 6 (6/0) | yes | exited | 16 | 15846 | 13381 | 151 (326) | 70.3 | None | xtkit/wrap.py:12` now slices `word[i:i + width]`, so chunks fill whole lines. No test files touched. | /data/leleka-e2e/codex-compare/runs/main/LEL/smoke-mini-r101/transcript.md |
| - | LEL | smoke-mini | 102 | 6 (6/0) | yes | exited | 18 | 15669 | 13386 | 240 (329) | 75.2 | None | whole lines. No test files touched. `python3 -m unittest discover -s tests` → `Ran 18 tests ... OK`. | /data/leleka-e2e/codex-compare/runs/main/LEL/smoke-mini-r102/transcript.md |
| - | LEL | smoke-mini | 103 | 6 (6/0) | yes | exited | 18 | 15704 | 13562 | 159 (457) | 75.4 | None | lines. No test files touched; `python3 -m unittest discover -s tests` reports `Ran 18 tests ... OK`. | /data/leleka-e2e/codex-compare/runs/main/LEL/smoke-mini-r103/transcript.md |
| - | VAN | smoke-mini | 101 | 7 (7/0) | yes | exited | 10 | 15362 | 12812 | 121 (334) | 127.3 | 29341 |  lines. No test files were touched. `python3 -m unittest discover -s tests` → `Ran 18 tests ... OK`. | /data/leleka-e2e/codex-compare/runs/main/VAN/smoke-mini-r101/transcript.md |
| - | VAN | smoke-mini | 102 | 7 (7/0) | yes | exited | 13 | 13878 | 12182 | 218 (369) | 143.8 | 29422 | ', 'g']`, `wrap_text("abcdefghij", 1)` → one char per line, `truncate_words("a b c", 1)` → `"a..."`. | /data/leleka-e2e/codex-compare/runs/main/VAN/smoke-mini-r102/transcript.md |
| - | VAN | smoke-mini | 103 | 5 (5/0) | yes | exited | 10 | 12739 | 11933 | 216 (513) | 139.2 | 27357 |  now uses `words[:limit]`; `textkit/wrap.py:35` now uses `word[i:i + width]`. No test files touched. | /data/leleka-e2e/codex-compare/runs/main/VAN/smoke-mini-r103/transcript.md |
| - | VANL | smoke-mini | 101 | 1 (1/0) | no | exited | 3 | 8924 | 8924 | 5 (5) | 2.2 | None |  | /data/leleka-e2e/codex-compare/runs/main/VANL/smoke-mini-r101/transcript.md |
| - | VANL | smoke-mini | 102 | 1 (1/0) | no | exited | 3 | 8924 | 8924 | 5 (5) | 2.2 | None |  | /data/leleka-e2e/codex-compare/runs/main/VANL/smoke-mini-r102/transcript.md |
| - | VANL | smoke-mini | 103 | 1 (1/0) | no | exited | 3 | 8924 | 8924 | 5 (5) | 2.2 | None |  | /data/leleka-e2e/codex-compare/runs/main/VANL/smoke-mini-r103/transcript.md |
| - | LEL | ttt | 1 | 15 (15/0) | yes | exited | 140 | 35542 | 27279 | 791 (6266) | 163.5 | None | iny `window.ticTacToe` hook is exposed for automated tests; say the word if you'd rather I strip it. | /data/leleka-e2e/codex-compare/runs/main/LEL/ttt-r1/transcript.md |
| - | LEL | ttt | 2 | 22 (22/0) | yes | exited | 227 | 53741 | 37642 | 871 (5930) | 162.1 | None | in the repo dir) rather than `file://`. Want me to keep the test harness in the repo as `check.mjs`? | /data/leleka-e2e/codex-compare/runs/main/LEL/ttt-r2/transcript.md |
| - | LEL | ttt | 3 | 16 (16/0) | yes | exited | 166 | 41477 | 33015 | 896 (10045) | 167.4 | None | ports need `http://`, not `file://`). Want me to add an AI opponent or win-line score tracking next? | /data/leleka-e2e/codex-compare/runs/main/LEL/ttt-r3/transcript.md |
| - | VAN | ttt | 1 | 9 (9/0) | yes | exited | 104 | 34256 | 30481 | 475 (11764) | 226.3 | 360907 |  by the sandbox's network restriction, so open the file directly or serve it yourself to eyeball it. | /data/leleka-e2e/codex-compare/runs/main/VAN/ttt-r1/transcript.md |
| - | VAN | ttt | 2 | 15 (15/0) | yes | exited | 93 | 31695 | 27651 | 620 (7096) | 225.2 | 1802404 | he one check I couldn't perform here — happy to add a Playwright spec if you want CI-grade coverage. | /data/leleka-e2e/codex-compare/runs/main/VAN/ttt-r2/transcript.md |
| - | VAN | ttt | 3 | 14 (14/0) | yes | exited | 100 | 33608 | 24700 | 639 (7704) | 225.5 | 353105 | ` in a browser is the last manual sanity check (a `file://` origin will block the ES module import). | /data/leleka-e2e/codex-compare/runs/main/VAN/ttt-r3/transcript.md |
| - | VANL | ttt | 1 | 15 (15/0) | yes | exited | 146 | 42768 | 36629 | 661 (16487) | 203.3 | None | x.html`. Re-run checks any time with `node verify.mjs` (it regenerates scratch files in `.verify/`). | /data/leleka-e2e/codex-compare/runs/main/VANL/ttt-r1/transcript.md |
| - | VANL | ttt | 2 | 24 (24/0) | yes | exited | 137 | 41670 | 31675 | 666 (9385) | 202.6 | None | e sandbox denies sockets, so a quick manual look in a real browser is the one thing left to eyeball. | /data/leleka-e2e/codex-compare/runs/main/VANL/ttt-r2/transcript.md |
| - | VANL | ttt | 3 | 18 (18/0) | yes | exited | 126 | 38809 | 28585 | 781 (8714) | 200.1 | None | ver` in the directory, open `http://localhost:8000/`, and `node verify.mjs` re-runs the logic suite. | /data/leleka-e2e/codex-compare/runs/main/VANL/ttt-r3/transcript.md |

## Round deltas (lossy minus lossless; A-B rows are computed from the cells above, the matrix set only)

### Lossy minus lossless per engine: V1-V2 (vanilla), V3-V4 (ours)

| task | A | B | n(A) | n(B) | rounds A (mean, sd, min-max) | rounds B (mean, sd, min-max) | A-B rounds | A/B-1 | completed A | completed B | paired A-B by repeat |
|---|---|---|---|---|---|---|---|---|---|---|---|


### Cross deltas: ours minus vanilla (V3-V1 lossy, V4-V2 lossless)

| task | A | B | n(A) | n(B) | rounds A (mean, sd, min-max) | rounds B (mean, sd, min-max) | A-B rounds | A/B-1 | completed A | completed B | paired A-B by repeat |
|---|---|---|---|---|---|---|---|---|---|---|---|


### Run-to-run noise of the round count (same variant, same task, different repeat)

| task | variant | n | rounds | mean | sd | CV |
|---|---|---|---|---|---|---|

## First divergence of lossy and lossless sessions (same task and repeat; first round whose actions differ)

Actions = the model's tool calls (name + arguments) and messages of that round; reasoning text is not compared. Lines refer to each cell's transcript.md.

| task | engine | rep | lossy cell | lossless cell | first differing round | transcript line (lossy / lossless) | lossy action | lossless action |
|---|---|---|---|---|---|---|---|---|

## Determinism check (same variant, same task, repeat i against repeat j; greedy decoding is requested but the adaptive expert tier and the prefix cache state are not bit-exact run to run)

| variant | task | reps | first differing round | rounds A / B | accepted A / B |
|---|---|---|---|---|---|
| LEL | nestng-crm | r1 vs r2 | 2 | 47 / 62 | yes / yes |
| LEL | nestng-crm | r1 vs r3 | 3 | 47 / 53 | yes / yes |
| LEL | nestng-crm | r2 vs r3 | 2 | 62 / 53 | yes / yes |
| LEL | smoke-mini | r101 vs r102 | 3 | 6 / 6 | yes / yes |
| LEL | smoke-mini | r101 vs r103 | 2 | 6 / 6 | yes / yes |
| LEL | smoke-mini | r102 vs r103 | 2 | 6 / 6 | yes / yes |
| LEL | ttt | r1 vs r2 | 1 | 15 / 22 | yes / yes |
| LEL | ttt | r1 vs r3 | 1 | 15 / 16 | yes / yes |
| LEL | ttt | r2 vs r3 | 1 | 22 / 16 | yes / yes |
| VAN | nestng-crm | r1 vs r2 | 1 | 83 / 81 | yes / yes |
| VAN | nestng-crm | r1 vs r3 | 1 | 83 / 50 | yes / yes |
| VAN | nestng-crm | r2 vs r3 | 1 | 81 / 50 | yes / yes |
| VAN | smoke-mini | r101 vs r102 | 1 | 7 / 7 | yes / yes |
| VAN | smoke-mini | r101 vs r103 | 1 | 7 / 5 | yes / yes |
| VAN | smoke-mini | r102 vs r103 | 1 | 7 / 5 | yes / yes |
| VAN | ttt | r1 vs r2 | 1 | 9 / 15 | yes / yes |
| VAN | ttt | r1 vs r3 | 2 | 9 / 14 | yes / yes |
| VAN | ttt | r2 vs r3 | 1 | 15 / 14 | yes / yes |
| VANL | nestng-crm | r1 vs r2 | 2 | 67 / 41 | yes / yes |
| VANL | nestng-crm | r1 vs r3 | 2 | 67 / 78 | yes / yes |
| VANL | nestng-crm | r2 vs r3 | 3 | 41 / 78 | yes / yes |
| VANL | smoke-mini | r101 vs r102 | identical | 1 / 1 | no / no |
| VANL | smoke-mini | r101 vs r103 | identical | 1 / 1 | no / no |
| VANL | smoke-mini | r102 vs r103 | identical | 1 / 1 | no / no |
| VANL | ttt | r1 vs r2 | 2 | 15 / 24 | yes / yes |
| VANL | ttt | r1 vs r3 | 2 | 15 / 18 | yes / yes |
| VANL | ttt | r2 vs r3 | 2 | 24 / 18 | yes / yes |
