# The English draft vocabulary (`draft_vocab_en.bin`): what upstream does, what we ported, how it is gated (claude/draft-vocab)

Date 2026-10-30. Branch `claude/draft-vocab` from `main` (e92513b7, contains speed-train3 83df1cfa). Nothing below was measured on a GPU: the unit tests are CPU-only, the A/B and identity jobs are written
and not yet run (section 5). Item P1 of `docs/upstream-review/decode.md` (branch `claude/upstream-review-decode`).

## 1. What upstream does (Strata pin 41cf05a0; the same files at v0.2.7.1 and v0.2.8)

| Item | Fact |
| --- | --- |
| File format | `draft_vocab*.bin`: little-endian int32 token ids, no header. The draft layer computes its logits over those head rows only (`mtp.cpp`, `gather_rows` of the main head into `dhead_`; `id_to_sub` / `sub_to_id` in `sampler.cu` map between full ids and subset rows). A token outside the subset can never be drafted |
| Shipped files (`data/`, Git blobs of upstream; left out of our tree by `docs/upstream.md`) | `draft_vocab.bin` 425,196 bytes, 106,299 ids (English, code and every CJK token; also copied to `<mtp>/rt/draft_vocab.bin` by `tools/mtp_rt.py`), `draft_vocab_en.bin` 162,100 bytes, 40,525 ids (ascending, a strict subset of the default list, 65,774 rows fewer), `draft_vocab_cyrillic.bin` 235,852 bytes, 58,963 ids, `draft_vocab_fr.bin` 184,844 bytes, 46,211 ids. Built with `tools/draft_vocab.py` (`--base`, `--add han,kana,hangul,cjk_punct,cjk,cyrillic`, `--corpus ... --coverage 0.99`) |
| sha256 | default `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`; **en `369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25`**; cyrillic `25d7fd1670a2e0ec885868d1718d410a3baab03bceeacf0a156cf93ffe4e1ef4`; fr `42b9993629f757c17ad30fc8c242533cb702330f359e85ba729a70d10ef12a81`. Identical at 41cf05a0, v0.2.7.1, v0.2.8 (`git show <tag>:data/<file> \| sha256sum`) |
| Selection | `setup --draft-vocab en\|cyrillic\|fr` copies the file to `rt/draft_vocab.bin` (`setup.py`, `refresh_draft_vocab`); the engine flag `--mtp-draft-vocab FILE` (`generate.cpp:3233`, `Mtp::set_draft_vocab`) reads another file instead of `<mtp>/draft_vocab.bin` |
| Default | **Not on by default.** The default subset (with CJK) stays for Qwen3.8 at 0.2.6, 0.2.7 and 0.2.8. `setup` only prints `--draft-vocab en` as a tip (a card under 14 GB, or 12 GB on Intel) and "does not set it: it measured +3.1% decode on English prompts, and it would cut the Chinese, ..." (`docs/DGX_SPARK_LINUX.md:47`) |
| Claims | release notes 0.2.7: `--mtp-draft-vocab draft_vocab_en.bin` "+2.7 to +3.1% decode for English text"; `DETAILS.md:309`: "~110 MiB less VRAM, English 1-2% faster, CJK gets almost no drafts"; `fr` 141 -> 158 tok/s in French on an RTX 5090 (reporter's number). All upstream numbers, none of ours |
| Related fix | 0.2.7 `#3911`: a penalty for a history token outside the short draft row wrote past the row. Ours is not affected (`coupled_penalize_kernel` maps through `id_to_sub` and skips an id outside the subset; `docs/upstream-review/decode.md` B5) |

## 2. Our status before this change

`crates/cuda-driver/src/original_mtp_rt.rs` read `<rt>/draft_vocab.bin` (int32 ids, silently ignored when absent or malformed in size, ids checked against the vocabulary), `original_mtp_draft_head.rs` gathers the main
head rows and builds the id -> subset-row inverse map, `original_mtp_loader.rs::bind_bytes` sizes the startup reserve from the file's size, and the product passes `--mtp-rt-dir` (`crates/deploy/src/config.rs`,
`run-e2e.sh`). The server asset `models/leleka-gates/assets/data/mtp-rt/draft_vocab.bin` has the digest of upstream's default list. **`draft_vocab_en.bin` is not in our assets**; the vanilla install has all four files
(`~/work/vanilla-strata/control/data/`, the same digests), which is the read-only source for the frozen copy.

Finding for the other gates: the replay-based identity jobs (`speedtrain3-id.sh` and its ancestors) do not set `LELEKA_ORIGINAL_SERVE_RT_DIR`, so their stack takes `OriginalMtpFullOwner::assemble` (no RT directory, no
subset) and drafts over the full 248,320-row head. The product (`--mtp-rt-dir`) drafts over the 106k subset. Those identity results therefore cover the draft path of the full head, not the product's. `draftvocab-id.sh` sets the
directory in every process.

## 3. The port: `LELEKA_DRAFT_VOCAB` (opt-in, experimental)

`crates/cuda-driver/src/original_mtp_draft_vocab.rs`, hooked into the two reads of `original_mtp_rt.rs` (`read_draft_vocab`, `observed_draft_vocab_bytes`).

| Value | Meaning |
| --- | --- |
| unset, empty, `0`, `off`, `default` | `rt/draft_vocab.bin` exactly as before: nothing read, nothing logged |
| `en`, `cyrillic`, `fr` | `draft_vocab_<name>.bin` in the same RT directory as `draft_vocab.bin` |
| anything else | a path |

* A selected file must hash to a recorded upstream digest (a name: its own digest). Another digest, a symlink, a non-file, a size that is not whole int32s, more than 262,144 ids, or an id outside the vocabulary (the
  existing `validate_subset`) is **refused**: the load fails, the engine does not start with another subset.
* A file that does not exist **falls back** to `rt/draft_vocab.bin` and logs `leleka-serve draft-vocab: LELEKA_DRAFT_VOCAB file <path> not found, FALLBACK to rt/draft_vocab.bin`. A harness must treat that line as an
  invalid arm (`draftvocab-ab.sh` does). Reason for fallback rather than refusal on a missing file: the literal request; the digest check is the fail-closed part.
* One line per bind when set: `leleka-serve draft-vocab: LELEKA_DRAFT_VOCAB subset=en ids=40525 sha256=... file=...`.
* The startup reserve (`bind_bytes`) follows the selected file's size, so the VRAM the smaller draft head frees (about 65,774 rows x the head's row bytes, upstream says ~110 MiB) shows as more expert slots under
  `EXPERT_SLOTS=auto`; with a fixed slot count it is just free memory.
* Default behaviour is unchanged: `draft_vocab_follows_the_original_size_filter` and the other CPU tests of the crate pass (422 passed, 77 GPU tests ignored).
* `draft_vocab_en.bin` is upstream data and stays out of Git (`.gitignore` of upstream matches it; AGENTS.md rule). Frozen copy for the jobs: `/data/leleka-e2e/decode/assets/draft_vocab_en.bin`, created by the jobs
  from the vanilla install copy and refused unless its sha256 is the one above.

Tests (`cargo test -p leleka-cuda-driver --features cuda-driver --lib draft_vocab`, WSL; 11 tests): setting parsing, table consistency (digests unique and lowercase hex, file names, counts), default reads and logs
nothing, a missing file falls back (name and path; the reserve probe and reader then see the default file), a wrong digest is refused for a name and for a path (message carries the actual digest; no reserve size is
reported), a matching digest reads the selected ids and the probe sees their size (the digest of another recorded subset does not satisfy a name), malformed/odd/empty/directory/oversized files refused, symlink refused,
subset row -> full id -> subset row round trip and the ids a restricted subset can no longer propose. With `LELEKA_TEST_DRAFT_VOCAB_DIR` pointing at the four upstream files the real-file test also checks the four digests, the
id counts, no duplicates, every id inside 248,320 rows, `en` ascending and inside the default list, and 65,774 rows fewer (passed on the laptop 2026-10-30).

## 4. What is expected, and what can go wrong

* Lossless against verification in principle: the draft only proposes, the verifier checks every token by equality with its own greedy or sampled pick.
* Not bitwise in practice: a different draft changes which windows are accepted and what the rejected suffix of a window holds, so batched kernels may round a verified row differently with different companion rows. Hence a
  q_pair gate with an A/A control and a window-shape control (section 5), not an assumption. The earlier upstream-review note said the same ("rounding class changes").
* Acceptance can only drop for tokens outside the subset (CJK, most Cyrillic) and for English tokens the English subset left out; the A/B reports tokens per round and the accepted-length histogram per arm, so a
  draft-step gain bought with acceptance is visible. Our workload (Rust source of the frozen corpus, English prompts, `--max-output 300`) is the favourable case; a Chinese or Russian session would lose.
* Our draft step costs 1.7 ms against vanilla's 0.9 ms (`draft-tail-5090.md`). How much of that is the draft head GEMV over 106k rows is not measured here; the saving scales with the row count (106k -> 40k) and is
  bounded by that share. For scale: 1 % of a ~15 ms round is 0.15 ms, so upstream's +2.7-3.1 % would be ~0.4-0.45 ms per round (upstream hardware, upstream workload).

## 5. Jobs (written, not run)

Both need a build of this branch (code commit 4232adaf plus the scripts commit): `dt/bin-draftvocab` (leleka-inference, leleka-daemon, leleka-cli, strata-next; `dt/BUILD.md`) and `dt/rt-draftvocab` (leleka-runtime lib test
binary). The jobs create `/data/leleka-e2e/decode/assets/draft_vocab_en.bin` from the vanilla install copy when it is missing and refuse a digest other than `369151522...fb25`.

* `scripts/e2e/decode/draftvocab-ab.sh`: paired 5-turn ~245k, seed off, frozen corpus, product budget 32,819,404,800, same binary in all arms, counterbalanced order `base en | en base | base en`. Arms `dv-base-noseed`,
  `dv-en-noseed` (EXPERT_SLOTS=auto, product effect), `dv-en-eqslots-noseed` (the base arm's slot count, isolates the draft step and acceptance). `LELEKA_SPEC_STATS=1` gives tokens per round, accepted/offered and the
  accepted-length histogram per request. Validity rejects an en arm without `subset=en ids=40525`, any FALLBACK, a base arm that logged a draft-vocab line, fewer than 5 spec-stats lines, a failed turn, a short
  corpus, turn-5 PLE >= 5 ms. About 13 min an arm, 6 arms, about 80 min (+13 per `eqslots` arm).
* `scripts/e2e/decode/draftvocab-id.sh`: teacher-forced replay of `night5-long-256k`, fixed 8000 slots, `LELEKA_SPEC=4`, `LELEKA_ORIGINAL_SERVE_RT_DIR` set in every process, one test binary. Processes: `idBase`, `idEn`
  (two arms each: the A/A floor and the pair), optional `idSpec3` (`WITH_CONTROL=1`: a window-shape change without any weight change, the yardstick for what a different mix of windows does to the rounding class).
  `q_pair` compares every forced row whose context is common (identical top-16 rows or d_top1 and argmax flips); `q_tail_gate` gives p99 / max / flip rate against the recorded tail. Pass: 0 argmax flips; identical rows,
  or differences no larger than the control's; any flip is a finding. About 8 GPU-min a process, 2 (3) processes, about 20 (30) min.

Not covered: sampled (non-greedy) quality, non-English sessions, the laptop 3080, the Windows path, and any end-to-end agent task completion with the English subset (the tool-call integrity gate of the charter
applies before this goes into a profile; it stays opt-in until then).
