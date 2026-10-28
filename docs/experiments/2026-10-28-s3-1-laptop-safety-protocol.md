# S3.1 Laptop safety protocol, owner-precondition checklist and thresholds schema (STRA-256)

Date: 2026-10-28. Leaf STRA-256 of STRA-245. Branch `claude/stra-256`, based on `claude/merge-opt` at `2457d81`.
Machine: any (this page is read, nothing on it is executed on the laptop). This leaf observes nothing and measures nothing.

Files of this leaf (the only four paths it adds):

- this page;
- `docs/experiments/2026-10-28-s3-1-laptop-thresholds.schema.json`, the SCHEMA of the thresholds file (the measured values come from S3.7, STRA-292 validates the S3.7 file against this schema);
- `docs/experiments/2026-10-28-s3-1-laptop-thresholds.bootstrap.json`, a START-UP instance of that schema;
- `docs/experiments/2026-10-28-s3-1-check_bootstrap.py`, a stdlib-only (Python 3.9) checker.

Consumers: STRA-291 (watchdog), STRA-292 (validates the S3.7 thresholds file with `check_bootstrap.py --validate`), STRA-319 (`state.ps1`, the read-only reader), STRA-254.

Sources read for this page: the scripts `scripts/laptop/monitor.sh` and `scripts/laptop/lap_run.sh` (guard), `scripts/dev/laptop-turbo.ps1` (owner setter), `docs/laptop-vs-vanilla.md` sections 1, 11 and 13, and the standing conventions SC3 and SC10 of STRA-245.

## 1. Owner preconditions

The laptop has had two BSODs (0x19C WIN32K_POWER_WATCHDOG_TIMEOUT, 2026-10-16 and 2026-10-23) under the OEM 30 W profile. Every precondition below is performed by the OWNER. No agent step sets any of them. An agent only READS and records.

If a precondition is not met the agent stops without changing anything and records 'owner precondition not met'. An agent never changes a power, display, lock or sleep setting.

### 1.1 The setter, cited as owner-run only

`scripts/dev/laptop-turbo.ps1` is the OWNER-RUN SETTER, started by the owner, never by an agent: `powershell -ExecutionPolicy Bypass -File scripts\dev\laptop-turbo.ps1`. It is NOT a reader. What it does:

- `powercfg /setactive <Turbo scheme guid>` (owner-run, inside laptop-turbo.ps1);
- `powercfg /change standby-timeout-ac 0`, `hibernate-timeout-ac 0` and `monitor-timeout-ac 0` (owner-run, inside laptop-turbo.ps1);
- `powercfg /setacvalueindex <Turbo guid> SUB_VIDEO VIDEOCONLOCK 0` (owner-run, inside laptop-turbo.ps1);
- it prints only the active scheme and one `nvidia-smi` line (name, `enforced.power.limit`, `power.max_limit`, SM clock, pstate). It does not print the sleep, hibernate or display timeouts and does not read the lock / sign-in requirement.

Armoury Crate sets the GPU power limit (its performance mode); a script cannot. The script leaves the sign-in requirement to Settings.

### 1.2 Checklist

READ is the read-only command an agent runs through STRA-319 (`state.ps1`), or 'owner attestation only' where no read-only command exists. The agent records the output and compares it with EXPECTED VALUE.

| # | Precondition (owner-run) | READ (agent, read-only) | EXPECTED VALUE |
| --- | --- | --- | --- |
| P1 | OEM Turbo scheme active | `powercfg /getactivescheme` | scheme name `Turbo` (note its GUID for P3, P4) |
| P2 | GPU power mode (Armoury Crate Turbo / Manual) | `nvidia-smi --query-gpu=enforced.power.limit,pstate --format=csv,noheader` | `enforced.power.limit` at or above 100 W (last seen 138.94 W after an owner run of the script; the state since then is unknown) and pstate not P5 at idle. That Turbo is selected in Armoury Crate beyond the limit it produces: owner attestation only |
| P3 | Charger connected | `Get-CimInstance Win32_Battery \| Select-Object BatteryStatus` | `BatteryStatus` 2 (on AC); no Win32_Battery instance: owner attestation only |
| P4 | Sleep and hibernate timeouts off on AC | `powercfg /q <scheme-guid> SUB_SLEEP` (settings STANDBYIDLE, HIBERNATEIDLE) | Current AC Power Setting Index `0x00000000` for both |
| P5 | Display-off timeouts off on AC | `powercfg /q <scheme-guid> SUB_VIDEO` (settings VIDEOIDLE, VIDEOCONLOCK) | Current AC Power Setting Index `0x00000000` for both |
| P6 | Lock / sign-in requirement | owner attestation only | Settings > Accounts > Sign-in options > 'require sign-in' = Never |
| P7 | Screen unlocked, session logged in | owner attestation only | unlocked at the start of every laptop GPU job and not locked by the owner during it |
| P8 | Owner has acknowledged the BSOD history and the exposure budget of section 6 | owner attestation only (recorded by the orchestrator) | acknowledgement naming the larger figure of section 6 |

Notes:

- The setter's commands appear in this page only in section 1.1, each labelled owner-run; no agent step sets any of them.
- P2 reads `enforced.power.limit`, not `power.limit` (section 4).
- A read that fails, is empty or is N/A is 'precondition not met' (fail closed), not 'assume fine'.
- The laptop state is unknown today (owner, 2026-10-28: 'До ноута я не підходив ще'); no laptop GPU job starts until the owner has run the setter and the orchestrator has recorded the P1-P8 reads.

## 2. Stop and resume rules (SC3)

Each rule is marked `field` (a field of the thresholds schema, checked by `check_bootstrap.py`) or `numeric` (an exact numeric sentence, checked by text). `python docs/experiments/2026-10-28-s3-1-check_bootstrap.py --rules` prints one line per rule.

| id | marker | schema field | rule (exact sentence) |
| --- | --- | --- | --- |
| R01 | numeric | `retry.max_reruns_per_arm_slot` | At most one re-run per arm slot. |
| R02 | numeric | `retry.consecutive_invalid_pairs_end_block` | Two consecutive invalid pairs end the block. |
| R03 | field | `cooldown.between_arms_s` | Cool-down 120 s between arms. |
| R04 | field | `cooldown.after_abort_s` | Cool-down 600 s after any abort. |
| R05 | field | `halt.on_events` | The first BSOD, unexpected reboot or STALL stops all laptop GPU work. |
| R06 | field | `resume.requires_orchestrator_recorded_owner_inspection` | Nothing resumes until the orchestrator records that the owner inspected the machine. |
| R07 | field | `resume.source` | Resume is from the pair ledger. |
| R08 | field | `resume.interrupted_pair_invalid` | A pair interrupted by a crash is invalid. |
| R09 | field | `lock.one_gpu_job_at_a_time` | One laptop GPU job at a time (lock file). |
| R10 | field | `preconditions.on_unmet` | If a precondition is not met the agent stops without changing anything and records 'owner precondition not met'. |
| R11 | numeric | `under_load.stall_gap_s` | A gap of more than 10 s between two samples is a STALL and aborts the run. |
| R12 | numeric | `run.cap_minutes` | Under BOOTSTRAP a run is capped at 15 minutes. |

R01-R10 are SC3 verbatim in substance; R11 is the monitor.sh stall rule SC3 refers to; R12 is the BOOTSTRAP cap of section 5. The native-Windows watchdog (S3.8, STRA-291) is mandatory for every laptop GPU job; its thresholds come from S3.7.

## 3. The thresholds file schema

`docs/experiments/2026-10-28-s3-1-laptop-thresholds.schema.json`. The numeric constraints are FLOORS: a file may be stricter than the scripts, never looser (a floor removed or lowered makes the file invalid; `--self-test` proves it with 16 mutations).

IDLE-PREFLIGHT conditions are separated from UNDER-LOAD conditions, because P5 means different things in each: at idle P5 refuses the run; under load P5 together with a low memory clock and a throttle reason is the OEM-profile signature that aborts it (monitor.sh does not abort a plain P5 with reason 0x1 'idle' while the model is being loaded into VRAM, a clock ramp seen in T1_short).

| block | field | floor | taken from | action |
| --- | --- | --- | --- | --- |
| `idle_preflight` | `limit_min_w` | >= 100 W | lap_run.sh `l+0 >= 100` | refuse |
| `idle_preflight` | `sw_power_cap_active_refuses`, `sw_thermal_slowdown_active_refuses` | true | lap_run.sh: SW Power Cap / SW Thermal Slowdown `: Active` at idle | refuse |
| `idle_preflight` | `p5_refuses` | true | lap_run.sh: performance state P5 at idle | refuse |
| `under_load` | `power_limit_floor_w` | limit < 100 W | monitor.sh `l+0 < 100` | kill, abort file |
| `under_load` | `temperature_ceiling_c` | > 90 C | monitor.sh `-gt 90` | kill, abort file |
| `under_load` | `stall_gap_s` | > 10 s | monitor.sh `now - prev ... -gt 10` | kill, STALL, all GPU work stops |
| `under_load.oem_profile` | `pstate`, `memory_clock_mhz_below`, `throttle_reason_bits` | P5, memory clock < 2000 MHz, throttle mask 0x4 (SW power cap) and 0x20 (SW thermal slowdown) = 0x24 | monitor.sh `= P5 ... -lt 2000 ... & 0x24` | kill, abort file |
| `run` | `timeout_source` | `caller_parameter` | lap_run.sh `RUN_TIMEOUT:-900` is replaced: a 900 s default would kill a ~1,300 s arm | timeout set by the caller |
| `cooldown` | `between_arms_s` | >= 120 s | lap_run.sh `COOLDOWN:-120` | wait |
| `cooldown` | `after_abort_s` | >= 600 s | SC3 | wait |
| `lock` | `method`, `path` | `mkdir` (or an exclusive create of the same name on native Windows), `$HOME/LAPTOP_GPU.lock` | lap_run.sh `mkdir "$HOME/LAPTOP_GPU.lock"` | one laptop GPU job at a time |
| `sampling` | `confirm_samples` | >= 1, default 1 | monitor.sh triggers on the first sample; S3.7 may raise it | - |
| `sampling` | `nvidia_smi_timeout_s` | 1..5 | F12: a call that exceeds 5 s counts as a missing sample | fail closed |
| `sampling` | `stall_check_off_sampler_thread` | true | F12: a hung nvidia-smi cannot hide a stall | - |
| `unreadable` | `preflight`, `run` | `REFUSE`, `ABORT` | section 4 | fail closed |
| `validity_band` | `limit_floor_w`, `arms_mean_limit_within_w`, `spread_within_arm_w` | 100 W, <= 10 W, <= 20 W | E2 stable-limit band (BA round 2 D7) | pair validity, section 7 |
| `records` | `must_carry`, `countable_under_bootstrap` | `thresholds_source`, `thresholds_sha256`; false | F12 | section 5 |

`python docs/experiments/2026-10-28-s3-1-check_bootstrap.py --criteria` prints one row per criterion and greps each number in `scripts/laptop/monitor.sh` or `scripts/laptop/lap_run.sh`, with the line, so a reviewer can diff them.

## 4. Divergence from the scripts

`monitor.sh` queries `power.limit` (`--query-gpu=...,power.limit,...`) and `lap_run.sh` preflight parses 'Current Power Limit' of `nvidia-smi -q`. On the laptop GPU `power.limit` is N/A (commit 96484f0: only `enforced.power.limit` works; `laptop-turbo.ps1` reads it for that reason). The consequences on the target machine:

- `monitor.sh`: the reading is empty, `${lim:-0}` becomes 0, and the test `l > 0 && l < 100` is false, so its 'limit below 100 W' check can NEVER fire. `docs/laptop-vs-vanilla.md` section 13 records a drop from 110-126 W to 51 W (P3) that the guard did not catch.
- `lap_run.sh`: the reading is empty, so the preflight REFUSES every run (`REFUSED: power limit ?`).

A thresholds file that copied 'exactly the monitor.sh floors' would copy a check that is dead on the target. Therefore:

- the schema field `power_limit_source` is `enforced.power.limit` (the only allowed value, default); the value 100 W is kept on that source;
- an N/A, empty or non-numeric reading FAILS CLOSED, in preflight (the run is refused) and during the run (the run is aborted): `unreadable.preflight` = `REFUSE`, `unreadable.run` = `ABORT`;
- the two scripts are not edited by this leaf (SC10: they are PORTED by S3.8, not reused silently and not dropped); the port must read `power_limit_source`.

## 5. The BOOTSTRAP instance (F12)

`docs/experiments/2026-10-28-s3-1-laptop-thresholds.bootstrap.json` reproduces every criterion of section 3 on the enforced limit. It breaks the deadlock between the watchdog (STRA-291), which needs thresholds, and S3.7, which measures them with the watchdog. It is START-UP ONLY:

- Under BOOTSTRAP a run is capped at 15 minutes (`run.cap_minutes` = 15).
- Every record carries `thresholds_source` and the sha256 of the thresholds file (`records.must_carry`).
- The validator (STRA-246) rejects a countable pair recorded under BOOTSTRAP (`records.countable_under_bootstrap` is false).
- Basis of the 100 W floor: the recorded good run at 110.0-126.6 W (`docs/laptop-vs-vanilla.md` section 11, `g2-vanilla-noskip`) and the bad event at 51 W (section 13).
- `confirm_samples` is 1 (monitor.sh's immediate trigger); the per-call `nvidia-smi` timeout is 5 s and counts as a missing sample; the stall is checked off the sampler's thread.

`python docs/experiments/2026-10-28-s3-1-check_bootstrap.py --bootstrap-fields` prints these START-UP fields.

## 6. Exposure budget

From the arm times of `docs/laptop-vs-vanilla.md` (ours 1,226 s run A and 1,281 s run A3, mean about 1,253 s; vanilla default 1,341 s; vanilla with the skip off 1,416.6 s, sections 1, 4, 10 and 11) one 3-arm block is 4,010 s, plus three 120 s cool-downs.

- The 30-pair series: 30 x (4,010 + 3 x 120) s = 36.4 h wall and 33.4 GPU-hours (30 x 4,010 s). With re-runs about 45-49 h wall.
- Diagnostics and sweeps: about 10 GPU-hours.
- PLUS about 21.7 GPU-hours for every alternative that does not exit as SLOWER and for every FIXED end-to-end component (30 pairs x 2 arms x 1,300 s; BA comment dabfd08e).

The owner's acknowledgement (OR4, precondition P8) must name the larger figure: 33.4 + 10 GPU-hours for the series and diagnostics, plus 21.7 GPU-hours per such alternative or fixed component.

These are planning figures from the cited arm times, not measurements of this leaf.

## 7. Validity band of E2

The 'stable limit' of E2 is a schema block `validity_band`, applied to the power-limit sample series after a run (validity, not safety; abort is section 3): the limit stays at or above 100 W, the means of the limits of the arms of a pair are within 10 W, and the spread within one arm is at most 20 W (BA round 2 D7). The recorded good run (110.0-126.6 W, spread 16.6 W) is inside the band. `--bootstrap-fields` prints `band=100/10/20`.

## 8. Checks

Run from the repository root, Python 3.9, no packages:

| command | expected |
| --- | --- |
| `python docs/experiments/2026-10-28-s3-1-check_bootstrap.py` | exit 0, `bootstrap valid against schema` |
| `... --validate <thresholds file>` | exit 0 when the file validates (STRA-292) |
| `... --rules` | exit 0, one line per rule of section 2 |
| `... --criteria` | exit 0, one row per criterion of section 3 with the script line |
| `... --self-test` | exit 0, every mutated bootstrap rejected |
| `... --bootstrap-fields` | exit 0, `thresholds_source=BOOTSTRAP run_cap_minutes=15 confirm_samples=1 nvidia_smi_timeout_s=5 band=100/10/20` |

## 9. Not verified here

- Nothing was run on the laptop; no `nvidia-smi`, `powercfg` or Win32_Battery read was made. The commands of section 1.2 are the ones the leaf prescribes; their exact output format on the laptop is checked by STRA-319.
- The scripts' behaviour on N/A is derived from reading them and from commit 96484f0, not from a run.
- The arm times of section 6 are those of the cited documents; the 1,300 s per arm and the 21.7 GPU-hours are the planning figures of STRA-245.
