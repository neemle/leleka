# Reference laptop record: Windows, Core Ultra 7 265U, Intel AI Boost NPU (STRA-107)

**Record ID:** `RHW-WIN-265U-NPU`. **Revision:** 1. **Captured:** 2026-10-07, each command with its own UTC time.

## Scope

This page records one Windows laptop: Intel Core Ultra 7 265U with the Intel AI Boost NPU, running Windows 11
Enterprise (the machine-readable OS identity is EditionID, build and revision, see C08). It is the machine STRA-42
calls "the reference laptop". It is NOT the RTX 3080 16 GB laptop that STRA-42 lists as future qualification
hardware; that machine needs its own record with its own ID.

The record holds IDENTITY facts (stable until something is updated), STATE-AT-CAPTURE facts (volatile, never a
property of the laptop), constraints, the provenance of every fact, a drift rule and benchmark pre-conditions
written as requirements on STRA-111. It is documentation only: it makes no NPU capability claim (TOPS, operators,
data types, context limits belong to STRA-109), contains no performance number, and changed no machine setting.

Every fact is either OBSERVED, by the catalogue command named beside it, run in a standard, non-elevated process;
or UNVERIFIED, with the reason. Nothing is inferred. Commands are locale independent: setting GUIDs, CIM classes
and ISO-8601 UTC. The OS UI language is fr-FR (see Constraints).

## Citing and revising this record

- Cite it as `RHW-WIN-265U-NPU r1` (record ID plus revision). The ID is stable for this machine.
- The revision is an integer. It increases whenever a fact value, a constraint or a rule changes. A re-capture
  after drift is a new revision; editorial edits (wording, wrapping) keep the revision.
- A benchmark run that cites this record must also carry the drift capture defined in the
  [Drift rule](#drift-rule).
- Machine-readable data is the single `json` block under [Machine-readable record](#machine-readable-record). The
  human sections and the block state the same values; a mismatch between them is a defect in the record.

## Identity facts

Identity facts hold until an update changes them. `(D)` marks the drift subset. Command IDs are in the
[Command catalogue](#command-catalogue) with the exact command and the capture time of each.

| Fact | Value | Cmd |
| --- | --- | --- |
| CPU model | Intel(R) Core(TM) Ultra 7 265U | C02 |
| Cores / logical processors | 12 / 14 | C02 |
| System manufacturer / model | Dell Inc. / Dell Pro 16 PC16250 | C09 |
| RAM visible to the OS | 33,777,467,392 bytes | C03 |
| RAM modules populated | 1 | C03 |
| Module capacity | 34,359,738,368 bytes (32 GiB) | C03 |
| Module form factor | code 12, documented as SODIMM | C03 |
| Memory type | SMBIOS code 34; the type name is UNVERIFIED | C03 |
| Configured memory speed | 5600 as read (unit UNVERIFIED) | C03 |
| NPU product name | Intel(R) AI Boost | C04 |
| NPU hardware ID (subsystem part omitted) | `PCI\VEN_8086&DEV_7D1D&REV_05` | C04 |
| NPU driver version (D) | 32.0.100.4778 | C04 |
| NPU driver date | 2026-04-28 | C04 |
| iGPU name | Intel(R) Graphics | C07 |
| iGPU driver version (D) | 32.0.101.8860 | C07 |
| iGPU driver date | 2026-06-25 | C07 |
| OS edition (EditionID) | Enterprise | C08 |
| OS display version | 24H2 | C08 |
| OS build (D) | 26100 | C08 |
| OS revision, UBR (D) | 9448 | C08 |
| OS architecture | AMD64 (the Rust name is x86_64) | C08 |
| BIOS version (D) | 1.17.0 | C09 |
| BIOS release date | 2026-07-07 | C09 |
| Embedded controller version | 1.20 | C09 |
| Storage | SSD, NVMe, 512,110,190,592 bytes | C10 |

NPU user-mode files in the driver package (C05, file versions as read). This is presence and version only, not
runtime enumeration; whether any runtime sees the NPU or can place work on it is STRA-109.

| File | Version |
| --- | --- |
| npu_blob_parser.dll | 32.0.100.4778 |
| npu_d3d12_umd.dll | 32.0.100.4778 |
| npu_level_zero_umd.dll | 32.0.100.4778 |
| openvino_intel_npu_compiler.dll | 32.0.0427.175754 |
| openvino_intel_npu_compiler_loader.dll | 32.0.0427.175748 |
| tbb12.dll | 2021.13.1 |
| tbbmalloc.dll | 2021.13.1 |
| ze_loader.dll | 1.26.3 |
| ze_tracing_layer.dll | 1.26.3 |
| ze_validation_layer.dll | 1.26.3 |

OS-provided runtime files present in System32 (C06, presence and file version only):

| File | Version |
| --- | --- |
| directml.dll | 1.15.5+250417-0100.1.os-germanium.7c460ce |
| onnxruntime.dll | 1.17.260613-0100.1.os-germanium.4acc1d4 |
| ze_loader.dll | 1.28.2 |

## State at capture

These facts describe the moment of capture, not the laptop. The time is the UTC time the command printed.

| Fact | Value | Cmd | UTC |
| --- | --- | --- | --- |
| Available RAM, counter AvailableMBytes of Win32_PerfFormattedData_PerfOS_Memory | 826 | C13 | 2026-10-07T13:31:32Z |
| Committed bytes / commit limit | 41,871,675,392 / 43,441,143,808 | C13 | 2026-10-07T13:31:32Z |
| Free physical / total visible (KiB) | 816,108 / 32,985,808 | C13 | 2026-10-07T13:31:32Z |
| Power source | AC online; not charging, not discharging | C14 | 2026-10-07T13:31:34Z |
| Battery status code / charge percent | 2 / 100 | C14 | 2026-10-07T13:31:34Z |
| NPU device status | OK | C04 | 2026-10-07T13:30:02Z |
| Active power plan GUID (D) | 381b4222-f694-41f0-9685-ff5bb260df2e | C11 | 2026-10-07T13:30:42Z |
| Plan alias printed by powercfg | SCHEME_BALANCED | C11 | 2026-10-07T13:30:42Z |
| Power mode (overlay) (D) | UNVERIFIED, see [Unverified facts](#unverified-facts) | C12 | 2026-10-07T13:31:00Z |
| Processes / processor queue length | 397 / 0 | C17 | 2026-10-07T13:31:42Z |

Available RAM was low at capture, and the Docker/WSL virtual machine holds a large share of memory (below). It is
state: it was recorded, not changed. The two available-memory counters differ; this record names AvailableMBytes
as the one to compare.

Configured power values (C11, 2026-10-07T13:30:42Z), read by setting GUID with `powercfg /qh`, as numbers.
Seconds for the three timeouts and percent for energy performance preference are the units powercfg printed.

| Setting | Setting GUID | AC | DC |
| --- | --- | --- | --- |
| Minimum processor state | 893dee8e-2bef-41e0-89c6-b55d0929964c | 5 | 5 |
| Maximum processor state | bc5038f7-23e0-4960-96da-33abaf5935ec | 100 | 100 |
| Performance boost mode (index) | be337238-0d82-4146-a960-4f3749d470c7 | 2 | 2 |
| Energy performance preference | 36687f9e-e3a5-4dbf-b1dc-15eb381c6863 | 25 | 50 |
| System cooling policy (index) | 94d3a615-a899-4ac5-ae2b-e4d8f634367f | 1 | 0 |
| Sleep timeout, seconds | 29f6c1db-86da-48c5-9fdb-f2b67b1f44da | 0 | 180 |
| Hibernate timeout, seconds | 9d7815a6-7ee4-497e-8888-515a05f02364 | 0 | 2147483647 |
| Display timeout, seconds | 3c0bc021-c8a8-4e07-a973-6b14cbcb2b7e | 600 | 180 |

All processor settings are under subgroup 54533251-82be-4824-96c1-47b60b740d00, the sleep and hibernate
timeouts under 238c9fa8-0aad-41ed-83f4-97be242c8f20 and the display timeout under
7516b95f-f776-4464-8c53-06167f40cc99. The machine was on AC and was not unplugged, so on-battery behaviour was
not observed; the DC column is configured values only. The text labels powercfg prints on this machine are French
and are not used; for the cooling policy its two labels translate to passive (index 0) and active (index 1).

Graphics memory as reported by the OS (C20, 2026-10-07T13:32:10Z to 13:33:57Z, values as printed, unit "MB").
These are OS budgets for the display adapter, not a property of the NPU:

| Item | Value |
| --- | --- |
| Display adapter entries listed by the tool | 3 (the values below are from the first entry) |
| Dedicated memory | 128 MB |
| Shared memory | 18361 MB |
| Display memory | 18489 MB |
| Driver model | WDDM 3.2 |

The same tool lists a separate compute-adapter entry for the NPU. Its OS-reported figures are dedicated adapter
memory 0 MB, dedicated system memory 0 MB and shared system memory 18361 MB (as printed). They are recorded as
OS-reported adapter figures only: what they bound for the NPU is UNVERIFIED, and they are not the NPU memory
budget, which stays UNVERIFIED.

Thermal state is recorded as a protocol plus observations (see "Thermal protocol"). Observations from C15, one
per second, in the machine-readable block:

| UTC | Performance % | Of max frequency % | MHz | Utility % |
| --- | --- | --- | --- | --- |
| 2026-10-07T13:31:35Z | 120 | 100 | 1623 | 67 |
| 2026-10-07T13:31:36Z | 117 | 100 | 1623 | 77 |
| 2026-10-07T13:31:38Z | 112 | 99 | 1610 | 88 |
| 2026-10-07T13:31:39Z | 125 | 100 | 1562 | 63 |
| 2026-10-07T13:31:40Z | 112 | 100 | 1623 | 72 |

CPU temperature is UNVERIFIED: C16 (2026-10-07T13:31:41Z) found zero instances of the thermal-zone performance
class and the ACPI thermal class answered NotSupported.

Docker/WSL state (C18, 2026-10-07T13:31:42Z): one vmmemWSL process with a working set of 12,591,239,168 bytes; WSL
package version 2.6.1.0; Docker Desktop running; Docker server 29.8.0 whose virtual machine reports 14 CPUs and
16,482,242,560 bytes of memory; no WSL configuration file present in the user profile.

## Constraints

- Elevation was not used. Every command ran in a standard, non-elevated process (C01 prints `admin_role=False`)
  in Windows PowerShell 5.1.26100.9444, FullLanguage mode. A fact that needs elevation is UNVERIFIED and listed
  below.
- Driver-update policy, as observed (C19, 2026-10-07T13:31:47Z): ExcludeWUDriversInQualityUpdate is 1,
  DriverUpdateEnrolled is 0 and SetPolicyDrivenUpdateSourceForDriverUpdates is 0. The semantics of these values
  and who changes drivers on this machine are UNVERIFIED; driver and OS versions can still change over time,
  which is why the [drift rule](#drift-rule) exists.
- NPU user-mode components: presence and file versions only (C05, C06). Runtime visibility is STRA-109.
- OS UI language is fr-FR (C01). Setting names, plan names and dates are printed in French and in local date
  order, so the catalogue never parses labels: it uses GUIDs, hex tokens, CIM classes, EditionID plus build plus
  revision (not ProductName or Caption), no Get-Counter English paths, and ISO-8601 dates through the invariant
  culture. The comments on STRA-107 record the failures seen with the label-based forms.
- Docker/WSL memory use: the virtual machine holds the memory shown above; at capture 826 (AvailableMBytes) of the
  31.46 GiB visible to the OS was available. With no WSL configuration file, the default memory cap applies and
  its value is UNVERIFIED on this host.
- Only one memory module is populated; the memory channel configuration is UNVERIFIED.
- Driver-update policy values are present on this Enterprise laptop (C19), semantics UNVERIFIED. Nothing was
  installed and no setting, driver, plan or power mode was changed to make this record.

## Thermal protocol

Temperature is not readable here, so thermal state is described by a protocol that a benchmark applies and
records, using only built-in counters:

1. Before a run, let the machine idle for a soak period with no benchmark workload, and record the Docker/WSL
   state (C18) and the load (C17).
2. During the soak, and again immediately before and after each run, record C15: percent of maximum frequency,
   processor performance and utility, and frequency in MHz.
3. Alternate the paired arms' order to reduce thermal drift (execution order, step 3 of the
   [cross-platform application plan](../cross-platform-application.md)), and mark a run contaminated when
   third-party load is noisy.
4. Report temperature as UNVERIFIED unless a later revision of this record documents a method that is read-only,
   non-elevated and uses no added tool.

The soak length, sampling interval and any acceptance thresholds are STRA-111's, not fixed here.

## Unverified facts

| Fact | Status | Reason code |
| --- | --- | --- |
| NPU generation | UNVERIFIED | no-source |
| NPU memory budget (a limit) | UNVERIFIED | no-limit-readable |
| CPU temperature | UNVERIFIED | needs-elevation-or-tool |
| Power mode (overlay) | UNVERIFIED | no-documented-read |
| Memory channel configuration | UNVERIFIED | not-read |
| Memory type name for SMBIOS code 34 | UNVERIFIED | mapping-not-read |
| Configured memory speed unit | UNVERIFIED | doc-says-MHz |
| Driver-update policy semantics | UNVERIFIED | doc-not-read |
| Meaning of power values 0 and 2147483647 | UNVERIFIED | doc-not-read |
| On-battery behaviour | UNVERIFIED | not-observed |
| OS graphics budget semantics and unit | UNVERIFIED | doc-not-read |
| WSL default memory cap | UNVERIFIED | doc-not-read |
| CPU microcode version | UNVERIFIED | not-queried |

Reasons:

- no-source: no command output in this record and no cited vendor document names an NPU generation.
- no-limit-readable: no documented or readable limit for the NPU was found; the OS-reported adapter figures above
  are not a limit.
- needs-elevation-or-tool: C16 found no thermal-zone instances and the ACPI class answered NotSupported. Other
  routes (elevated queries, added sensor tools) are not permitted for this item and were not tried.
- no-documented-read: C12 shows no overlay value in the registry and `powercfg /?` lists no overlay command. A
  native programming interface would be needed, which this capture does not use. The reference value is
  therefore not recorded and the mode is operator-attested in each run record (see [Drift rule](#drift-rule)).
- not-read: no command run here reports channel mode; one populated module (C03) does not establish it.
- mapping-not-read: the Microsoft page for Win32_PhysicalMemory documents SMBIOSMemoryType as the raw SMBIOS value
  and lists no name for code 34; the SMBIOS code table was not read in this work.
- doc-says-MHz: the Microsoft page documents ConfiguredClockSpeed in MHz; the value 5600 is recorded as read.
- doc-not-read: the Microsoft policy documentation, the powercfg value definitions, the dxdiag field definitions
  and the WSL documentation were not read for this record.
- not-observed: the machine was not unplugged.
- not-queried: no command in the catalogue reads it.

## Drift rule

Identity can change under the update policy above, so every benchmark run re-captures the drift subset and
compares it with this record. The frozen drift-subset field names are:

`os_build`, `os_ubr`, `npu_driver_version`, `igpu_driver_version`, `bios_version`, `power_plan_guid`,
`power_mode`.

| Field | Reference value (r1) | How a run re-captures it |
| --- | --- | --- |
| os_build | 26100 | C08, CurrentBuildNumber |
| os_ubr | 9448 | C08, UBR |
| npu_driver_version | 32.0.100.4778 | C04, driver_version |
| igpu_driver_version | 32.0.101.8860 | C07, DriverVersion |
| bios_version | 1.17.0 | C09, SMBIOSBIOSVersion |
| power_plan_guid | 381b4222-f694-41f0-9685-ff5bb260df2e | C11, plan_guid |
| power_mode | none (UNVERIFIED) | operator-attested |

Each run record states the field name, the value it captured and the comparison result, one of `match`,
`mismatch`, `attested-match`, `attested-mismatch` or `not-comparable`:

- A mismatch in any field makes this record stale for that run. The run must cite the values it actually
  captured, and this record needs a new revision (a full re-capture with the catalogue) before it is cited as the
  reference again.
- `power_mode` has no documented read-only command, so a run record carries the mode as the operator-attested
  value shown by the OS settings, labelled `operator_attested`, with the attester and the UTC time. It never
  passes the comparison silently: while the reference value is none, as in revision 1, its result is
  `not-comparable`, and the run's overall drift result is `incomplete`, not `pass`.
- The overall drift result is `pass` only when every field is `match` or `attested-match`. Any `mismatch` or
  `attested-mismatch` makes it `stale`. Otherwise it is `incomplete`.
- A later revision can record an operator-attested reference power mode; it is labelled as attested, not read.

Shape of the run-record fields (an example of the shape, not data):

```text
reference_record:  { record_id, revision }
drift_capture:     { os_build, os_ubr, npu_driver_version, igpu_driver_version,
                     bios_version, power_plan_guid, power_mode }
power_mode_attestation: { method: operator_attested, attester, captured_utc }
drift_result:      { <each field>: match | mismatch | attested-match | attested-mismatch | not-comparable,
                     overall: pass | stale | incomplete }
```

## Benchmark pre-conditions (requirements on STRA-111)

These are conditions STRA-111 must record and verify in its run records. The policy values (thresholds, durations,
the power mode to use, the required Docker/WSL state) are STRA-111's and the user's, not fixed here.

1. Cite this record by ID and revision and attach the drift capture and comparison from "Drift rule".
2. Record the power source (C14) before and after each run, and state that on-battery behaviour was not observed
   on this reference.
3. Record the power plan GUID and the configured values (C11), keep them equal across the arms of a pair, and
   record the operator-attested power mode.
4. Record available RAM (C13, AvailableMBytes) before and after each run and apply a threshold derived from the
   model footprint.
5. Record the Docker/WSL state (C18) before each run and keep it equal across the arms of a pair.
6. Record processor load (C15, C17) before each run and mark runs with noisy third-party load contaminated.
7. Apply the thermal protocol above: soak, counter samples at the start and end of each run, alternating arm
   order.
8. Run every capture command non-elevated with the same locale-independent forms, and give each fact a UTC time.
9. Never cite this record for a run on other hardware, including the RTX 3080 laptop.

## Machine-readable record

One block, `schema_version` 1. Names follow [`hardware.rs`](../../desktop-core/src/hardware.rs) where the
concepts overlap: `schema_version`, `os`, `architecture`, `cpu_name`, `logical_cpus`, `memory.total_bytes` and
`accelerators[]` with `id`, `name`, `vendor`, `memory_kind`, `memory`, `driver` and `source`. Here `os` is
`windows`, the accelerator IDs are `igpu0` and `npu0`, and `vendor` is the vendor named in the product name.

Two differences are deliberate. Available RAM is the raw counter `available_mbytes`, because hardware.rs reads
another source and no unit conversion is asserted. `memory_kind` is `unknown` because no catalogue command
states a kind; the OS-reported figures sit in separate, labelled objects.

`commands` maps each command ID to its capture UTC; `source` maps a fact to its command ID; `unverified` maps a
fact to a reason code from the table above. A `null` value is UNVERIFIED or not applicable, never a guess.

```json
{
  "schema_version": 1,
  "record_id": "RHW-WIN-265U-NPU",
  "revision": 1,
  "capture_date": "2026-10-07",
  "private_capture_sha256": "b47e8fb516801daf33a2c1d6ee6b2fb35bdfb19c036f33b8a1090643ae7f757a",
  "identity": {
    "os": "windows",
    "architecture": "x86_64",
    "cpu_name": "Intel(R) Core(TM) Ultra 7 265U",
    "cpu_cores": 12,
    "logical_cpus": 14,
    "system_manufacturer": "Dell Inc.",
    "system_model": "Dell Pro 16 PC16250",
    "memory": {
      "total_bytes": 33777467392,
      "modules_populated": 1,
      "module_bytes": 34359738368,
      "form_factor_code": 12,
      "smbios_type_code": 34,
      "type_name": null,
      "configured_clock_speed": 5600
    },
    "accelerators": [
      {
        "id": "igpu0",
        "name": "Intel(R) Graphics",
        "vendor": "Intel",
        "memory_kind": "unknown",
        "memory": { "total_bytes": null, "available_bytes": null },
        "driver": "32.0.101.8860",
        "driver_date": "2026-06-25",
        "source": "C07"
      },
      {
        "id": "npu0",
        "name": "Intel(R) AI Boost",
        "vendor": "Intel",
        "memory_kind": "unknown",
        "memory": { "total_bytes": null, "available_bytes": null },
        "driver": "32.0.100.4778",
        "driver_date": "2026-04-28",
        "hardware_id": "PCI\\VEN_8086&DEV_7D1D&REV_05",
        "generation": null,
        "source": "C04"
      }
    ],
    "npu_user_mode_files": {
      "npu_blob_parser.dll": "32.0.100.4778",
      "npu_d3d12_umd.dll": "32.0.100.4778",
      "npu_level_zero_umd.dll": "32.0.100.4778",
      "openvino_intel_npu_compiler.dll": "32.0.0427.175754",
      "openvino_intel_npu_compiler_loader.dll": "32.0.0427.175748",
      "tbb12.dll": "2021.13.1",
      "tbbmalloc.dll": "2021.13.1",
      "ze_loader.dll": "1.26.3",
      "ze_tracing_layer.dll": "1.26.3",
      "ze_validation_layer.dll": "1.26.3"
    },
    "os_runtimes_present": {
      "directml.dll": "1.15.5+250417-0100.1.os-germanium.7c460ce",
      "onnxruntime.dll": "1.17.260613-0100.1.os-germanium.4acc1d4",
      "ze_loader.dll": "1.28.2"
    },
    "os_edition_id": "Enterprise",
    "os_display_version": "24H2",
    "os_build": "26100",
    "os_ubr": 9448,
    "bios_version": "1.17.0",
    "bios_date": "2026-07-07",
    "ec_version": "1.20",
    "storage": { "media_type": "SSD", "bus_type": "NVMe", "size_bytes": 512110190592 }
  },
  "state_at_capture": {
    "memory": {
      "available_mbytes": 826,
      "committed_bytes": 41871675392,
      "commit_limit_bytes": 43441143808,
      "free_physical_kib": 816108,
      "total_visible_kib": 32985808
    },
    "power": {
      "plan_guid": "381b4222-f694-41f0-9685-ff5bb260df2e",
      "plan_alias": "SCHEME_BALANCED",
      "power_mode": null,
      "ac_online": true,
      "charging": false,
      "discharging": false,
      "battery_status_code": 2,
      "battery_percent": 100,
      "settings": {
        "min_processor_state": { "guid": "893dee8e-2bef-41e0-89c6-b55d0929964c", "ac": 5, "dc": 5 },
        "max_processor_state": { "guid": "bc5038f7-23e0-4960-96da-33abaf5935ec", "ac": 100, "dc": 100 },
        "perf_boost_mode": { "guid": "be337238-0d82-4146-a960-4f3749d470c7", "ac": 2, "dc": 2 },
        "energy_perf_preference": { "guid": "36687f9e-e3a5-4dbf-b1dc-15eb381c6863", "ac": 25, "dc": 50 },
        "system_cooling_policy": { "guid": "94d3a615-a899-4ac5-ae2b-e4d8f634367f", "ac": 1, "dc": 0 },
        "sleep_timeout_s": { "guid": "29f6c1db-86da-48c5-9fdb-f2b67b1f44da", "ac": 0, "dc": 180 },
        "hibernate_timeout_s": { "guid": "9d7815a6-7ee4-497e-8888-515a05f02364", "ac": 0, "dc": 2147483647 },
        "display_timeout_s": { "guid": "3c0bc021-c8a8-4e07-a973-6b14cbcb2b7e", "ac": 600, "dc": 180 }
      }
    },
    "graphics_memory_os_report": {
      "scope": "OS-reported budget for the display adapter, not the NPU's",
      "display_adapter_entries": 3,
      "dedicated_mb": 128,
      "shared_mb": 18361,
      "display_mb": 18489,
      "unit": "MB as printed by the tool",
      "driver_model": "WDDM 3.2"
    },
    "npu_adapter_os_report": {
      "scope": "OS-reported adapter figures, semantics UNVERIFIED, not a documented limit",
      "dedicated_adapter_mb": 0,
      "dedicated_system_mb": 0,
      "shared_system_mb": 18361
    },
    "thermal": {
      "cpu_temperature": null,
      "thermal_zone_instances": 0,
      "acpi_thermal": "NotSupported",
      "cpu_frequency_samples": [
        { "utc": "2026-10-07T13:31:35Z", "perf": 120, "max_pct": 100, "mhz": 1623, "util": 67 },
        { "utc": "2026-10-07T13:31:36Z", "perf": 117, "max_pct": 100, "mhz": 1623, "util": 77 },
        { "utc": "2026-10-07T13:31:38Z", "perf": 112, "max_pct": 99, "mhz": 1610, "util": 88 },
        { "utc": "2026-10-07T13:31:39Z", "perf": 125, "max_pct": 100, "mhz": 1562, "util": 63 },
        { "utc": "2026-10-07T13:31:40Z", "perf": 112, "max_pct": 100, "mhz": 1623, "util": 72 }
      ]
    },
    "load": { "processes": 397, "processor_queue_length": 0 },
    "virtualization": {
      "vmmem_wsl_working_set_bytes": 12591239168,
      "wsl_package_version": "2.6.1.0",
      "docker_desktop_running": true,
      "docker_server_version": "29.8.0",
      "docker_vm_cpus": 14,
      "docker_vm_memory_bytes": 16482242560,
      "wslconfig_present": false
    },
    "npu_device_status": "OK"
  },
  "constraints": {
    "elevation_used": false,
    "ui_culture": "fr-FR",
    "powershell": "5.1.26100.9444",
    "driver_update_policy": {
      "ExcludeWUDriversInQualityUpdate": 1,
      "DriverUpdateEnrolled": 0,
      "SetPolicyDrivenUpdateSourceForDriverUpdates": 0,
      "semantics": "UNVERIFIED"
    }
  },
  "drift_subset": {
    "os_build": "26100",
    "os_ubr": 9448,
    "npu_driver_version": "32.0.100.4778",
    "igpu_driver_version": "32.0.101.8860",
    "bios_version": "1.17.0",
    "power_plan_guid": "381b4222-f694-41f0-9685-ff5bb260df2e",
    "power_mode": null
  },
  "drift_method": {
    "os_build": "C08",
    "os_ubr": "C08",
    "npu_driver_version": "C04",
    "igpu_driver_version": "C07",
    "bios_version": "C09",
    "power_plan_guid": "C11",
    "power_mode": "operator_attested"
  },
  "commands": {
    "C01": "2026-10-07T13:30:01Z",
    "C02": "2026-10-07T13:30:02Z",
    "C03": "2026-10-07T13:30:02Z",
    "C04": "2026-10-07T13:30:02Z",
    "C05": "2026-10-07T13:30:08Z",
    "C06": "2026-10-07T13:30:09Z",
    "C07": "2026-10-07T13:30:09Z",
    "C08": "2026-10-07T13:30:09Z",
    "C09": "2026-10-07T13:30:09Z",
    "C10": "2026-10-07T13:30:09Z",
    "C11": "2026-10-07T13:30:42Z",
    "C12": "2026-10-07T13:31:00Z",
    "C13": "2026-10-07T13:31:32Z",
    "C14": "2026-10-07T13:31:34Z",
    "C15": "2026-10-07T13:31:35Z",
    "C16": "2026-10-07T13:31:41Z",
    "C17": "2026-10-07T13:31:42Z",
    "C18": "2026-10-07T13:31:42Z",
    "C19": "2026-10-07T13:31:47Z",
    "C20": "2026-10-07T13:32:10Z"
  },
  "source": {
    "identity.cpu_name": "C02",
    "identity.cpu_cores": "C02",
    "identity.logical_cpus": "C02",
    "identity.system_model": "C09",
    "identity.memory": "C03",
    "identity.accelerators.igpu0": "C07",
    "identity.accelerators.npu0": "C04",
    "identity.npu_user_mode_files": "C05",
    "identity.os_runtimes_present": "C06",
    "identity.os_edition_id": "C08",
    "identity.os_build": "C08",
    "identity.os_ubr": "C08",
    "identity.bios_version": "C09",
    "identity.ec_version": "C09",
    "identity.storage": "C10",
    "state_at_capture.memory": "C13",
    "state_at_capture.power.settings": "C11",
    "state_at_capture.power.power_mode": "C12",
    "state_at_capture.power.ac_online": "C14",
    "state_at_capture.graphics_memory_os_report": "C20",
    "state_at_capture.npu_adapter_os_report": "C20",
    "state_at_capture.thermal.cpu_frequency_samples": "C15",
    "state_at_capture.thermal.cpu_temperature": "C16",
    "state_at_capture.load": "C17",
    "state_at_capture.virtualization": "C18",
    "constraints.driver_update_policy": "C19"
  },
  "unverified": {
    "identity.accelerators.npu0.generation": "no-source",
    "identity.accelerators.npu0.memory": "no-limit-readable",
    "state_at_capture.thermal.cpu_temperature": "needs-elevation-or-tool",
    "state_at_capture.power.power_mode": "no-documented-read",
    "identity.memory.channel_configuration": "not-read",
    "identity.memory.type_name": "mapping-not-read",
    "identity.memory.configured_clock_speed": "doc-says-MHz",
    "constraints.driver_update_policy.semantics": "doc-not-read"
  }
}
```

## Command catalogue

Run the prelude P0 once in a non-elevated Windows PowerShell 5.1 session, then any block. Each block is
self-contained apart from P0, prints its own UTC time (C15 prints one per sample) and only the safe fields of
each class: no names of the machine, domain or user, no serial numbers or machine identifiers, no network
addresses. The capture times below are from the run whose values appear on this page; each block ran as pasted
here. C20 needs `$dir`, a directory for the raw tool output outside Git (kept private, not recorded here).

### P0 prelude

```powershell
$ci = [Globalization.CultureInfo]::InvariantCulture
$now = { [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ss', $ci) + 'Z' }
```

### C01 session context (2026-10-07T13:30:01Z)

```powershell
$p = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
'utc=' + (& $now)
'admin_role=' + $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
'powershell=' + $PSVersionTable.PSVersion + ' mode=' + $ExecutionContext.SessionState.LanguageMode
'ui_culture=' + [Globalization.CultureInfo]::CurrentUICulture.Name
```

### C02 processor (2026-10-07T13:30:02Z)

```powershell
'utc=' + (& $now)
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors | Format-List
```

### C03 memory modules and total (2026-10-07T13:30:02Z)

```powershell
'utc=' + (& $now)
Get-CimInstance Win32_PhysicalMemory |
  Select-Object Capacity, SMBIOSMemoryType, FormFactor, ConfiguredClockSpeed | Format-List
'total_physical_bytes=' + (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
```

### C04 NPU device, driver and hardware ID (2026-10-07T13:30:02Z)

```powershell
'utc=' + (& $now)
$d = @(Get-PnpDevice -Class ComputeAccelerator)
'device_count=' + $d.Count
$d | Select-Object FriendlyName, Status, Class | Format-List
$k = 'DEVPKEY_Device_DriverVersion', 'DEVPKEY_Device_DriverDate', 'DEVPKEY_Device_HardwareIds'
$v = Get-PnpDeviceProperty -InstanceId $d[0].InstanceId -KeyName $k
'driver_version=' + ($v | Where-Object KeyName -like '*DriverVersion').Data
$dd = ($v | Where-Object KeyName -like '*DriverDate').Data
'driver_date=' + $dd.ToUniversalTime().ToString('yyyy-MM-dd', $ci)
$h = ($v | Where-Object KeyName -like '*HardwareIds').Data
'hardware_id=' + ($h[0] -replace 'SUBSYS_[0-9A-F]{8}&', '')
```

### C05 NPU user-mode files in the driver package (2026-10-07T13:30:08Z)

```powershell
'utc=' + (& $now)
$root = Join-Path $env:windir 'System32\DriverStore\FileRepository'
$pk = @(Get-ChildItem $root -Directory -Filter 'npu.inf_amd64_*')
'package_dirs=' + $pk.Count
Get-ChildItem $pk[0].FullName -File -Filter *.dll |
  Select-Object Name, @{n='FileVersion'; e={$_.VersionInfo.FileVersion}} | Format-Table -AutoSize
```

### C06 OS-provided runtime files, presence only (2026-10-07T13:30:09Z)

```powershell
'utc=' + (& $now)
foreach ($n in 'directml.dll', 'onnxruntime.dll', 'ze_loader.dll') {
  $f = Join-Path $env:windir "System32\$n"
  if (Test-Path $f) { "$n " + (Get-Item $f).VersionInfo.FileVersion } else { "$n absent" } }
```

### C07 integrated graphics (2026-10-07T13:30:09Z)

```powershell
'utc=' + (& $now)
$g = @(Get-CimInstance Win32_VideoController)
'video_controller_count=' + $g.Count
$g | Select-Object Name, DriverVersion,
  @{n='DriverDate'; e={$_.DriverDate.ToUniversalTime().ToString('yyyy-MM-dd', $ci)}} | Format-List
```

### C08 OS edition, build and revision (2026-10-07T13:30:09Z)

```powershell
'utc=' + (& $now)
$k = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
"EditionID=$($k.EditionID) DisplayVersion=$($k.DisplayVersion)"
"CurrentBuildNumber=$($k.CurrentBuildNumber) UBR=$($k.UBR)"
'architecture=' + $env:PROCESSOR_ARCHITECTURE
```

### C09 BIOS, embedded controller and system model (2026-10-07T13:30:09Z)

```powershell
'utc=' + (& $now)
Get-CimInstance Win32_BIOS | Select-Object SMBIOSBIOSVersion, EmbeddedControllerMajorVersion,
  EmbeddedControllerMinorVersion, Manufacturer,
  @{n='ReleaseDate'; e={$_.ReleaseDate.ToUniversalTime().ToString('yyyy-MM-dd', $ci)}} | Format-List
$s = Get-CimInstance Win32_ComputerSystem
"system_manufacturer=$($s.Manufacturer) system_model=$($s.Model)"
```

### C10 storage (2026-10-07T13:30:09Z)

```powershell
'utc=' + (& $now)
Get-PhysicalDisk | Select-Object MediaType, BusType, Size | Format-List
```

### C11 active power plan and configured values by setting GUID (2026-10-07T13:30:42Z)

The plan GUID is extracted by pattern. `/qh` is used because `/q` hides three of these settings. The last two hex
tokens of each setting are the AC and DC values, in that order, in every language.

```powershell
'utc=' + (& $now)
$rx = '[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}'
$plan = [regex]::Match((powercfg /getactivescheme | Out-String), $rx, 'IgnoreCase').Value
'plan_guid=' + $plan
'plan_alias=' + [regex]::Match((powercfg /qh $plan | Out-String), 'SCHEME_[A-Z_]+').Value
$items = @(
  'min_processor_state 54533251-82be-4824-96c1-47b60b740d00 893dee8e-2bef-41e0-89c6-b55d0929964c',
  'max_processor_state 54533251-82be-4824-96c1-47b60b740d00 bc5038f7-23e0-4960-96da-33abaf5935ec',
  'perf_boost_mode 54533251-82be-4824-96c1-47b60b740d00 be337238-0d82-4146-a960-4f3749d470c7',
  'energy_perf_preference 54533251-82be-4824-96c1-47b60b740d00 36687f9e-e3a5-4dbf-b1dc-15eb381c6863',
  'system_cooling_policy 54533251-82be-4824-96c1-47b60b740d00 94d3a615-a899-4ac5-ae2b-e4d8f634367f',
  'sleep_timeout_s 238c9fa8-0aad-41ed-83f4-97be242c8f20 29f6c1db-86da-48c5-9fdb-f2b67b1f44da',
  'hibernate_timeout_s 238c9fa8-0aad-41ed-83f4-97be242c8f20 9d7815a6-7ee4-497e-8888-515a05f02364',
  'display_timeout_s 7516b95f-f776-4464-8c53-06167f40cc99 3c0bc021-c8a8-4e07-a973-6b14cbcb2b7e')
foreach ($i in $items) {
  $n, $sub, $set = $i -split ' '
  $hex = [regex]::Matches((powercfg /qh $plan $sub $set | Out-String), '0x[0-9a-fA-F]{8}') | ForEach-Object Value
  '{0} {1} ac={2} dc={3}' -f $n, $set, [Convert]::ToInt64($hex[-2], 16), [Convert]::ToInt64($hex[-1], 16)
}
```

### C12 power mode (overlay) probe (2026-10-07T13:31:00Z)

Expected result in revision 1: both values absent and no overlay command in the documented list, so the mode is
not readable by a documented non-elevated command.

```powershell
'utc=' + (& $now)
$k = Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes'
'overlay_ac_value_present=' + ($k.PSObject.Properties.Name -contains 'ActiveOverlayAcPowerScheme')
'overlay_dc_value_present=' + ($k.PSObject.Properties.Name -contains 'ActiveOverlayDcPowerScheme')
'powercfg_help_mentions_overlay=' + ((powercfg /? | Out-String) -match '(?i)overlay')
```

### C13 available RAM and commit (2026-10-07T13:31:32Z)

```powershell
'utc=' + (& $now)
$m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
"AvailableMBytes=$($m.AvailableMBytes) CommittedBytes=$($m.CommittedBytes) CommitLimit=$($m.CommitLimit)"
$o = Get-CimInstance Win32_OperatingSystem
"FreePhysicalMemory_KiB=$($o.FreePhysicalMemory) TotalVisibleMemorySize_KiB=$($o.TotalVisibleMemorySize)"
```

### C14 power source (2026-10-07T13:31:34Z)

```powershell
'utc=' + (& $now)
Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus | Select-Object PowerOnline, Charging, Discharging
Get-CimInstance Win32_Battery | Select-Object BatteryStatus, EstimatedChargeRemaining | Format-List
```

### C15 processor frequency and utility samples (2026-10-07T13:31:35Z to 13:31:40Z)

```powershell
1..5 | ForEach-Object {
  $c = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation -Filter "Name='_Total'"
  '{0} perf={1} pct_max_freq={2} freq_mhz={3} utility={4}' -f (& $now), $c.PercentProcessorPerformance,
    $c.PercentofMaximumFrequency, $c.ProcessorFrequency, $c.PercentProcessorUtility
  Start-Sleep -Seconds 1 }
```

### C16 temperature probes (2026-10-07T13:31:41Z)

```powershell
'utc=' + (& $now)
'thermal_zone_instances=' + @(Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation).Count
try { Get-CimInstance -Namespace root\wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction Stop | Out-Null
  'acpi_thermal=readable' } catch { 'acpi_thermal=' + $_.Exception.NativeErrorCode }
```

### C17 background load (2026-10-07T13:31:42Z)

```powershell
'utc=' + (& $now)
Get-CimInstance Win32_PerfFormattedData_PerfOS_System | Select-Object Processes, ProcessorQueueLength | Format-List
'process_count=' + @(Get-Process).Count
```

### C18 Docker and WSL state (2026-10-07T13:31:42Z)

```powershell
'utc=' + (& $now)
$w = @(Get-Process -Name vmmemWSL -ErrorAction SilentlyContinue)
'vmmemWSL_count=' + $w.Count + ' working_set_bytes=' + ($w | Measure-Object WorkingSet64 -Sum).Sum
'wsl_package_version=' + (Get-AppxPackage -Name MicrosoftCorporationII.WindowsSubsystemForLinux).Version
'docker_desktop_processes=' + @(Get-Process -Name 'Docker Desktop' -ErrorAction SilentlyContinue).Count
docker info --format 'server={{.ServerVersion}} ncpu={{.NCPU}} mem_bytes={{.MemTotal}}'
'wslconfig_present=' + (Test-Path (Join-Path $env:USERPROFILE '.wslconfig'))
```

### C19 driver-update policy values (2026-10-07T13:31:47Z)

```powershell
'utc=' + (& $now)
$a = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\PolicyManager\current\device\Update'
$b = Get-ItemProperty 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate'
'ExcludeWUDriversInQualityUpdate=' + $a.ExcludeWUDriversInQualityUpdate
'DriverUpdateEnrolled=' + $a.DriverUpdateEnrolled
'SetPolicyDrivenUpdateSourceForDriverUpdates=' + $b.SetPolicyDrivenUpdateSourceForDriverUpdates
```

### C20 graphics memory as reported by the OS (2026-10-07T13:32:10Z to 13:33:57Z)

This runs the Windows graphics diagnostic tool as the current user (about two minutes) and writes its raw XML under
`$dir`. The raw file stays private and never enters this record; only the printed fields are recorded.

```powershell
$f = Join-Path $dir 'dxdiag.xml'
'utc_start=' + (& $now)
Start-Process -FilePath dxdiag -ArgumentList '/x', $f -Wait
'utc_end=' + (& $now)
$x = New-Object System.Xml.XmlDocument
$x.Load($f)
$g = @($x.DxDiag.DisplayDevices.DisplayDevice)
'display_device_entries=' + $g.Count
'igpu_dedicated=' + $g[0].DedicatedMemory + ' shared=' + $g[0].SharedMemory + ' display=' + $g[0].DisplayMemory
'igpu_driver_model=' + ($g[0].DriverModel -replace '\s', ' ')
$m = $x.DxDiag.MCDMDevices.MCDMAdapter
'npu_adapter_dedicated=' + $m.DedicatedAdapterMemory + ' dedicated_system=' + $m.DedicatedSystemMemory +
  ' shared_system=' + $m.SharedSystemMemory
```

## Exclusions, private capture and review

The committed record contains nothing from these categories, named generically on purpose: machine, domain and
tenant names; account names and profile paths; serial numbers, asset tags, hardware-profile and machine
identifiers and the processor identifier; network hardware addresses, network addresses and wireless network
names; trusted-platform-module and certificate data; update-server and proxy addresses; names and settings of
security or management software; operating-system security-feature state; privilege detail beyond "standard, not
elevated"; the employer's name; and the raw output of the graphics diagnostic tool. Exact model names and BIOS
and driver versions are included by decision (STRA-107, default decisions).

A private full capture exists outside Git, in an ignored local folder. It holds the raw output of each catalogue
block, the reference values used for the exclusion review, and a digest of the raw graphics diagnostic file kept
beside it. Its path and contents are not recorded here. Its digest, SHA-256 over that single file, is:

`private_capture_sha256: b47e8fb516801daf33a2c1d6ee6b2fb35bdfb19c036f33b8a1090643ae7f757a`

Anyone with access to the machine can check it with `Get-FileHash -Algorithm SHA256` on the private file; a
different digest means the private file was changed after this revision.

Pre-commit exclusion review, 2026-10-07, before the revision-1 commit: this file was searched, case-insensitively
and by whole word, for every sensitive value held in the private capture, and for fixed term lists per category.
Counts of matches, one row per category:

| Category | Matches |
| --- | --- |
| Machine, domain and tenant names | 0 |
| Account names and profile paths | 0 |
| Serial numbers, asset tags, machine and hardware-profile identifiers, processor identifier | 0 |
| Network hardware addresses, network addresses, wireless network names | 0 |
| Trusted-platform-module and certificate data | 0 |
| Update-server and proxy addresses | 0 |
| Names and settings of security or management software | 0 |
| Operating-system security-feature state | 0 |
| Privilege detail beyond "standard, not elevated" | 0 |
| Employer's name | 0 |
| Raw output of the graphics diagnostic tool (printed fields only, no markup dump) | 0 |
| Agent, model or assistant names | 0 |

The only privilege wording in this file is the role test in C01, which reports a result of False and states
nothing about the account. Unlisted GUID-shaped strings: none (every GUID in this file is a power plan, subgroup or
setting GUID from C11). The two strings shaped like an IPv4 address are the WSL package version, not addresses.

## Verification status

The values above were captured once (2026-10-07). The author re-ran seven blocks (C02, C04, C05, C07, C08, C09,
C11) in a second pass and compared them with the first with zero differences; state facts were not compared because
they are volatile. Independent reproduction of each documented command by a different role is pending.

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 1 | 2026-10-07 | First record: identity, state at capture, constraints, drift rule, pre-conditions |
