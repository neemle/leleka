# laptop-pair.ps1 - paired, interleaved ours-vs-vanilla series on the RTX 3080 laptop (native Windows), guarded.
# Plan, preconditions and owner actions: docs/experiments/laptop-pair-3080.md. Windows PowerShell 5.1, stdlib only.
#
# Every GPU arm runs as   guard.ps1 (lock, STOP file, crash check, Job Object containment, post-abort check, cool-down)
#                           -> watchdog.ps1 (idle preflight, 1 Hz nvidia-smi: P5 + power cap / thermal slowdown, enforced limit < 100 W,
#                                            temperature > 85 C, sample gap > 10 s = STALL, the caller's timeout)
#                                -> laptop-pair.ps1 -Action Arm (engine start, client, engine stop; its own 30 s progress line and the
#                                   log-stall rule: engine log and client stream silent while the GPU sits at >= 95 % -> STALL)
# It never changes a power, display, lock, sleep, execution-policy or registry setting; the owner sets Turbo / AC / timeouts.
#
# ACTIONS (all from the repository root or anywhere; paths default to the MAIN checkout C:\Users\pavel\work\leleka):
#   -Action Install  freeze the inputs once: tools, ours binaries (-OursBinSrc, default dist\bin of the tree this script is in),
#                    corpus (git archive of crates/ at -CorpusCommit), prompt files -> <Root>\inputs, read-only, MANIFEST.sha256.
#                    No GPU. Then from the frozen copy:
#   -Action Vanilla  record the vanilla launcher once (-VanillaStrata <path>): sha256 and `--version` -> <Root>\vanilla-identity.txt
#                    (read-only); vanilla arms refuse a launcher whose digest differs.
#   -Action Prepare  ours: `leleka up --native --mode none` + `leleka verify --native` (installs into <Root>\ours-install, state in
#                    <Root>\ours-state, hashes the shards and the archive once; CPU and disk, no GPU).
#   -Action Check    read-only preconditions (Turbo scheme, AC, enforced limit >= 100 W, not P5 / no power cap at idle, AC sleep /
#                    display timeouts 0, no WSL / Docker / build / leleka / strata process, no STOP file, no lock, manifest, assets,
#                    ports) + watchdog -PreflightOnly. Exit 0 = ready.
#   -Action SelfTest no GPU, no nvidia-smi: tests the log-stall rule and the samples.tsv reader on synthetic data.
#   -Action Smoke    Check, then ONE guarded ours arm: 8k prompt, request 1 only, 64 output tokens, timeout 420 s (about 5 min),
#                    then prints the guard checklist. -SmokeArm v2 smokes vanilla instead.
#   -Action Series   Check, then for each size in -Sizes and each block in -Blocks the three arms in that block's permutation
#                    (1: ours v1 v2, 2: v2 v1 ours, 3: v1 v2 ours, 4: ours v2 v1, 5: v2 ours v1, 6: v1 ours v2), each arm guarded,
#                    pre/post machine state recorded, ledger.tsv, then laptop-pair-analyze.py.
#   -Action Arm      internal: the watchdog's child.
#
# Arms: ours = current main, shipped lossless defaults, `leleka up --native --foreground --preset workstation` (log-only trace
#       LELEKA_BRINGUP_TRACE=1); v1 = vanilla Strata shipped defaults (route tail skip ON, prefill CPU share ON); v2 = vanilla with
#       STRATA_ROUTE_TAIL_SKIP=0 STRATA_PREFILL_CPU_SHARE=0. Vanilla: STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1 (log lines).
#       Both at a 256k context ceiling (ours: the workstation default 262144; vanilla --context 256k --kv int8).
# Workload per arm (laptop-pair-client.py): request 1 = about N tokens of frozen source text (cold prefill, decode at depth N),
#       request 2 = request 1 + a 2k-token delta (prefix reuse, decode at depth N+2k); temperature 0, 300 output tokens each.
#
# Exit codes: 0 done; 2 usage; 3 inputs missing / manifest mismatch; 4 owner precondition not met; 5 STOP file present;
#             6 the series ended early (STALL / crash / abort / two consecutive invalid arms); 7 STALL (Arm); 8 internal error.
[CmdletBinding()]
param(
    [ValidateSet('Install', 'Vanilla', 'Prepare', 'Check', 'SelfTest', 'Smoke', 'Series', 'Arm')][string]$Action = 'Check',
    [string]$Root,
    [string]$Assets,
    [string]$CublasDir,
    [string]$VanillaStrata,
    [string]$OursBinSrc,
    [string]$CorpusCommit = 'HEAD',
    [string]$Python,
    [string]$Sizes = '8192',
    [string]$Blocks = '1 2',
    [string]$SeriesName,
    [string]$ThresholdsFile,
    [int]$MaxOutput = 300,
    [string]$SmokeArm = 'ours',
    [double]$LogStallSeconds = 300,
    [double]$LogStallPrefillSeconds = 720,
    [double]$SettleTempC = 55,
    [double]$SettleMaxSeconds = 300,
    [string]$RequiredScheme = 'Turbo',
    # internal (-Action Arm): one JSON file written by the series loop (no nested quoting through guard -> watchdog -> arm)
    [string]$ArmParams
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$Inv = [Globalization.CultureInfo]::InvariantCulture
$Utf8 = New-Object Text.UTF8Encoding $false
$ArmKind = ''; $Size = 0; $ArmDir = ''; $GuardRoot = ''; $WdRoot = ''; $R1Only = $false; $ArmBudgetSeconds = 0.0
if ($Action -eq 'Arm') {
    $ap = [IO.File]::ReadAllText($ArmParams) | ConvertFrom-Json
    $ArmKind = [string]$ap.kind; $Size = [int]$ap.size; $ArmDir = [string]$ap.arm_dir; $GuardRoot = [string]$ap.guard_root; $WdRoot = [string]$ap.wd_root
    $R1Only = [bool]$ap.r1_only; $MaxOutput = [int]$ap.max_output; $ArmBudgetSeconds = [double]$ap.budget_s
    $Root = [string]$ap.root; $Assets = [string]$ap.assets; $CublasDir = [string]$ap.cublas_dir; $Python = [string]$ap.python; $VanillaStrata = [string]$ap.vanilla
    $LogStallSeconds = [double]$ap.log_stall_s; $LogStallPrefillSeconds = [double]$ap.log_stall_prefill_s
}

# ------------------------------------------------------------------------------------------------ paths
function Get-MainCheckout {
    $d = $PSScriptRoot
    $marker = '\.git\wt\'
    $i = $d.IndexOf($marker, [StringComparison]::OrdinalIgnoreCase)
    if ($i -ge 0) { return $d.Substring(0, $i) }
    $m2 = $d.IndexOf('\artifacts\laptop-pair\', [StringComparison]::OrdinalIgnoreCase)
    if ($m2 -ge 0) { return $d.Substring(0, $m2) }
    while ($d) {
        if (Test-Path -LiteralPath (Join-Path $d '.git')) { return $d }
        $p = Split-Path -Parent $d
        if ($p -eq $d) { break }
        $d = $p
    }
    throw 'cannot find the main checkout'
}
function Get-SourceTree {
    # the tree this script was started from (a worktree or the main checkout); for the frozen copy: the main checkout
    $d = $PSScriptRoot
    while ($d) {
        if (Test-Path -LiteralPath (Join-Path $d '.git')) { return $d }
        $p = Split-Path -Parent $d
        if ($p -eq $d) { break }
        $d = $p
    }
    return (Get-MainCheckout)
}
$Main = Get-MainCheckout
if (-not $Root) { $Root = Join-Path $Main 'artifacts\laptop-pair' }
if (-not $Assets) { $Assets = Join-Path $Main 'models\leleka-gates\assets' }
if (-not $CublasDir) { $CublasDir = Join-Path $Main 'models\cublas\bin' }
$Artifacts = Join-Path $Main 'artifacts'
$Inputs = Join-Path $Root 'inputs'
$Tools = Join-Path $Inputs 'tools'
$OursBin = Join-Path $Inputs 'bin-ours'
$Prompts = Join-Path $Inputs 'prompts'
$OursPrefix = Join-Path $Root 'ours-install'
$OursState = Join-Path $Root 'ours-state'
$StopFile = Join-Path $Artifacts 'runs\STOP'
$LockFile = Join-Path $Artifacts 'locks\LAPTOP_GPU.lock'
if (-not $ThresholdsFile) { $ThresholdsFile = Join-Path $Tools 'laptop-pair-3080.thresholds.json' }
if (-not $Python) { $c = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1; if ($c) { $Python = $c.Source } }
$VanillaFile = Join-Path $Root 'vanilla-identity.txt'

$OursPort = 8081
$VanillaPort = 8090
$ShardNames = @('Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf', 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf')
$ShardBytes = @(54817524224, 28800138432)
# per-arm watchdog timeout (s): the BOOTSTRAP thresholds cap an arm at 900 s; 131072 / 229376 need an S3.7 thresholds file
$TimeoutBySize = @{ 8192 = 480; 32768 = 660; 65536 = 840; 98304 = 900; 131072 = 1500; 229376 = 2700 }

function Say([string]$m) { Write-Host ('laptop-pair ' + [DateTime]::Now.ToString('HH:mm:ss') + ' ' + $m) }
function Write-Text([string]$Path, [string]$Text) { [IO.File]::WriteAllText($Path, $Text, $Utf8) }
function Add-Text([string]$Path, [string]$Text) { [IO.File]::AppendAllText($Path, $Text, $Utf8) }
function Get-Sha([string]$Path) { return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant() }
function Q([string]$s) { if ($s -match '[\s"]') { return '"' + ($s -replace '"', '\"') + '"' } return $s }
function PsExe { return (Get-Command powershell.exe -CommandType Application).Source }

# ------------------------------------------------------------------------------------------------ manifest
function Test-Manifest {
    $m = Join-Path $Inputs 'MANIFEST.sha256'
    if (-not (Test-Path -LiteralPath $m)) { return @('no ' + $m + ' (run -Action Install first)') }
    $bad = New-Object System.Collections.ArrayList
    foreach ($line in [IO.File]::ReadAllLines($m)) {
        if ($line.Trim().Length -eq 0) { continue }
        $h = $line.Substring(0, 64); $rel = $line.Substring(66)
        $p = Join-Path $Inputs $rel
        if (-not (Test-Path -LiteralPath $p)) { [void]$bad.Add('missing input ' + $rel); continue }
        if ((Get-Sha $p) -ne $h) { [void]$bad.Add('digest differs: ' + $rel) }
    }
    return @($bad)
}

# ------------------------------------------------------------------------------------------------ Install / Prepare
function Invoke-Install {
    if (Test-Path -LiteralPath $Inputs) { Say ('REFUSED: ' + $Inputs + ' exists (inputs are frozen). Move it to garbage\ with a LOG.txt line to reinstall.'); return 3 }
    $src = Get-SourceTree
    $commit = (& git -C $src rev-parse HEAD).Trim()
    $corpusCommit = (& git -C $src rev-parse $CorpusCommit).Trim()
    if (-not $OursBinSrc) { $OursBinSrc = Join-Path $src 'dist\bin' }
    foreach ($n in 'leleka.exe', 'strata-next.exe', 'leleka-inference.exe', 'leleka-daemon.exe', 'leleka-cli.exe') {
        if (-not (Test-Path -LiteralPath (Join-Path $OursBinSrc $n))) { Say ('REFUSED: ' + $n + ' missing in ' + $OursBinSrc + ' (scripts\windows\build-release.ps1)'); return 3 }
    }
    if (-not $Python) { Say 'REFUSED: no python on PATH (Python 3.9 stdlib is enough); pass -Python'; return 3 }
    foreach ($d in $Inputs, $Tools, $OursBin, $Prompts) { [void](New-Item -ItemType Directory -Force -Path $d) }
    $toolFiles = @(
        @{ From = 'scripts\e2e\laptop\laptop-pair.ps1' }, @{ From = 'scripts\e2e\laptop\laptop-pair-client.py' }, @{ From = 'scripts\e2e\laptop\laptop-pair-analyze.py' },
        @{ From = 'scripts\laptop\win\guard.ps1' }, @{ From = 'scripts\laptop\win\watchdog.ps1' }, @{ From = 'scripts\laptop\win\state.ps1' },
        @{ From = 'docs\experiments\laptop-pair-3080.thresholds.json' })
    foreach ($t in $toolFiles) { Copy-Item -LiteralPath (Join-Path $src $t.From) -Destination $Tools }
    foreach ($n in 'leleka.exe', 'strata-next.exe', 'leleka-inference.exe', 'leleka-daemon.exe', 'leleka-cli.exe') { Copy-Item -LiteralPath (Join-Path $OursBinSrc $n) -Destination $OursBin }
    $rustc = (& rustc --version) -join ' '
    Write-Text (Join-Path $OursBin 'BUILD.txt') ("tree_commit=" + $commit + "`nsource=" + $OursBinSrc + "`nbuild=scripts\windows\build-release.ps1 (cargo build --release --locked, strata-desktop-core --features sm86)`nrustc=" + $rustc + "`n")
    # corpus: git archive of crates/ at the corpus commit (LF, deterministic), piped into the Windows tar (no intermediate file)
    $corpus = Join-Path $Inputs 'corpus'
    [void](New-Item -ItemType Directory -Force -Path $corpus)
    & cmd.exe /c ('git -C "' + $src + '" -c core.autocrlf=false archive --format=tar ' + $corpusCommit + ' crates | tar.exe -xf - -C "' + $corpus + '"')
    if ($LASTEXITCODE -ne 0) { throw 'git archive | tar failed' }
    Write-Text (Join-Path $Inputs 'CORPUS.txt') ("git archive " + $corpusCommit + " crates`n")
    & $Python -I (Join-Path $Tools 'laptop-pair-client.py') prompts --corpus (Join-Path $corpus 'crates') --out $Prompts
    if ($LASTEXITCODE -ne 0) { throw 'prompt build failed' }
    $pyv = (& $Python --version 2>&1) -join ' '
    Write-Text (Join-Path $Inputs 'PYTHON.txt') ("python=" + $Python + " " + $pyv + "`n")
    # manifest + read-only
    $lines = New-Object System.Collections.ArrayList
    foreach ($f in Get-ChildItem -LiteralPath $Inputs -Recurse -File | Sort-Object FullName) {
        $rel = $f.FullName.Substring($Inputs.Length + 1)
        [void]$lines.Add((Get-Sha $f.FullName) + '  ' + $rel)
    }
    Write-Text (Join-Path $Inputs 'MANIFEST.sha256') (($lines -join "`n") + "`n")
    foreach ($f in Get-ChildItem -LiteralPath $Inputs -Recurse -File) { $f.IsReadOnly = $true }
    Say ('inputs frozen: ' + $Inputs + ' (' + $lines.Count + ' files); MANIFEST.sha256 ' + (Get-Sha (Join-Path $Inputs 'MANIFEST.sha256')))
    Say ('next: run the frozen copy ' + (Join-Path $Tools 'laptop-pair.ps1') + ' with -Action Vanilla, -Action Prepare, -Action Check')
    return 0
}

function Invoke-VanillaRecord {
    if (Test-Path -LiteralPath $VanillaFile) { Say ('REFUSED: ' + $VanillaFile + ' exists (frozen); move it to garbage\ with a LOG.txt line to record another launcher'); return 3 }
    if (-not $VanillaStrata -or -not (Test-Path -LiteralPath $VanillaStrata)) { Say 'REFUSED: -VanillaStrata <path of the vanilla strata launcher> is required'; return 2 }
    $v = 'unreadable'
    try { $v = ((& $VanillaStrata --version 2>&1) -join ' ') } catch { }
    $txt = "vanilla_launcher=" + $VanillaStrata + "`nvanilla_launcher_sha256=" + (Get-Sha $VanillaStrata) + "`nvanilla_version=" + $v + "`nrecorded_utc=" + [DateTime]::UtcNow.ToString('o') + "`n"
    [void](New-Item -ItemType Directory -Force -Path $Root)
    Write-Text $VanillaFile $txt
    (Get-Item -LiteralPath $VanillaFile).IsReadOnly = $true
    Say ('vanilla recorded: ' + ($txt -replace "`n", '; '))
    return 0
}

function Get-OursUpArgs([string]$Mode) {
    $a = @('up', '--native', '--preset', 'workstation', '--assets', $Assets, '--prefix', $OursPrefix, '--state-dir', $OursState,
        '--bin-src', $OursBin, '--no-fetch', '--trust-archive', '--no-install-cublas', '--cublas-dir', $CublasDir)
    if ($Mode -eq 'none') { $a += @('--mode', 'none') } else { $a += '--foreground' }
    return $a
}

function Invoke-Prepare {
    $bad = @(Test-Manifest); if ($bad.Count -gt 0) { Say ('REFUSED: ' + ($bad -join '; ')); return 3 }
    foreach ($d in $OursPrefix, $OursState) { [void](New-Item -ItemType Directory -Force -Path $d) }
    $log = Join-Path $Root 'prepare.log'
    Say ('ours: leleka up --native --mode none (installs into ' + $OursPrefix + ', state ' + $OursState + '; no GPU) -> ' + $log)
    & (Join-Path $OursBin 'leleka.exe') @(Get-OursUpArgs 'none') *>> $log
    if ($LASTEXITCODE -ne 0) { Say ('FAILED (exit ' + $LASTEXITCODE + '), see ' + $log); return 1 }
    Say 'ours: leleka verify --native (hashes both shards and the archive; CPU and disk, no GPU)'
    & (Join-Path $OursBin 'leleka.exe') verify --native --assets $Assets --prefix $OursPrefix --state-dir $OursState *>> $log
    if ($LASTEXITCODE -ne 0) { Say ('verify FAILED (exit ' + $LASTEXITCODE + '), see ' + $log); return 1 }
    Say 'prepared'
    return 0
}

# ------------------------------------------------------------------------------------------------ state and preconditions
function Get-MachineState([string]$OutFile) {
    $st = Join-Path $Tools 'state.ps1'
    if (-not (Test-Path -LiteralPath $st)) { $st = Join-Path (Get-SourceTree) 'scripts\laptop\win\state.ps1' }
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $st)
    if ($OutFile) { $a += @('-OutFile', $OutFile) }
    $txt = (& (PsExe) @a) -join "`n"
    try { return ($txt | ConvertFrom-Json) } catch { return $null }
}

function Get-PreconditionFailures($S, [switch]$ForArm) {
    $r = New-Object System.Collections.ArrayList
    if ($null -eq $S) { [void]$r.Add('state.ps1 gave no document (fail closed)'); return @($r) }
    $set = $S.settings
    if ([string]$set.power_scheme_name -ne $RequiredScheme) { [void]$r.Add('power scheme is ' + $set.power_scheme_name + ', not ' + $RequiredScheme + ' (owner: select it)') }
    if ([string]$set.ac_status.state -ne 'on_ac') { [void]$r.Add('not on AC (' + $set.ac_status.state + '): connect the charger') }
    $lim = $set.enforced_power_limit
    if (-not ($lim -is [double] -or $lim -is [int] -or $lim -is [decimal]) -or [double]$lim -lt 100) { [void]$r.Add('enforced GPU power limit ' + $lim + ' W < 100 W: Armoury Crate Turbo / Manual (owner)') }
    foreach ($k in 'sleep', 'hibernate', 'display_off', 'console_lock_display_off') {
        $v = $set.timeouts_s.$k.ac
        if ([string]$v -ne '0') { [void]$r.Add('AC ' + $k + ' timeout is ' + $v + ' s, needs 0 (never) (owner)') }
    }
    $g = $S.gpu
    if ([string]$g.sample_status -ne 'ok') { [void]$r.Add('nvidia-smi sample ' + $g.sample_status) }
    if ([string]$g.pstate -eq 'P5') { [void]$r.Add('GPU in P5 at idle (OEM 30 W profile signature)') }
    $thr = [string]$g.throttle_reasons_active
    if ($thr -match '^0x[0-9a-fA-F]+$') {
        $t = [Convert]::ToInt64($thr.Substring(2), 16)
        if (($t -band 4) -ne 0) { [void]$r.Add('SW power cap active at idle') }
        if (($t -band 32) -ne 0) { [void]$r.Add('SW thermal slowdown active at idle') }
    } else { [void]$r.Add('throttle reasons unreadable') }
    if ($S.wsl_docker.vmmemWSL_present -eq $true) { [void]$r.Add('WSL is running (vmmemWSL): wsl --shutdown first (owner)') }
    if ($S.wsl_docker.docker_present -eq $true) { [void]$r.Add('Docker is running: quit it (owner)') }
    if ([int]$S.crash_evidence.count -gt 0) { [void]$r.Add('crash evidence since boot: ' + $S.crash_evidence.count + ' Kernel-Power 41 / BugCheck event(s)') }
    $busy = @('cargo', 'rustc', 'cl', 'link', 'nvcc', 'msbuild', 'cmake', 'ninja')
    foreach ($p in @($S.top_processes)) {
        if ($null -ne $p -and $busy -contains ([string]$p.name).ToLowerInvariant() -and [double]$p.cpu_percent -gt 5) { [void]$r.Add('a build is running (' + $p.name + ' ' + $p.cpu_percent + ' % CPU): no build during a laptop GPU job') }
    }
    $eng = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -like 'leleka*' -or $_.ProcessName -like 'strata*' })
    if ($eng.Count -gt 0) { [void]$r.Add('engine process already running: ' + (($eng | ForEach-Object { $_.ProcessName + ':' + $_.Id }) -join ', ')) }
    foreach ($port in $OursPort, $VanillaPort, 18766, 18080) {
        $l = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
        if ($l.Count -gt 0) { [void]$r.Add('TCP port ' + $port + ' is in use') }
    }
    if (Test-Path -LiteralPath $StopFile) { [void]$r.Add('STOP file ' + $StopFile + ' present (only the orchestrator removes it after the owner inspected the machine)') }
    if (-not $ForArm -and (Test-Path -LiteralPath $LockFile)) { [void]$r.Add('GPU lock ' + $LockFile + ' held: ' + ([IO.File]::ReadAllText($LockFile) -replace '\s+', ' ')) }
    return @($r)
}

function Get-StaticFailures([string[]]$ArmsNeeded) {
    $r = New-Object System.Collections.ArrayList
    foreach ($x in @(Test-Manifest)) { [void]$r.Add($x) }
    if (-not $Python) { [void]$r.Add('no python') }
    if ($ArmsNeeded -contains 'ours') {
        for ($i = 0; $i -lt 2; $i++) {
            $p = Join-Path (Join-Path $Assets 'model') $ShardNames[$i]
            if (-not (Test-Path -LiteralPath $p)) { [void]$r.Add('missing ' + $p) } elseif ((Get-Item -LiteralPath $p).Length -ne $ShardBytes[$i]) { [void]$r.Add('wrong length ' + $p) }
        }
        if (-not (Test-Path -LiteralPath (Join-Path $Assets 'qwen-iq3-s-l2-v4.kar'))) { [void]$r.Add('missing ' + (Join-Path $Assets 'qwen-iq3-s-l2-v4.kar')) }
        if (-not (Test-Path -LiteralPath (Join-Path $CublasDir 'cublas64_12.dll'))) { [void]$r.Add('no cublas64_12.dll in ' + $CublasDir + ' (-CublasDir)') }
        if (-not (Test-Path -LiteralPath (Join-Path $OursState 'api-key'))) { [void]$r.Add('ours state not prepared (' + $OursState + '\api-key missing): run -Action Prepare') }
    }
    if ($ArmsNeeded -contains 'v1' -or $ArmsNeeded -contains 'v2') {
        if (-not $VanillaStrata -or -not (Test-Path -LiteralPath $VanillaStrata)) { [void]$r.Add('vanilla launcher not found (-VanillaStrata)') }
        elseif (-not (Test-Path -LiteralPath $VanillaFile)) { [void]$r.Add('vanilla launcher not recorded: run -Action Vanilla -VanillaStrata <path> once') }
        else {
            $want = ([regex]::Match([IO.File]::ReadAllText($VanillaFile), 'vanilla_launcher_sha256=([0-9a-f]{64})')).Groups[1].Value
            if ((Get-Sha $VanillaStrata) -ne $want) { [void]$r.Add('vanilla launcher digest differs from ' + $VanillaFile) }
        }
    }
    $drive = (Get-Item -LiteralPath $Main).PSDrive
    if ($drive.Free -lt 20GB) { [void]$r.Add('less than 20 GB free on ' + $drive.Name + ':') }
    return @($r)
}

function Invoke-WatchdogPreflight {
    $wd = Join-Path $Tools 'watchdog.ps1'
    & (PsExe) -NoProfile -ExecutionPolicy Bypass -File $wd -PreflightOnly -ThresholdsFile $ThresholdsFile -ArtifactsRoot $Artifacts -RunRoot (Join-Path $Root ('preflight\' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmss'))) -RunId ('lp-preflight-' + $PID) | ForEach-Object { Say $_ }
    return $LASTEXITCODE
}

function Invoke-Check([string[]]$ArmsNeeded) {
    if (Test-Path -LiteralPath $StopFile) { Say ('STOP FILE PRESENT: ' + $StopFile); return 5 }
    $fail = @(Get-StaticFailures $ArmsNeeded)
    $preDir = Join-Path $Root 'preflight'
    [void](New-Item -ItemType Directory -Force -Path $preDir)
    $s = Get-MachineState (Join-Path $preDir ('state-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmss') + '.json'))
    $fail += @(Get-PreconditionFailures $s)
    if ($fail.Count -gt 0) {
        Say 'OWNER PRECONDITION NOT MET (nothing was changed):'
        foreach ($f in $fail) { Say ('  - ' + $f) }
        return 4
    }
    $wdc = Invoke-WatchdogPreflight
    if ($wdc -ne 0) { Say ('OWNER PRECONDITION NOT MET: watchdog preflight exit ' + $wdc); return 4 }
    Say ('check ok: scheme ' + $s.settings.power_scheme_name + ', on AC, limit ' + $s.settings.enforced_power_limit + ' W (max ' + $s.settings.power_max_limit_w + '), ' + $s.gpu.pstate + ' at idle, ' + $s.gpu.temperature_c + ' C')
    Say 'owner attestation still required (no read-only command exists): screen unlocked and not locked during the run, sign-in requirement Never, Armoury Crate Turbo selected'
    return 0
}

# ------------------------------------------------------------------------------------------------ samples.tsv and the log-stall rule (pure)
# Rows of the watchdog series: phase t_s utc ok why pstate sm_mhz mem_mhz power_w throttle limit_w temp_c util vram_mib
function Read-WdSamples([string]$Path) {
    $out = New-Object System.Collections.ArrayList
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return @() }
    $n = { param($x) $v = 0.0; if ([double]::TryParse($x, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$v)) { $v } else { $null } }
    $fs = [IO.FileStream]::new($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
    try {
        $sr = New-Object IO.StreamReader($fs)
        while (-not $sr.EndOfStream) {
            $l = $sr.ReadLine()
            if ($l.StartsWith('#') -or $l.StartsWith('phase')) { continue }
            $f = $l.Split("`t")
            if ($f.Count -lt 14 -or $f[3] -ne '1') { continue }
            [void]$out.Add(@{ Phase = $f[0]; Utc = (& $n $f[2]); Pstate = $f[5]; Sm = (& $n $f[6]); Mem = (& $n $f[7]); Power = (& $n $f[8]); Throttle = $f[9]
                Limit = (& $n $f[10]); Temp = (& $n $f[11]); Util = (& $n $f[12]); Vram = (& $n $f[13]) })
        }
    } finally { $fs.Dispose() }
    return @($out)
}

# STALL when nothing advanced for longer than the window AND every sample of the window shows the GPU at >= 95 % (at least
# window/2 samples, so a stalled sampler cannot make it fire; the watchdog's own 10 s gap rule covers a stalled sampler).
function Test-LogStall {
    param([double]$Now, [double]$LastProgress, [double]$Window, $Samples)
    if (($Now - $LastProgress) -le $Window) { return $false }
    $w = @($Samples | Where-Object { $null -ne $_.Utc -and $_.Utc -ge ($Now - $Window) -and $_.Utc -le $Now })
    if ($w.Count -lt [math]::Max(3, [math]::Floor($Window / 2))) { return $false }
    foreach ($s in $w) { if ($null -eq $s.Util -or $s.Util -lt 95) { return $false } }
    return $true
}

function Invoke-SelfTest {
    $fails = 0
    function Mk([double]$t0, [int]$n, [double]$util) { $a = @(); for ($i = 0; $i -lt $n; $i++) { $a += @{ Utc = $t0 + $i; Util = $util } }; return $a }
    $cases = @(
        @{ Name = 'busy GPU, silent log past the window -> STALL'; Now = 1000; Last = 600; Win = 300; S = (Mk 690 311 100); Want = $true },
        @{ Name = 'busy GPU, log advanced inside the window -> no'; Now = 1000; Last = 900; Win = 300; S = (Mk 690 311 100); Want = $false },
        @{ Name = 'silent log but GPU idle (load / host wait) -> no'; Now = 1000; Last = 600; Win = 300; S = (Mk 690 311 10); Want = $false },
        @{ Name = 'one sample below 95 % in the window -> no'; Now = 1000; Last = 600; Win = 300; S = ((Mk 690 150 100) + @(@{ Utc = 841; Util = 80 }) + (Mk 842 159 100)); Want = $false },
        @{ Name = 'too few samples (sampler stalled) -> no (watchdog gap rule owns it)'; Now = 1000; Last = 600; Win = 300; S = (Mk 990 10 100); Want = $false },
        @{ Name = 'prefill window 720 s, silent 500 s -> no'; Now = 1000; Last = 500; Win = 720; S = (Mk 280 721 100); Want = $false }
    )
    foreach ($c in $cases) {
        $got = Test-LogStall -Now $c.Now -LastProgress $c.Last -Window $c.Win -Samples $c.S
        $ok = ($got -eq $c.Want)
        if (-not $ok) { $fails++ }
        Say (($(if ($ok) { 'PASS ' } else { 'FAIL ' })) + $c.Name + ' (got ' + $got + ')')
    }
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('lp-selftest-' + $PID + '.tsv')
    try {
        Write-Text $tmp ("# watchdog_sample_series v1`nphase`tt_s`tutc`tok`twhy`tpstate`tsm_mhz`tmem_mhz`tpower_w`tthrottle`tlimit_w`ttemp_c`tutil`tvram_mib`n" +
            "pre`t0.1`t1700000000.1`t1`t`tP8`t210`t405`t5.1`t0x1`t130`t45`t0`t0`nrun`t1`t1700000001`t1`t`tP0`t1800`t7151`t120.5`t0x0`t130`t70`t100`t14000`nrun`t2`t1700000002`t0`ttimeout after 5 s`tNA`tNA`tNA`tNA`tNA`tNA`tNA`tNA`tNA`n")
        $rows = @(Read-WdSamples $tmp)
        $ok = ($rows.Count -eq 2 -and $rows[1].Pstate -eq 'P0' -and $rows[1].Util -eq 100 -and $rows[1].Limit -eq 130)
        if (-not $ok) { $fails++ }
        Say (($(if ($ok) { 'PASS ' } else { 'FAIL ' })) + 'samples.tsv reader keeps good rows, drops missing ones (' + $rows.Count + ' rows)')
    } finally { Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue }
    if ($fails -gt 0) { Say ($fails.ToString() + ' self-test case(s) failed'); return 1 }
    Say 'self-test ok'
    return 0
}

# ------------------------------------------------------------------------------------------------ Arm (the watchdog's child)
function Stop-Tree([int]$ProcId) { if ($ProcId -gt 0) { & taskkill.exe /PID $ProcId /T /F 2>&1 | Out-Null } }

function Get-EngineProcs([string]$Kind) {
    if ($Kind -eq 'ours') { return @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -like 'leleka*' -or $_.ProcessName -eq 'strata-next' }) }
    return @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -like 'strata*' -and $_.ProcessName -ne 'strata-next' })
}

function Invoke-Arm {
    $t0 = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    [void](New-Item -ItemType Directory -Force -Path $ArmDir)
    $prog = Join-Path $ArmDir 'progress.tsv'
    Write-Text $prog ("utc`telapsed_s`tphase`tclient_phase`tlog_bytes`tpstate`tsm_mhz`tmem_mhz`tpower_w`tlimit_w`ttemp_c`tutil`tvram_mib`tac`tengine_ws_gib`tengine_private_gib`tavail_gib`n")
    $arm = [ordered]@{ kind = $ArmKind; size = $Size; r1_only = [bool]$R1Only; max_output = $MaxOutput; started_utc = [DateTime]::UtcNow.ToString('o')
        ready_s = $null; client_rc = $null; stop_s = $null; outcome = 'STARTED'; reason = ''; engine_log = $null; peak_engine_ws_gib = 0.0; peak_engine_private_gib = 0.0
        min_avail_gib = $null; ac_all_on = $true; env = @{} }
    # environment: only this arm's switches (no inherited LELEKA_* / STRATA_* experiment)
    foreach ($k in @([Environment]::GetEnvironmentVariables().Keys)) { if ($k -like 'LELEKA_*' -or $k -like 'STRATA_*') { [Environment]::SetEnvironmentVariable($k, $null) } }
    if ($ArmKind -eq 'ours') { $env:LELEKA_BRINGUP_TRACE = '1' }
    else {
        $env:STRATA_DECODE_TIMING = '1'; $env:STRATA_VERIFY_PROFILE = '1'
        if ($ArmKind -eq 'v2') { $env:STRATA_ROUTE_TAIL_SKIP = '0'; $env:STRATA_PREFILL_CPU_SHARE = '0' }
    }
    foreach ($k in @([Environment]::GetEnvironmentVariables().Keys)) { if ($k -like 'LELEKA_*' -or $k -like 'STRATA_*') { $arm.env[$k] = [Environment]::GetEnvironmentVariable($k) } }
    Write-Text (Join-Path $ArmDir 'env.txt') ((($arm.env.GetEnumerator() | Sort-Object Name | ForEach-Object { $_.Name + '=' + $_.Value }) -join "`n") + "`n")

    $samplesPath = Join-Path $WdRoot 'samples.tsv'
    $engine = $null; $client = $null; $code = 1
    $logPaths = New-Object System.Collections.ArrayList
    $deadline = $t0 + $ArmBudgetSeconds - 60   # leave a minute for the engine stop before the watchdog's own timeout

    $tick = {
        param([string]$Phase)
        $now = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
        # progress: engine / launcher logs and the client's stream
        $bytes = 0
        foreach ($p in $logPaths) { if (Test-Path -LiteralPath $p) { $bytes += (Get-Item -LiteralPath $p).Length } }
        if (($ArmKind -eq 'ours') -and (Test-Path -LiteralPath (Join-Path $OursState 'logs'))) { foreach ($f in Get-ChildItem -LiteralPath (Join-Path $OursState 'logs') -File) { $bytes += $f.Length } }
        if ($bytes -ne $script:lastBytesV) { $script:lastBytesV = $bytes; $script:lastProgressV = $now }
        $cp = 'none'
        $pj = Join-Path $ArmDir 'client\progress.json'
        if (Test-Path -LiteralPath $pj) {
            try {
                $pr = [IO.File]::ReadAllText($pj) | ConvertFrom-Json
                $cp = [string]$pr.phase
                $sig = [string]$pr.request + ':' + [string]$pr.events + ':' + [string]$pr.bytes
                if ($sig -ne $script:lastClientSig) { $script:lastClientSig = $sig; $script:lastProgressV = $now }
            } catch { }
        }
        $win = $LogStallSeconds
        if ($Phase -eq 'load' -or $cp -eq 'prefill') { $win = $LogStallPrefillSeconds }
        # the sample series is read every 5 s (and for the 30 s line), not every tick: the driver must not load the CPU it measures
        if (($now - $script:lastEvalV) -lt 5 -and ($now - $script:lastLineV) -lt 30) { return $null }
        $script:lastEvalV = $now
        $samples = @(Read-WdSamples $samplesPath)
        if (Test-LogStall -Now $now -LastProgress $script:lastProgressV -Window $win -Samples $samples) {
            return @{ Stall = $true; Reason = ('LOG STALL: no engine-log or client progress for ' + [math]::Round($now - $script:lastProgressV) + ' s (window ' + $win + ' s, phase ' + $Phase + '/' + $cp + ') while the GPU sat at >= 95 %') }
        }
        if (($now - $script:lastLineV) -ge 30) {
            $script:lastLineV = $now
            $s = $null; if ($samples.Count -gt 0) { $s = $samples[$samples.Count - 1] }
            $ac = 'unknown'
            try { $b = @(Get-CimInstance Win32_Battery -ErrorAction Stop); if ($b.Count -gt 0) { $ac = [string]$b[0].BatteryStatus } } catch { }
            if ($ac -ne '2' -and $ac -ne 'unknown') { $script:acBadV = $true }
            $ws = 0.0; $pv = 0.0
            foreach ($p in @(Get-EngineProcs $ArmKind)) { try { $ws += $p.WorkingSet64; $pv += $p.PrivateMemorySize64 } catch { } }
            $os = Get-CimInstance Win32_OperatingSystem
            $avail = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
            try { $avail = [math]::Round(((Get-Counter '\Memory\Available MBytes' -ErrorAction Stop).CounterSamples[0].CookedValue) / 1024, 2) } catch { }
            $script:peakWs = [math]::Max($script:peakWs, $ws / 1GB); $script:peakPv = [math]::Max($script:peakPv, $pv / 1GB)
            if ($null -eq $script:minAvail -or $avail -lt $script:minAvail) { $script:minAvail = $avail }
            $row = @(([DateTime]::UtcNow.ToString('o')), [math]::Round($now - $t0), $Phase, $cp, $bytes)
            if ($null -ne $s) { $row += @($s.Pstate, $s.Sm, $s.Mem, $s.Power, $s.Limit, $s.Temp, $s.Util, $s.Vram) } else { $row += @('NA', 'NA', 'NA', 'NA', 'NA', 'NA', 'NA', 'NA') }
            $row += @($ac, [math]::Round($ws / 1GB, 2), [math]::Round($pv / 1GB, 2), $avail)
            Add-Text $prog (($row -join "`t") + "`n")
            Write-Host ('ARM ' + ($row -join ' '))
        }
        if ($script:acBadV) { return @{ Stall = $false; Abort = $true; Reason = 'AC lost during the run (Win32_Battery status not 2)' } }
        if ($ArmBudgetSeconds -gt 0 -and $now -gt $deadline) { return @{ Stall = $false; Abort = $true; Reason = ('arm budget reached (' + $ArmBudgetSeconds + ' s - 60 s for the stop)') } }
        return $null
    }
    $script:lastBytesV = -1; $script:lastProgressV = $t0; $script:lastLineV = 0.0; $script:lastEvalV = 0.0; $script:lastClientSig = ''; $script:acBadV = $false
    $script:peakWs = 0.0; $script:peakPv = 0.0; $script:minAvail = $null

    $verdict = $null
    $keyFile = ''
    $base = ''
    try {
        # ---- start
        if ($ArmKind -eq 'ours') {
            if (Test-Path -LiteralPath (Join-Path $OursState 'logs')) { Move-Item -LiteralPath (Join-Path $OursState 'logs') -Destination (Join-Path $ArmDir 'stale-logs-found-at-start') }
            $engine = Start-Process -FilePath (Join-Path $OursBin 'leleka.exe') -ArgumentList ((Get-OursUpArgs 'foreground' | ForEach-Object { Q $_ }) -join ' ') -PassThru -NoNewWindow `
                -RedirectStandardOutput (Join-Path $ArmDir 'up.out.txt') -RedirectStandardError (Join-Path $ArmDir 'up.err.txt')
            $null = $engine.Handle
            [void]$logPaths.Add((Join-Path $ArmDir 'up.out.txt')); [void]$logPaths.Add((Join-Path $ArmDir 'up.err.txt'))
            $base = 'http://127.0.0.1:' + $OursPort
            $keyFile = Join-Path $OursState 'api-key'
            while ($true) {
                $v = & $tick 'load'; if ($null -ne $v) { $verdict = $v; break }
                if ($engine.HasExited) { $verdict = @{ Stall = $false; Abort = $true; Reason = ('leleka up exited with ' + $engine.ExitCode + ' before ready') }; break }
                try { $r = Invoke-WebRequest -UseBasicParsing -Uri ($base + '/ready') -TimeoutSec 2; if ($r.StatusCode -eq 200) { break } } catch { }
                Start-Sleep -Seconds 1
            }
        } else {
            $vargs = @('launch', '--model', 'iq3_s', '--family', 'qwen', '--model-path', (Join-Path $Assets 'model'), '--context', '256k', '--kv', 'int8', '--vision', 'off',
                '--parallel', '1', '--tune', 'skip', '--access', 'local', '--port', [string]$VanillaPort, '--no-tui', '--yes')
            $launch = Start-Process -FilePath $VanillaStrata -ArgumentList (($vargs | ForEach-Object { Q $_ }) -join ' ') -PassThru -NoNewWindow `
                -RedirectStandardOutput (Join-Path $ArmDir 'launch.out.txt') -RedirectStandardError (Join-Path $ArmDir 'launch.err.txt')
            $null = $launch.Handle
            $engine = $launch
            [void]$logPaths.Add((Join-Path $ArmDir 'launch.out.txt')); [void]$logPaths.Add((Join-Path $ArmDir 'launch.err.txt'))
            $base = 'http://127.0.0.1:' + $VanillaPort
            while ($true) {
                $v = & $tick 'load'; if ($null -ne $v) { $verdict = $v; break }
                if ($launch.HasExited) { break }
                Start-Sleep -Seconds 1
            }
            if ($null -eq $verdict) {
                $lo = ''
                foreach ($f in 'launch.out.txt', 'launch.err.txt') { $p = Join-Path $ArmDir $f; if (Test-Path -LiteralPath $p) { $lo += [IO.File]::ReadAllText($p) + "`n" } }
                $m = [regex]::Match($lo, 'Engine log\s+(\S.*?)\s+\(follow it')
                if ($m.Success) { $arm.engine_log = $m.Groups[1].Value.Trim(); [void]$logPaths.Add($arm.engine_log) }
                try { $r = Invoke-WebRequest -UseBasicParsing -Uri ($base + '/v1/models') -TimeoutSec 10; if ($r.StatusCode -ne 200) { throw 'status' } }
                catch { $verdict = @{ Stall = $false; Abort = $true; Reason = ('vanilla launch exited ' + $launch.ExitCode + ' and the API on ' + $base + ' does not answer') } }
            }
        }
        if ($null -eq $verdict) {
            $arm.ready_s = [math]::Round(([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0) - $t0, 1)
            Say ('ready after ' + $arm.ready_s + ' s')
            # ---- client
            $ca = @('-I', (Join-Path $Tools 'laptop-pair-client.py'), 'session', '--prompt', (Join-Path $Prompts ('prompt-' + $Size + '.json')), '--base-url', $base,
                '--out', (Join-Path $ArmDir 'client'), '--max-output', [string]$MaxOutput)
            if ($keyFile) { $ca += @('--key-file', $keyFile) }
            if ($R1Only) { $ca += '--r1-only' }
            $client = Start-Process -FilePath $Python -ArgumentList (($ca | ForEach-Object { Q $_ }) -join ' ') -PassThru -NoNewWindow `
                -RedirectStandardOutput (Join-Path $ArmDir 'client.out.txt') -RedirectStandardError (Join-Path $ArmDir 'client.err.txt')
            $null = $client.Handle
            while ($true) {
                $v = & $tick 'request'; if ($null -ne $v) { $verdict = $v; break }
                if ($client.HasExited) { break }
                if ($ArmKind -eq 'ours' -and $engine.HasExited) { $verdict = @{ Stall = $false; Abort = $true; Reason = ('leleka up exited with ' + $engine.ExitCode + ' during the requests') }; break }
                Start-Sleep -Seconds 1
            }
            if ($client.HasExited) { $client.WaitForExit(); $arm.client_rc = $client.ExitCode }
        }
    } catch {
        $verdict = @{ Stall = $false; Abort = $true; Reason = ('internal: ' + $_.Exception.Message) }
    } finally {
        if ($null -ne $client -and -not $client.HasExited) { Stop-Tree $client.Id }
        if ($null -ne $verdict -and $verdict.Stall) {
            # STALL: the guard sees the file, kills the whole job, writes the STOP file; we only record and stop our own trees
            Write-Text (Join-Path $ArmDir 'LOG_STALL') ($verdict.Reason + "`n")
            Write-Text (Join-Path $GuardRoot 'STALL') ($verdict.Reason + "`nAll laptop GPU work must stop until the owner has inspected the machine.`n")
        }
        # ---- stop the engine (also after an abort: nothing of this arm may outlive it)
        $ts = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
        if ($ArmKind -eq 'ours') {
            try { & (Join-Path $OursBin 'leleka.exe') down --native --prefix $OursPrefix --state-dir $OursState *> (Join-Path $ArmDir 'down.txt') } catch { }
            if ($null -ne $engine -and -not $engine.WaitForExit(120000)) { Stop-Tree $engine.Id }
        } else {
            try { & $VanillaStrata launch --stop *> (Join-Path $ArmDir 'stop.txt') } catch { }
            if ($null -ne $engine -and -not $engine.HasExited) { Stop-Tree $engine.Id }
            Start-Sleep -Seconds 8
        }
        $arm.stop_s = [math]::Round(([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0) - $ts, 1)
        $left = @(Get-EngineProcs $ArmKind)
        if ($left.Count -gt 0) { $arm.reason += ('engine processes left after the stop: ' + (($left | ForEach-Object { $_.ProcessName + ':' + $_.Id }) -join ', ') + '. ') }
        # ---- logs
        if ($ArmKind -eq 'ours') {
            if (Test-Path -LiteralPath (Join-Path $OursState 'logs')) { Move-Item -LiteralPath (Join-Path $OursState 'logs') -Destination (Join-Path $ArmDir 'ours-logs') }
        } elseif ($arm.engine_log -and (Test-Path -LiteralPath $arm.engine_log)) {
            Copy-Item -LiteralPath $arm.engine_log -Destination (Join-Path $ArmDir 'engine.log')
        }
        $arm.peak_engine_ws_gib = [math]::Round($script:peakWs, 2); $arm.peak_engine_private_gib = [math]::Round($script:peakPv, 2); $arm.min_avail_gib = $script:minAvail
        $arm.ac_all_on = -not $script:acBadV
        if ($null -ne $verdict -and $verdict.Stall) { $arm.outcome = 'LOG_STALL'; $arm.reason = $verdict.Reason + ' ' + $arm.reason; $code = 7 }
        elseif ($null -ne $verdict) { $arm.outcome = 'ABORTED'; $arm.reason = $verdict.Reason + ' ' + $arm.reason; $code = 1 }
        elseif ($arm.client_rc -eq 0 -and $left.Count -eq 0) { $arm.outcome = 'COMPLETED'; $code = 0 }
        else { $arm.outcome = 'CLIENT_FAILED'; $arm.reason = ('client exit ' + $arm.client_rc + '. ' + $arm.reason); $code = 1 }
        $arm.ended_utc = [DateTime]::UtcNow.ToString('o')
        Write-Text (Join-Path $ArmDir 'arm.json') ($arm | ConvertTo-Json -Depth 4)
        Say ('arm ' + $ArmKind + ' ' + $Size + ': ' + $arm.outcome + ' ' + $arm.reason)
    }
    return $code
}

# ------------------------------------------------------------------------------------------------ one guarded arm
function Wait-Settle([string]$Dir) {
    $t = [Diagnostics.Stopwatch]::StartNew(); $temp = $null
    while ($t.Elapsed.TotalSeconds -lt $SettleMaxSeconds) {
        $o = (& nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        $temp = 0.0
        if ([double]::TryParse([string]$o, [Globalization.NumberStyles]::Float, $Inv, [ref]$temp) -and $temp -le $SettleTempC) { break }
        Start-Sleep -Seconds 10
    }
    Write-Text (Join-Path $Dir 'settle.txt') ('gpu_temp_c=' + $temp + ' waited_s=' + [math]::Round($t.Elapsed.TotalSeconds) + ' limit_c=' + $SettleTempC + "`n")
}

function Invoke-GuardedArm([string]$Kind, [int]$Sz, [string]$Dir, [int]$TimeoutS, [switch]$OnlyR1, [int]$MaxOut) {
    [void](New-Item -ItemType Directory -Force -Path $Dir)
    $runId = 'lp-' + (Split-Path -Leaf (Split-Path -Parent $Dir)) + '-' + (Split-Path -Leaf $Dir)
    $gRoot = Join-Path $Dir 'guard'; $wRoot = Join-Path $Dir 'wd'; $aDir = Join-Path $Dir 'arm'
    Wait-Settle $Dir
    $pre = Get-MachineState (Join-Path $Dir 'pre-state.json')
    $f = @(Get-PreconditionFailures $pre)
    if ($f.Count -gt 0) { Write-Text (Join-Path $Dir 'REFUSED.txt') (($f -join "`n") + "`n"); Say ('OWNER PRECONDITION NOT MET before ' + $runId + ': ' + ($f -join '; ')); return @{ Code = 4; Outcome = 'PRECONDITION' } }
    $self = Join-Path $Tools 'laptop-pair.ps1'
    $paramsFile = Join-Path $Dir 'arm-params.json'
    $p = [ordered]@{ kind = $Kind; size = $Sz; arm_dir = $aDir; guard_root = $gRoot; wd_root = $wRoot; r1_only = [bool]$OnlyR1; max_output = $MaxOut; budget_s = $TimeoutS
        root = $Root; assets = $Assets; cublas_dir = $CublasDir; python = $Python; vanilla = $VanillaStrata; log_stall_s = $LogStallSeconds; log_stall_prefill_s = $LogStallPrefillSeconds }
    Write-Text $paramsFile ($p | ConvertTo-Json)
    # three levels of command lines (guard -> watchdog -> arm): every path on them must be free of spaces and quotes
    foreach ($x in $self, $paramsFile, (PsExe), (Join-Path $Tools 'watchdog.ps1'), (Join-Path $Tools 'guard.ps1'), $ThresholdsFile, $Artifacts, $wRoot, $gRoot) {
        if ($x -match '[\s"]') { throw ('path with a space or quote cannot be passed through guard and watchdog: ' + $x) }
    }
    $armArgs = '-NoProfile -ExecutionPolicy Bypass -File ' + $self + ' -Action Arm -ArmParams ' + $paramsFile
    $wdArgs = '-NoProfile -ExecutionPolicy Bypass -File ' + (Join-Path $Tools 'watchdog.ps1') + ' -ChildCommand ' + (PsExe) + ' -ChildArguments "' + $armArgs + '"' +
        ' -TimeoutSeconds ' + $TimeoutS + ' -RunId ' + $runId + ' -Leaf laptop-pair -ThresholdsFile ' + $ThresholdsFile + ' -ArtifactsRoot ' + $Artifacts + ' -RunRoot ' + $wRoot
    $guardArgs = '-NoProfile -ExecutionPolicy Bypass -File ' + (Join-Path $Tools 'guard.ps1') + ' -ChildCommand ' + (PsExe) + ' -ChildArguments "' + ($wdArgs -replace '"', '\"') + '"' +
        ' -RunId ' + $runId + ' -Leaf laptop-pair -TimeoutSeconds ' + ($TimeoutS + 300) + ' -ArtifactsRoot ' + $Artifacts + ' -RunRoot ' + $gRoot
    Write-Text (Join-Path $Dir 'command.txt') ((PsExe) + ' ' + $guardArgs + "`n")
    # the runner owns the machine lock (closed file, the protocol's fields); guard.ps1 and watchdog.ps1 verify it by -RunId,
    # the guard releases it after the arm (and keeps it after a STALL or an unclean abort, for the owner's inspection)
    $lockDir = Split-Path -Parent $LockFile
    if (-not (Test-Path -LiteralPath $lockDir)) { [void](New-Item -ItemType Directory -Force -Path $lockDir) }
    $boot = (Get-CimInstance -ClassName Win32_OperatingSystem -Property LastBootUpTime).LastBootUpTime.ToUniversalTime().ToString('o')
    $lockBody = ([ordered]@{ leaf = 'laptop-pair'; run_id = $runId; pid = $PID; utc = [DateTime]::UtcNow.ToString('o'); boot_time = $boot; created_by = 'laptop-pair.ps1' } | ConvertTo-Json)
    try {
        $fs = [IO.FileStream]::new($LockFile, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        try { $lb = $Utf8.GetBytes($lockBody); $fs.Write($lb, 0, $lb.Length) } finally { $fs.Dispose() }
    } catch [IO.IOException] {
        Say ('LOCK REFUSED: ' + $LockFile + ' exists; never stolen'); return @{ Code = 3; Outcome = 'LOCK' }
    }
    Say ('arm ' + $runId + ' (' + $Kind + ', ' + $Sz + ' tokens, timeout ' + $TimeoutS + ' s)')
    $gp = Start-Process -FilePath (PsExe) -ArgumentList $guardArgs -NoNewWindow -Wait -PassThru
    $gc = $gp.ExitCode
    if ((Test-Path -LiteralPath $LockFile) -and @(7, 9, 10) -notcontains $gc) {
        # the guard refused before taking over the lock (STOP file, usage, internal error): release our own lock, only if it is still ours
        try { if ([string]((Get-Content -Raw -LiteralPath $LockFile | ConvertFrom-Json).run_id) -eq $runId) { Remove-Item -LiteralPath $LockFile -Force } } catch { }
    }
    [void](Get-MachineState (Join-Path $Dir 'post-state.json'))
    $wdOut = ''
    $ws = Join-Path $wRoot 'watchdog_summary.json'
    if (Test-Path -LiteralPath $ws) { try { $wdOut = [string]((Get-Content -Raw -LiteralPath $ws | ConvertFrom-Json).outcome) } catch { } }
    Add-Text (Join-Path (Split-Path -Parent $Dir) 'ledger.tsv') ((([DateTime]::UtcNow.ToString('o'), $runId, $Kind, $Sz, $gc, $wdOut) -join "`t") + "`n")
    Say ('arm ' + $runId + ': guard exit ' + $gc + ', watchdog ' + $wdOut)
    return @{ Code = $gc; Outcome = $wdOut }
}

function Get-Perm([int]$b) { switch ((($b - 1) % 6) + 1) { 1 { 'ours v1 v2' } 2 { 'v2 v1 ours' } 3 { 'v1 v2 ours' } 4 { 'ours v2 v1' } 5 { 'v2 ours v1' } 6 { 'v1 ours v2' } } }

function Invoke-Series([switch]$Smoke) {
    if (-not $PSScriptRoot.StartsWith($Tools, [StringComparison]::OrdinalIgnoreCase)) { Say ('REFUSED: run the frozen copy ' + (Join-Path $Tools 'laptop-pair.ps1') + ', not ' + $PSCommandPath); return 3 }
    $sizes = @($Sizes.Split(',') | Where-Object { $_.Trim() } | ForEach-Object { [int]$_.Trim() })
    $armsNeeded = @('ours', 'v1', 'v2')
    if ($Smoke) { $sizes = @(8192); $armsNeeded = @($SmokeArm) }
    foreach ($s in $sizes) { if (-not $TimeoutBySize.ContainsKey($s)) { Say ('REFUSED: size ' + $s + ' has no prompt / timeout (8192 32768 65536 98304 131072 229376)'); return 2 } }
    $c = @(Invoke-Check $armsNeeded)[-1]
    if ($c -ne 0) { return $c }
    if (-not $SeriesName) { $SeriesName = $(if ($Smoke) { 'smoke-' } else { 'series-' }) + [DateTime]::Now.ToString('yyyyMMdd-HHmm') }
    $sd = Join-Path $Root ('runs\' + $SeriesName)
    if (Test-Path -LiteralPath $sd) { Say ('REFUSED: ' + $sd + ' exists (a series directory is never reused)'); return 2 }
    [void](New-Item -ItemType Directory -Force -Path $sd)
    Copy-Item -LiteralPath (Join-Path $Inputs 'MANIFEST.sha256') -Destination $sd
    if (Test-Path -LiteralPath $VanillaFile) { Copy-Item -LiteralPath $VanillaFile -Destination $sd }
    Write-Text (Join-Path $sd 'SERIES.txt') ("series=" + $SeriesName + "`nsizes=" + ($sizes -join ',') + "`nblocks=" + $Blocks + "`nmax_output=" + $MaxOutput + "`nthresholds=" + $ThresholdsFile + " sha256=" + (Get-Sha $ThresholdsFile) +
        "`nassets=" + $Assets + "`nvanilla=" + $VanillaStrata + "`nstarted=" + [DateTime]::Now.ToString('o') + "`n")
    if ($Smoke) {
        $to = 420
        $r = @(Invoke-GuardedArm -Kind $SmokeArm -Sz 8192 -Dir (Join-Path $sd ('s8192-smoke-' + $SmokeArm)) -TimeoutS $to -OnlyR1 -MaxOut 64)[-1]
        & $Python -I (Join-Path $Tools 'laptop-pair-analyze.py') $sd --smoke | ForEach-Object { Say $_ }
        return $(if ($r.Code -eq 0) { 0 } else { 6 })
    }
    $invalidRun = 0
    foreach ($s in $sizes) {
        foreach ($b in @($Blocks.Split(' ') | Where-Object { $_.Trim() } | ForEach-Object { [int]$_ })) {
            $pos = 0
            foreach ($arm in (Get-Perm $b).Split(' ')) {
                $pos++
                if (Test-Path -LiteralPath $StopFile) { Say ('STOP file present, ending the series before s' + $s + ' b' + $b + ' p' + $pos); return 5 }
                $dir = Join-Path $sd ('s{0}-b{1:00}p{2}-{3}' -f $s, $b, $pos, $arm)
                $r = @(Invoke-GuardedArm -Kind $arm -Sz $s -Dir $dir -TimeoutS $TimeoutBySize[$s] -MaxOut $MaxOutput)[-1]
                if ($r.Code -eq 4) { return 4 }
                if (@(5, 7, 9, 10, 3) -contains $r.Code -or $r.Outcome -eq 'REFUSED' -or $r.Outcome -eq 'STALL') { Say ('series ended: guard exit ' + $r.Code + ' (' + $r.Outcome + ')'); return 6 }
                if ($r.Code -ne 0) { $invalidRun++ } else { $invalidRun = 0 }
                if ($invalidRun -ge 2) { Say 'series ended: two consecutive arms failed'; return 6 }
            }
        }
    }
    & $Python -I (Join-Path $Tools 'laptop-pair-analyze.py') $sd --csv (Join-Path $sd 'runs.csv') *> (Join-Path $sd ('ANALYSIS-' + [DateTime]::Now.ToString('yyyyMMdd-HHmm') + '.txt'))
    Say ('series done: ' + $sd)
    return 0
}

# ------------------------------------------------------------------------------------------------ main
$rc = 8
try {
    switch ($Action) {
        'Install' { $rc = Invoke-Install }
        'Vanilla' { $rc = Invoke-VanillaRecord }
        'Prepare' { $rc = Invoke-Prepare }
        'Check' { $rc = Invoke-Check @('ours', 'v1', 'v2') }
        'SelfTest' { $rc = Invoke-SelfTest }
        'Smoke' { $rc = Invoke-Series -Smoke }
        'Series' { $rc = Invoke-Series }
        'Arm' {
            if (-not $ArmKind -or -not $ArmDir -or -not $GuardRoot -or -not $WdRoot -or $Size -le 0) { Say 'Arm needs -ArmParams with kind, size, arm_dir, guard_root, wd_root'; $rc = 2 }
            elseif (@('ours', 'v1', 'v2') -notcontains $ArmKind) { Say ('unknown arm ' + $ArmKind); $rc = 2 }
            else { $rc = Invoke-Arm }
        }
    }
} catch {
    Say ('ERROR ' + $_.Exception.Message + ' at ' + $_.InvocationInfo.ScriptLineNumber)
    $rc = 8
}
exit ([int]@($rc)[-1])
